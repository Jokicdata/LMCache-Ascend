# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 7 篇】MP 模式：LMCacheUnifiedRadixCache 全链（冷+热）
对应调用图：图 3 的 W1~W3、S1~S3、H1~H7

MP 模式与单 SGLang 的唯一区别：
  调度器里的"前缀缓存树" self.tree_cache 换了一个实现类——
  单 SGLang 用 RadixCache / HiRadixCache（只在 NPU 显存里找前缀）；
  MP 模式用 LMCacheUnifiedRadixCache（本篇主角），它在本地树的基础上，
  接上了 LMCache 的"MP server"（一个独立进程，管理 CPU 内存/磁盘/远端
  三级存储），于是 prompt 开头如果以前算过，KV cache 可以直接搬回来，
  不用重新计算——这就是热路径省时间的来源。

本篇你将学到的 Python 语法：
  del 语句、dict.get()、Optional[X] 与 None 哨兵值、
  _replace() 替换字段、atexit.register（退出钩子）
"""


# =============================================================================
# 一、启动链差异点：mem_cache/registry.py :: create_unified_radix_cache（L115，节选）
#    —— 在 Scheduler.__init__ 初始化内存池时被调用（图 3 的 W1）
#    —— 本函数就是前面十几个函数最终汇聚的"装配车间"之一
# =============================================================================
def create_unified_radix_cache(
    ctx: TreeCacheBuildContext,       # 装配上下文：打包了模型配置、并行参数等
    *,
    cache_class: type[UnifiedRadixCache] | None = None,  # 可指定自定义缓存类
) -> BasePrefixCache:
    # ...(校验分支省略)...

    # 【Python 基础 43：按参数选择实现类】
    # 记忆开关（--enable-lmcache）决定用哪个类来当缓存树：
    if get_memory().enable_unified_cache_external_linker:
        return LMCacheUnifiedRadixCache(   # ★ MP 模式走这里 ★
            params,
            model_config=ctx.model_config,
            tp_size=ctx.tp_size,
            tp_rank=ctx.tp_rank,
            lmcache_config_file=get_memory().lmcache_config_file,  # LMCache 配置文件
            forward_stream=ctx.tp_worker.model_runner.forward_stream,
        )

    # 没开 LMCache：组装普通 UnifiedRadixCache（单 SGLang 走这里）
    # ...(组装 ComponentType.FULL/SWA/MAMBA 组件并构造，省略)...
    return UnifiedRadixCache(params)


# =============================================================================
# 二、LMCacheUnifiedRadixCache.__init__（L45，节选）—— 建树 + 接上 LMCache
# =============================================================================
class LMCacheUnifiedRadixCache(UnifiedRadixCache):
    """Unified radix tree with device-direct LMCache MP KV/state I/O."""

    def __init__(
        self,
        params: CacheInitParams,
        *,
        model_config: ModelConfig,
        tp_size: int,        # 张量并行路数
        tp_rank: int,        # 本进程是第几路
        lmcache_config_file: Optional[str],  # LMCache 配置文件路径
        forward_stream: Any, # NPU 上的计算流（搬数据要和计算用同一条流）
    ) -> None:
        # 先把 connector 设为 None：因为下一行 super().__init__ 内部会调
        # reset()，而 reset() 会访问 self.lmcache_connector——此时它必须存在。
        self.lmcache_connector: Optional[UnifiedLMCacheMPConnector] = None

        # 【基础 41 复习：super()】先让父类把"树"本身建好（节点、锁、
        # 内存池引用等），MP 模式是在这棵树的基础上"外挂"存储能力。
        super().__init__(params)

        # ★★★ 创建 LMCache 连接器（图 3 的 W2→W3）★★★
        # UnifiedLMCacheMPConnector：负责和 LMCache MP server 进程通信，
        # 提交 lookup（查有没有）/ load（搬回来）/ store（存回去）三类任务。
        # 它内部会连接 MP server 的 socket，并协商 chunk_size 等参数。
        self.lmcache_connector = UnifiedLMCacheMPConnector(
            config_file=lmcache_config_file,
            model_config=model_config,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=params.tp_cache_group,
            page_size=self.page_size,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            tree_components=self.tree_components,
            mamba_component=self._mamba_component,
            sliding_window_size=self._sliding_window_size,
        )

        # 【Python 基础 44：dict 当"登记簿"】
        # _external_flows：请求号 rid → 该请求的外部缓存流水（查/载/存的状态）
        self._external_flows: dict[str, LMCacheExternalFlow] = {}
        # 待写回存储的任务列表（请求结束后 KV 要异步存回 LMCache）
        self._pending_stores: list[LMCachePendingStore] = []
        self._forward_stream = forward_stream
        self._lmcache_closed = False

        # 【基础 45：atexit.register(函数)】注册"进程退出前最后调用"的函数，
        # 保证即使异常退出，也会关闭和 LMCache 的连接、释放资源。
        atexit.register(self.shutdown)


# =============================================================================
# 三、冷路径第一步：Scheduler._prefetch_kvcache（L3342，节选）
#    —— 请求入队时发起"查缓存"（第 4 篇 _add_request_to_queue 里调用的就是它）
# =============================================================================
    def _prefetch_kvcache(self, req: Req, storage_hit_end: Optional[int] = None):
        # 没开 hicache / lmcache 就什么都不做（单 SGLang 直接跳过）
        if self.enable_hicache_storage or self.enable_lmcache:
            # 让请求对照本地树做一次前缀匹配，填好 prefix_len/host_hit_length
            req.init_next_round_input(self.tree_cache, cow_mamba=False)
            tree_cache = self.tree_cache
            last_host_node = req.last_host_node   # 本地匹配到的最深的树节点

            # matched_len = 本地已命中的长度（NPU 里现成的部分）
            matched_len = req.prefix_len + req.host_hit_length
            req.storage_prefetch_last_match_len = matched_len

            # 【基础 33 复习：切片】full_untruncated_fill_ids 是完整 prompt 的
            # token id 列表；[matched_len:match_end] 切出"本地没有、要去
            # LMCache 问的部分"作为 new_input_tokens。
            match_end = req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
            new_input_tokens = req.full_untruncated_fill_ids[matched_len:match_end]

            # ★ 向缓存树发起预取 ★ MP 模式下 tree_cache 是本篇主角，
            # 于是调用落到下面的 prefetch_from_storage（图 3 的 S2）
            return tree_cache.prefetch_from_storage(
                req.cache_request_handle,
                last_host_node,
                new_input_tokens,
                tree_cache.get_last_hash_value(last_host_node),
                None,
                matched_prefix_tokens=req.full_untruncated_fill_ids[:matched_len],
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
                storage_hit_end=storage_hit_end,
            )


# =============================================================================
# 四、prefetch_from_storage（L177，节选）—— 只做一件事：提交"查询"
# =============================================================================
    def prefetch_from_storage(
        self,
        request: CacheRequestHandle,   # 请求句柄（主要用它的 .rid）
        last_host_node_id: NodeId,
        new_input_tokens: list[int],   # 本地没有的那段 token
        # ...(其余参数省略)...
    ) -> None:
        # 【Python 基础 46：del 语句】del 变量名 = 把这些名字删掉（此处表示
        # "这几个参数本实现用不上"，删掉以防误用）。del 也可用于删列表元素/字典键。
        del last_hash, prefix_keys, storage_hit_end

        req_id = request.rid
        if req_id in self._external_flows:   # 已有流水就不重复发起
            return

        # 拼 key：本地已命中的 token + 新的 token = 要去 LMCache 查的完整前缀
        local_tokens = list(matched_prefix_tokens or [])
        token_ids = local_tokens + list(new_input_tokens)

        # 【基础：+ 拼接列表】list + list 得到新列表；array("q", ...) 是紧凑整数数组
        key = RadixKey(
            array("q", token_ids),
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
        ).page_aligned(self.page_size)   # 长度对齐到页边界（存储按页管理）
        if len(key) == 0:
            return
        token_ids = key.raw_token_ids()[: len(key)]

        # ★★★ 提交查询（图 3 的 S2 核心）★★★
        # submit_lookup 是异步的：立刻返回一个 lookup 句柄，
        # LMCache 在后台查"这段 token 的 KV 你有没有"，结果稍后再来取。
        lookup = self.lmcache_connector.submit_lookup(
            req_id,
            token_ids,
            local_hit_tokens=min(len(local_tokens), len(key)),
            cache_salt=self.lmcache_connector.build_cache_salt(cache_salt, extra_key),
        )

        # 把这条流水登记进 _external_flows（基础 44 的那本登记簿）
        self._external_flows[req_id] = LMCacheExternalFlow(
            key=key,
            lookup=lookup,
        )


# =============================================================================
# 五、check_prefetch_progress（L220，节选）—— 组批前问一句："查好了吗？"
#    —— 调度器在 _get_new_batch_prefill_raw 组批过程中调用（scheduler.py L4241）
# =============================================================================
    def check_prefetch_progress(self, handle: CacheRequestHandle) -> bool:
        req_id = handle.rid
        flow = self._external_flows.get(req_id)  # 【基础：dict.get】没有返回 None
        if flow is None:          # 没有流水（没开 LMCache 或已处理完）
            return True           # 返回 True = "可以继续组批"
        if flow.cancelled:
            return False

        if flow.total_hit is None:  # 查询结果还没取过
            total_hit = self.lmcache_connector.poll_lookup(flow.lookup)  # 取结果
            if total_hit is None:   # 还没查完
                return False        # 返回 False = "先别组这个请求，下一轮再看"

            # 查完了。total_hit = LMCache 说"我这里有前 N 个 token 的 KV"
            # 再对照一下本地树现在实际有多长（可能这期间别的请求插进来了）
            latest = super().match_prefix(MatchPrefixParams(key=flow.key))
            local_hit = torch.tensor(
                [latest.device_prefix_len], dtype=torch.int64, device="cpu"
            )
            # 【Python 基础 47：all_reduce 多卡握手】
            # 张量并行时每张卡都有一份自己的树；"命中多长"必须全卡一致，
            # 否则各卡算的前缀不一样就乱了。ReduceOp.MIN = 取所有卡的最小值。
            self.lmcache_connector.parallel_all_reduce(
                local_hit, torch.distributed.ReduceOp.MIN
            )
            total_hit = min(total_hit, len(flow.key))
            local_hit_tokens = int(local_hit.item())  # .item()：张量 → Python 数

            # 释放远端锁：查询时 LMCache 会给这段前缀上锁（防止被淘汰），
            # 现在确认要用了，把 [0, release_end) 这段释放掉（按 chunk 对齐）
            release_end = min(
                total_hit,
                local_hit_tokens
                // self.lmcache_connector.chunk_size
                * self.lmcache_connector.chunk_size,
            )
            if release_end > 0:
                self.lmcache_connector.free_lookup_locks(req_id, start=0, end=release_end)

            if total_hit <= local_hit_tokens:
                # LMCache 没有比本地更多的东西 → 流水结束，按普通请求处理
                self._external_flows.pop(req_id, None)
                self.prefetch_loaded_tokens_by_reqid[handle] = 0
                self.prefetch_loaded_storage_start_by_reqid.pop(handle, None)
                return True

            # 记账：外部能提供的增量 = total_hit - local_hit_tokens
            flow.total_hit = total_hit
            flow.local_hit_tokens = local_hit_tokens
            self.prefetch_loaded_tokens_by_reqid[handle] = total_hit - local_hit_tokens
            self.prefetch_loaded_storage_start_by_reqid[handle] = local_hit_tokens

        return True


# =============================================================================
# 六、热路径①：match_prefix（L103，节选）—— "先把命中数报给调度器"
#    —— 组批时 add_one_req → tree_cache.match_prefix(...)（图 3 的 H1）
# =============================================================================
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        requested_key_len = len(params.key)
        req = params.req
        # 【基础 44 复习】先查登记簿：这个请求有没有外部缓存流水
        flow = self._external_flows.get(req.rid) if req is not None else None

        # 【基础：and 链复习】流水存在、查询有结果、但还没发起搬运——
        if (
            flow is not None
            and flow.total_hit is not None
            and flow.local_hit_tokens is not None
            and flow.load is None
        ):
            # 用"多卡公共的本地命中长度"截短 key，保证各卡准入判断一致
            params = MatchPrefixParams(
                key=params.key[: flow.local_hit_tokens],
                cow_mamba=params.cow_mamba,
                req=req,
            )
        # ...(mamba 重试分支省略)...

        # ★ 第 1 步：先在本地树里找（父类原有的能力）★
        result = super().match_prefix(params)
        if req is None:
            return result
        if flow is None or flow.total_hit is None or flow.cancelled:
            return result   # 没有外部命中，结果和单 SGLang 完全一样

        total_hit = min(flow.total_hit, requested_key_len, len(flow.key))
        local_hit = result.device_prefix_len   # 本地树命中长度

        if total_hit <= local_hit:
            return result   # 外部没有额外收益

        if flow.load is None:
            # ★ 情况 A：查询有结果，但还没发起搬运（H1 刚进入时）★
            # 把"外部还能提供多少"写进结果的 host_hit_length 字段。
            # 【Python 基础 48：result._replace(字段=新值)】
            # MatchResult 是个不可变数据对象；_replace 不修改原对象，
            # 而是复制一份、把指定字段换掉后返回新对象（函数式风格，更安全）。
            external_hit = total_hit - local_hit
            return result._replace(
                last_host_node=result.last_device_node,
                best_match_node=result.last_device_node,
                host_hit_length=external_hit,   # ★ 告诉调度器：还有这么多在路上了
                full_kv_hit_length=max(result.full_kv_hit_length, total_hit),
                # ...(swa/mamba 字段省略)...
            )

        # ★ 情况 B：搬运已提交过（下一轮组批再来时）★
        # 把已经搬到 NPU 的 slot 直接算进 device_prefix_len，
        # 调度器据此决定 prefill 只需要从第 local_hit+len(suffix) 个 token 算起。
        suffix = flow.load.device_indices[skip : skip + max(total_hit - local_hit, 0)]
        return result._replace(
            device_prefix_len=local_hit + len(suffix),
            host_hit_length=0,   # 已经算进 device 了，host 部分清零
            full_kv_hit_length=max(result.full_kv_hit_length, total_hit),
            # ...(其余字段省略)...
        )


# =============================================================================
# 七、热路径②：init_load_back（L356）→ _start_external_load（L522）
#    —— 请求被选中进批后，真正发起"从 LMCache 搬 KV 上 NPU"
# =============================================================================
    def init_load_back(self, params: InitLoadBackParams) -> tuple[int, NodeId]:
        req = params.req
        if req is None:
            return 0, params.best_match_node
        flow = self._external_flows.get(req.rid)
        # 没流水/没查完/已在搬 → 不用再搬
        if flow is None or flow.total_hit is None or flow.load is not None:
            return 0, params.best_match_node

        # ★ 发起搬运 ★
        loaded_len = self._start_external_load(flow, req)
        if loaded_len is None:   # 【基础：None 当"失败"信号】返回 None 表示放弃搬运
            req.storage_hit_length = 0    # 清掉各种命中标记
            req.host_hit_length = 0
            # ...(swa/mamba 清零省略)...
            self._retire_loaded_flow(req.rid)  # 释放查询时上的远端锁
            return 0, params.best_match_node  # 退化成普通请求，照常 prefill

        # 成功：返回"额外搬了多少 token"，调度器据此缩短 prefill 长度
        return loaded_len, params.best_match_node

    def _start_external_load(self, flow, req) -> Optional[int]:
        local_hit = flow.local_hit_tokens        # 本地已有的长度
        total_hit = min(flow.total_hit, len(flow.key))
        if total_hit <= local_hit:
            return 0                             # 没有额外可搬的

        # 在 NPU 的 KV 池里申请 num_tokens 个空槽位，准备接收搬来的 KV
        num_tokens = total_hit - local_hit
        device_indices = self._allocate_external_slots(num_tokens)
        # ...(mamba 状态槽位申请，与 KV 同理，省略)...

        # 【基础 47 复习：all_reduce 握手】
        # 张量并行下必须"要么所有卡都搬，要么都不搬"。每张卡把"我申请到
        # 槽位了吗"（1/0）放进张量，MIN 归约后只要有一张卡是 0，全体放弃。
        allocation_ok = torch.tensor([int(...)], dtype=torch.int32, device="cpu")
        self.lmcache_connector.parallel_all_reduce(
            allocation_ok, torch.distributed.ReduceOp.MIN
        )
        if not allocation_ok.item():
            # 有卡没申请到 → 全体回滚：释放刚才申请的槽位和锁
            # ...(释放逻辑省略)...
            return None   # 通知上层：本次搬运取消

        # ★ 提交 H2D（主机→设备）搬运任务 ★（源码在函数后半段）
        #   flow.load = self.lmcache_connector.start_load(
        #       device_indices, token_ids, ...)   # 异步：立刻返回 future
        # LMCache 从 CPU 内存/磁盘/远端把这段 KV 读出，写进刚才申请的槽位。
        # 搬运是异步的，调度器不用等——可以先去组别的批。
        # ...(构造 flow.load 的具体代码省略)...
        return num_tokens   # 返回"预计能多命中多少"


# =============================================================================
# 八、热路径③：check_hicache_events（L277，节选）
#    —— 每轮调度循环的"收快递"环节（get_next_batch_to_run 开头调用，图 3 的 H4）
# =============================================================================
    def check_hicache_events(self) -> None:
        """Poll LMCache retrieve/store futures at the scheduler safe point."""
        # 【基础：列表推导式复习】筛出"搬运已提交但还没完成"的流水
        load_flows = [
            flow
            for flow in self._external_flows.values()
            if flow.load is not None and not flow.load_completed
        ]
        # 问连接器：这批搬运任务里有几个已经到货了？
        ready_loads = self.lmcache_connector.ready_prefix_count(
            [f.load for f in load_flows]
        )
        # 只处理"已到货"的前 ready_loads 个（列表切片 [:n]）
        for flow in load_flows[:ready_loads]:
            success = self.lmcache_connector.complete_load(flow.load)  # 确收
            flow.load_completed = True
            if not success:
                self._finish_failed_load(flow)   # 到货但有损 → 回滚
            else:
                self._finish_successful_load(flow)  # ★ 到货成功，登记可用的 slot

        # ...(store 写回的同类轮询代码省略)...


# =============================================================================
# 九、请求收尾：checkpoint（L269）—— 发布 + 存回（图 3 的 H5/H6）
# =============================================================================
    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        # 第 1 步：把搬到 NPU 的 KV 正式"发布"进本地树
        # （_publish_external_loaded_prefix，L775：把这些 slot 挂到树节点上，
        #   并写进 req_to_token 映射表，让 prefill 直接引用它们）
        self._publish_external_loaded_prefix(req, token_ids_len=up_to)

        # 第 2 步：父类的常规 checkpoint（更新树节点、锁引用计数）
        super().checkpoint(req, up_to=up_to, **kwargs)

        # 第 3 步：这条外部流水退役（锁、临时状态清掉）
        self._retire_loaded_flow(req.rid)

        # 第 4 步：★★ 把本请求新算出来的 KV 存回 LMCache ★★
        # full_untruncated_fill_ids[:up_to] = 到目前为止的全部 token（prompt+已生成）
        self._submit_store(req, req.full_untruncated_fill_ids[:up_to])

        if req.finished():
            self._request_session_finish(req.rid)

    def _submit_store(self, req: Req, token_ids: list[int]) -> None:
        # 和查询时一样：构造 key、按 chunk 对齐
        key = RadixKey(
            token_ids,
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        ).page_aligned(self.page_size)
        # aligned_len：向下取整到 chunk 的整数倍（存储以 chunk 为单位）
        aligned_len = (
            len(key) // self.lmcache_connector.chunk_size
            * self.lmcache_connector.chunk_size
        )  # ↑【基础：整除 // 再乘回去 = 向下对齐】的经典写法
        key = key[:aligned_len]
        if len(key) == 0:
            return

        # 看看本地树现在实际常驻多长的这段 key
        matched = super().match_prefix(MatchPrefixParams(key=key))
        resident_len = torch.tensor([min(matched.device_prefix_len, len(key))], ...)
        # all_reduce MIN：多卡只能存"所有卡都有的公共部分"
        self.lmcache_connector.parallel_all_reduce(
            resident_len, torch.distributed.ReduceOp.MIN
        )
        resident_len = int(resident_len.item()) // chunk * chunk  # 再对齐一次

        # 【去重】get_store_start：LMCache 记着"这个请求之前存到哪了"，
        # 只存 store_start 之后的新增部分，避免重复写
        store_start = self.lmcache_connector.get_store_start(req.rid, len(key))
        if resident_len <= store_start:
            return   # 没有新东西可存

        # ★ 提交异步写回任务 ★（源码后半段）
        #   self.lmcache_connector.store(key, kv_indices, ...)
        # 该请求这段 KV 从此进入 CPU 内存/磁盘/远端三级存储，
        # 下次任何请求的开头若与它相同，就能通过第四~七节的流程直接命中。
        # ...(提交代码与 _pending_stores 登记省略)...


# =============================================================================
# 十、总结：一条 prompt 在 MP 模式下的完整旅程（对照图 3）
# =============================================================================
# 【冷路径】第一次见到某段 prompt：
#   入队 → _prefetch_kvcache → prefetch_from_storage 提交查询（S1/S2）
#   → check_prefetch_progress 取结果：LMCache 没有 → 流水注销（S3）
#   → 照常 prefill 全部 3000 个 token
#   → 结束时 checkpoint → _submit_store 把 KV 存回 LMCache（H6）
#
# 【热路径】第二次见到相同开头：
#   入队 → 提交查询 → 取结果：命中 2560 个 token（S1~S3）
#   → 组批时 match_prefix 把 2560 报给调度器（H1）
#   → init_load_back → _start_external_load 分配槽位并发起搬运（H2/H3）
#   → check_hicache_events 收到货（H4）
#   → checkpoint 发布进树（H5）
#   → prefill 只需算 3000-2560=440 个新 token（而不是 3000）
#   → 结束时把新增的 KV 也存回去，供后来的请求命中
#
# 至此，7 篇注释全部结束。回看整体：
#   01 启动命令 → 02 三个进程拉起 → 03 HTTP/SSE 入口与主进程
#   → 04 调度器组批 → 05 模型前向与采样 → 06 翻译回文字
#   → 07（本篇）MP 模式的缓存外挂。
