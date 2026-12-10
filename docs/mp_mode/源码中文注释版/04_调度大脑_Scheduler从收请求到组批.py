# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 4 篇】调度大脑：Scheduler 子进程从收请求到组批
对应调用图：图 2 的 I6、I7、S1、S2、S3、S4、S5、S6、S7

本篇你将学到的 Python 语法：
  子进程入口函数、deque（双端队列）、"类型→处理函数"分发表、
  try/except + break 的非阻塞收包写法、collections（列表/集合）、装饰器再复习
"""


# =============================================================================
# 一、srt/managers/scheduler.py :: run_scheduler_process（L6310，节选）
#    —— 调度器子进程的"main 函数"
#    —— 第 2 篇 mp.Process(target=run_scheduler_process) 启动后，子进程从这里开始跑
# =============================================================================
def run_scheduler_process(
    server_args: ServerArgs,   # 从父进程拷贝过来的启动参数
    port_args: PortArgs,       # 三个 ipc 邮箱地址
    gpu_id: int,               # 本进程负责哪张卡（NPU 同理）
    tp_rank: int,              # 张量并行的第几路（单卡恒为 0）
    pp_rank: int,              # 流水线并行的第几段（单卡恒为 0）
    dp_rank: Optional[int],    # 数据并行的第几路
    pipe_writer,               # 第 2 篇 mp.Pipe 的写端：给父进程回传启动信息
):
    load_plugins()             # 加载插件（第 1 篇讲过，子进程里要再来一次）
    publish(server_args, role="scheduler", ranks=...)  # 登记本进程的角色和卡号
    configure_scheduler_process(server_args, gpu_id)     # 配置日志、显存策略等

    # 【Python 基础 28：psutil.Process().parent()】
    # 拿到父进程的"进程句柄"。后面循环里会检查 parent.is_alive()，
    # 父进程死了子进程就自杀，避免变成孤儿进程占着 NPU。
    parent_process = psutil.Process().parent()

    scheduler = None
    try:
        # ★ 创建调度器对象 ★
        # 这一行会触发 Scheduler.__init__（几百行），依次完成：
        #   加载模型权重 → init_memory_pools()（见第二节）
        #   → init_ipc_channels()（见第三节）→ 建好缓存树 self.tree_cache
        #   → init_request_dispatcher()（见第四节）
        # MP 模式下，缓存树换成 LMCacheUnifiedRadixCache，详见第 7 篇。
        scheduler = Scheduler(server_args, port_args)

        # 通过管道告诉父进程："我初始化好了"，附带最大输入长度等信息。
        # 父进程第 2 篇里 wait_for_ready() 等的就是这一条消息。
        pipe_writer.send(scheduler.get_init_info())
    except Exception:
        # 初始化失败也要回传，让父进程知道子进程出错了（不然会死等）
        if scheduler is None:
            pipe_writer.send(e)
        raise

    # ★★★ 进入调度器的主循环（死循环）★★★
    # 默认走 event_loop_overlap（第五节），此后 CPU 逻辑和 NPU 计算重叠执行。
    scheduler.event_loop_overlap()


# =============================================================================
# 二、Scheduler.init_memory_pools（L1098，节选）
#    —— 给 KV cache 分配显存池（在 Scheduler.__init__ 里被调用）
# =============================================================================
    def init_memory_pools(self):
        """Allocate KV cache pools for target and draft workers."""
        self.init_target_memory_pool()  # 按 server_args 里算好的配额，
        # 在 NPU 上开一块大显存，作为所有请求共享的 KV cache 池
        # ...(投机采样草稿模型的池子，单模型场景跳过)...


# =============================================================================
# 三、Scheduler.init_ipc_channels（L815，节选）
#    —— 调度器这头也要接上邮箱
# =============================================================================
    def init_ipc_channels(self, port_args: PortArgs):
        # 第 2 篇讲过：PUSH 和 PULL 配对。tokenizer 那头往
        # scheduler_input_ipc_name 邮箱 PUSH，这里就用 PULL 收。
        # （SchedulerIpcChannels.create 内部就是 get_zmq_socket(context, zmq.PULL, ...)）
        self.ipc_channels = SchedulerIpcChannels.create(
            port_args=port_args,
            is_rank_zero=is_rank_zero,   # 只有 0 号 rank 负责收 tokenizer 的消息
        )
        if not is_rank_zero:
            return
        # recv_from_tokenizer：从 tokenizer 邮箱收件的 socket
        self.recv_from_tokenizer = self.ipc_channels.recv_from_tokenizer
        # ...(负载快照广播等旁路，省略)...


# =============================================================================
# 四、Scheduler.init_request_dispatcher（L1827，节选）
#    —— 一张"消息类型 → 处理函数"的查找表
# =============================================================================
    def init_request_dispatcher(self):
        # 【Python 基础 29：把函数存进数据结构】
        # 列表里放的是 (类型, 函数) 二元组。注意 self.handle_generate_request
        # 后面没有括号——不是调用它，而是把函数本身当地址存起来，
        # 等收到消息后按类型查表再调用。这叫"分发表"模式。
        self._request_dispatcher = TypeBasedDispatcher(
            [
                # ★ 我们的分词请求 TokenizedGenerateReqInput → handle_generate_request ★
                (TokenizedGenerateReqInput, self.handle_generate_request),
                (TokenizedEmbeddingReqInput, self.handle_embedding_request),
                (FlushCacheReqInput, self.flush_wrapper.handle),
                (AbortReq, self.abort_request),          # 取消请求
                # ...(权重更新、缓存清理等十几种消息类型，省略)...
            ]
        )


# =============================================================================
# 五、Scheduler.event_loop_overlap（L2061，节选）—— 调度器的心脏
# =============================================================================
    # @DynamicGradMode()：自定义装饰器，保证循环内的张量操作不记录梯度
    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True
        # 【Python 基础 30：deque 双端队列】
        # 两头都能高效进出的队列。"overlap（重叠）"的关键：
        # NPU 在算第 N 批时，CPU 同时处理第 N-1 批的结果，互不等待。
        self.result_queue: Deque[Tuple[ScheduleBatch, ...]] = deque()

        def pop_and_process():  # 嵌套函数：取出上一批的结果并处理
            tmp_batch, tmp_result = self.result_queue.popleft()  # popleft=从左出队
            self.process_batch_result(tmp_batch, tmp_result)

        # 【基础 26 复习：while True】调度器就是一个永不停歇的循环
        while True:
            if self.gracefully_exit:
                break

            # ---- 第 1 步：收新请求（第六节详讲）----
            self.ingest_requests()

            # ---- 第 2 步：决定这一轮跑什么批（第八节详讲）----
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run

            # ---- 第 3 步：把这一批丢给 NPU 去算（第十节详讲）----
            if batch:
                batch_result = self.run_batch(batch)   # 立刻返回，不等 NPU 算完
                self.result_queue.append((batch.copy(), batch_result))  # 结果先记账
            else:
                batch_result = None

            # ---- 第 4 步：处理"上一批"的结果（第十一节详讲）----
            # 注意时序：此刻上一批的 NPU 计算已经完成，CPU 来得及处理
            if self.last_batch:
                pop_and_process()

            # 记住这一批，下一轮它就变成"上一批"了
            self.last_batch = batch


# =============================================================================
# 六、收请求三连：ingest_requests（L2184）→ recv_requests（request_receiver.py L80）
#    → _pull_raw_reqs（L112）
# =============================================================================
    def ingest_requests(self, stop_at_pause: bool = False) -> List:
        """Receive and broadcast input, then dispatch queued requests in order."""
        local_reqs = []
        # 先把"超时要取消"的请求收集出来（第八节前会讲到超时）
        if (not self._deferred_input_requests) and get_parallel().pp_rank == 0:
            local_reqs = self._poll_timeout_aborts()   # 扫描有没有等太久的请求

        # ★ 从邮箱里把新请求全部取出来 ★
        self._deferred_input_requests.extend(
            self.request_receiver.recv_requests(local_reqs=local_reqs)
        )
        recv_reqs = self._deferred_input_requests   # 本轮要处理的请求列表
        self._deferred_input_requests = []          # （源码用切片删除，效果同）

        # ★ 逐条分发处理 ★
        self.process_input_requests(recv_reqs)
        return recv_reqs

    # ---- request_receiver.py（拆出去的收件组件）----
    def recv_requests(self, local_reqs=None):
        recv_reqs = self._pull_raw_reqs()  # 先把邮箱掏空
        # ...(跨 TP rank 广播、多模态还原等步骤，单卡场景基本是空操作，省略)...
        return recv_reqs

    def _pull_raw_reqs(self) -> Optional[List]:
        # 【Python 基础 31：非阻塞收包 + 异常当信号】
        # zmq.NOBLOCK：邮箱空就立刻抛 zmq.ZMQError 异常，而不是傻等。
        # 于是"把邮箱掏空"的标准写法就是一个 try/except 循环：
        recv_reqs = []
        while True:
            try:
                recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
            except zmq.ZMQError:   # 邮箱空了 → 抛异常 → 跳出循环
                break
            recv_reqs.append(recv_req)  # 收到一条就存一条，继续掏
        return recv_reqs


# =============================================================================
# 七、process_input_requests → handle_generate_request（L2943）→ _add_request_to_queue（L3480）
# =============================================================================
    # process_input_requests（L2224）的主体就是一个 for 循环 + 查分发表：
    #   for recv_req in recv_reqs:
    #       handler = self._request_dispatcher(recv_req)   # 按类型查表
    #       handler(recv_req)                              # 调用对应处理函数
    # 我们的 TokenizedGenerateReqInput 查到的是 handle_generate_request ↓

    def handle_generate_request(self, recv_req: TokenizedGenerateReqInput, ...):
        # 【Python 基础 32：*args 和 **kwargs】
        # def f(*args, **kwargs) 表示"接收任意个参数"：args 是位置参数元组，
        # kwargs 是关键字参数字典。这里 *args 在调用时会被"解包"传下去。
        with ExitStack() as mm_cleanup:  # ExitStack：可动态注册多个清理动作的
            # 上下文管理器，退出 with 块时统一执行（多模态资源释放用）
            self._handle_generate_request(recv_req, mm_cleanup)

    def _handle_generate_request(self, recv_req, mm_cleanup, ...):
        # ★ 把"线上传输格式"翻译成"调度器内部格式" ★
        # Req 是调度器内部表示一个请求的类：prompt 的 token id、采样参数、
        # 已生成的 token、状态（等待/运行中/结束）等等都挂在它身上。
        req = self._create_generation_req(
            recv_req,                 # recv_req.input_ids 就是分词结果
            recv_req.rid,             # 请求号：和主进程那边是同一个
            recv_req.input_ids,       # prompt 的 token id 列表
            recv_req.sampling_params, # 温度、top_p 等采样参数
            # ...(几十个可选字段，全部原样搬运，省略)...
        )
        # ...(session、beam 等分支省略)...
        # ★ 入队 ↓ ★
        self._add_request_to_queue(req)

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False):
        if not self._set_or_validate_priority(req):  # 优先级校验/兜底
            return
        # 【基础：== 判断 + raise 复习】disaggregation_mode 是"部署形态"，
        # NULL 表示普通单实例（我们这种），PREFILL/DECODE 是 PD 分离部署
        if self.disaggregation_mode == DisaggregationMode.NULL:
            # ★★★ 对 LMCache 最关键的一行 ★★★
            # 入队的同时发起"预取"：拿 prompt 的前缀去缓存系统问一问，
            # "这段开头你这儿有现成的 KV cache 吗？有就提前帮我搬上 NPU"。
            # 单 SGLang：tree_cache 是 RadixCache，内部没接外部存储，基本无事发生。
            # MP 模式：tree_cache 是 LMCacheUnifiedRadixCache，这一行会真的
            # 去 LMCache/远端取缓存 → 详见第 7 篇 _prefetch_kvcache。
            self._prefetch_kvcache(req)

            # 放进等待队列。它是一个普通 Python 列表，后面组批时从这里挑请求。
            self.waiting_queue.append(req)
        # ...(PD 分离的 PREFILL/DECODE 分支，省略)...


# =============================================================================
# 八、get_next_batch_to_run（L3894，节选）—— 每轮循环的"决策官"
# =============================================================================
    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)  # 打点装饰器（测耗时用）
    def get_next_batch_to_run(self, running_batch, last_batch) -> NextBatchPlan:
        # MP 模式相关：处理缓存系统的回执事件（第 7 篇的 check_hicache_events）
        self._process_hicache_events()

        # 把上一轮的 prefill 批里"还没生成完"的请求，并入 running_batch
        # （running_batch = 正在逐 token 生成的请求集合）
        # ...(filter_batch / merge_batch 细节省略)...

        # 两种选择：
        #   1) 有新请求在排队 → 尝试组一个 prefill 批（算 prompt）
        #   2) 没有 → 让 running_batch 继续decode（每个请求再吐一个 token）
        # 下面调用 get_new_batch_prefill（第九节）
        # ...(源码此处逻辑较长：先试 prefill，试不出来再回退到 decode 批，
        #     最终打包成 NextBatchPlan(batch_to_run=..., running_batch=...) 返回)...


# =============================================================================
# 九、get_new_batch_prefill（L4052）→ _get_new_batch_prefill_raw（L4079，节选）
# =============================================================================
    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        # 外面这层只多做一件事：prefill 延迟器（显存紧张时推迟 prefill），可忽略
        ret, running_batch = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=None,
            running_batch=running_batch,
        )
        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _get_new_batch_prefill_raw(self, ...):
        # 队列空或批已满 → 这轮不组 prefill 批
        if (
            running_batch.batch_is_full or len(self.waiting_queue) == 0
        ) and self.chunked_req is None:
            return None, running_batch

        # ★ 给等待队列排优先级 ★
        # calc_priority（schedule_policy.py L213）：默认策略按"到达顺序"排，
        # 还会顺手做前缀匹配打分（_compute_prefix_matches，L346）——
        # 多个请求开头相同时会被排到一起，让后面的请求直接命中前面算好的 KV。
        self.policy.calc_priority(
            self.waiting_queue, running_batch,
            processed_tokens=self.processed_tokens_counter,
        )

        # 【基础 33：省略号注释 = 简化】下面是组批核心（源码约 200 行，这里讲主干）：
        #   adder = PrefillAdder(...)          # 预算员：记录还能塞多少 token
        #   for req in self.waiting_queue:     # 按优先级从高到低遍历等待队列
        #       if adder.add_one_req(req):     # 试装一个请求进批
        #           break                       # 预算用完就停
        # 其中 add_one_req（schedule_policy.py L1395）内部会调用
        # tree_cache.match_prefix(...) 为请求查找可复用的前缀缓存——
        # ★ 单 SGLang 与 MP 模式的差异就在这一步 ★（第 7 篇详解）。
        # 另外，组批过程中还会调 check_prefetch_progress（L4241）检查
        # 第 7 节发起的预取搬回来了没有。
        # ...(组批细节省略；最终 new_batch = ScheduleBatch.init_new(...))...

        return new_batch, running_batch


# =============================================================================
# 十、run_batch（L4614，节选）—— 把批交给模型worker去算
# =============================================================================
    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
    def run_batch(self, batch: ScheduleBatch, pp_proxy_tensors=None):
        """Run a batch."""
        self.forward_ct += 1          # forward 计数器 +1
        # ...(profiler、休眠开关等旁路省略)...

        # ★★★ 调用第 5 篇的主角 ★★★
        # tp_worker 是"张量并行 worker"，包装了模型本身；
        # forward_batch_generation 负责真正在 NPU 上跑一次前向（第 5 篇详解）。
        # 注意：NPU 计算是异步的，这个函数返回时计算未必结束——
        # 结果对象先被塞进第五节的 result_queue，下一轮循环再处理。
        batch_result = self.tp_worker.forward_batch_generation(
            batch, pp_proxy_tensors=pp_proxy_tensors
        )
        return batch_result


# =============================================================================
# 十一、process_batch_result（L5074，节选）—— 处理上一批的输出
# =============================================================================
    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)
    def process_batch_result(self, batch, result):
        """处理一批前向的结果：更新每个请求的状态，把新 token 发给 detokenizer"""
        # 按这批的类型分派到具体处理函数
        if batch.forward_mode.is_decode():
            # decode 批：每个请求又吐了一个 token
            self.batch_result_processor.process_batch_result_decode(batch, result)
        elif batch.forward_mode.is_extend():
            # prefill 批：prompt 算完了，产出了第一个 token
            self.batch_result_processor.process_batch_result_prefill(batch, result)
        # ...(idle 等其他模式省略)...

        # 上面两个函数内部（第 6 篇会展开）都会做三件事：
        #   1. 把新 token 追加到 req.output_ids
        #   2. 判断请求是否结束（遇到 EOS / 到达长度上限）
        #   3. 调用 output_streamer.stream_output(...) 把 token 发给 detokenizer
        #      —— 这就是图 2 的 S7，返回链第 6 篇由此开始。
        self.tree_cache.flush_pending_backups()  # MP 相关：把该备份的 KV 落盘（第 7 篇）
        # ...(metrics 统计省略)...
