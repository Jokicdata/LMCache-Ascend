# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 6 篇】输出返回链：Detokenizer 把 token id 翻译回文字
对应调用图：图 2 的 D1、D2、D3、D4、R18、R19

本篇你将学到的 Python 语法：
  类的继承与方法重写（super()）、列表切片 [a:b]、zip 拉链配对、
  列表推导式、字典的有序性
"""


# =============================================================================
# 〇、先说明：token 是怎么从调度器发过来的（第 4 篇结尾的衔接）
# =============================================================================
# 调度器 process_batch_result 处理完一批后，会调用
#   output_streamer.stream_output(...)  （scheduler 侧，图 2 的 S7）
# 它把这一批的结果打包成 BatchTokenIDOutput 对象：
#   rids            这批请求的请求号列表，如 ["req-1"]
#   decode_ids      每个请求"新生成"的 token id，如 [[358, 272]]
#   read_offsets    每个请求"已经翻译过多少个 token"的进度表
#   finished_reasons 每个请求的结束原因（没结束就是 None）
# 然后通过 ZMQ 的 PUSH socket 发进 detokenizer_ipc_name 邮箱。
# 下面第 1 节启动的进程，就是从这个邮箱里收件的。


# =============================================================================
# 一、srt/managers/detokenizer_manager.py :: run_detokenizer_process（L545，节选）
#    —— Detokenizer 子进程的入口（第 2 篇 mp.Process 的 target）
# =============================================================================
def run_detokenizer_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    detokenizer_manager_class=DetokenizerManager,  # 把类当默认参数（方便测试替换）
):
    kill_itself_when_parent_died()   # 注册一个保险：父进程死了我就自杀
    setproctitle.setproctitle("sglang::detokenizer")  # 改进程名，ps 里好认
    load_plugins()
    configure_logger(server_args)
    publish(server_args, role="detokenizer")

    # ★ 创建管理器并进入死循环（和调度器一样的套路）★
    detokenizer_manager_class(server_args, port_args).event_loop()


# =============================================================================
# 二、DetokenizerManager.__init__（L108，节选）—— 四步初始化
# =============================================================================
class DetokenizerManager(MultiHttpWorkerDetokenizerMixin):
    """DetokenizerManager is a process that detokenizes the token ids."""

    def __init__(self, server_args: ServerArgs, port_args: PortArgs):
        # 第 1 步：接上邮箱（收调度器的、发给主进程的）
        self.init_ipc_channels(port_args, server_args)
        # 第 2 步：加载 tokenizer（和主进程用的是同一份词表文件）
        self.init_tokenizer(server_args)
        # 第 3 步：初始化运行状态（存"每个请求翻译到哪了"的进度表）
        self.init_running_status(server_args)
        # 第 4 步：建分发表（收到的消息类型 → 处理函数）
        self.init_request_dispatcher()

    def init_ipc_channels(self, port_args: PortArgs, server_args: ServerArgs):
        context = zmq.Context(2)   # 注意：这里是同步版 Context（本进程没有 asyncio）
        # 收件：从"调度器→detokenizer"邮箱 PULL
        self.recv_from_scheduler = get_zmq_socket(
            context, zmq.PULL, port_args.detokenizer_ipc_name, True
        )
        # 发件：往"detokenizer→主进程"邮箱 PUSH（第 3 篇 handle_loop 在那头收）
        self.send_to_tokenizer = get_zmq_socket(
            context, zmq.PUSH, port_args.tokenizer_ipc_name, False
        )

    def init_request_dispatcher(self):
        # 和调度器一样的"类型→函数"分发表（第 4 篇基础 29 讲过）
        self._request_dispatcher = TypeBasedDispatcher(
            [
                # ★ 我们的 token id 结果 → handle_batch_token_id_out ★
                (BatchTokenIDOutput, self.handle_batch_token_id_out),
                (BatchEmbeddingOutput, self.handle_batch_embedding_out),
                # ...(GC 冻结、日志配置两种控制消息，省略)...
            ]
        )


# =============================================================================
# 三、event_loop（L184）—— Detokenizer 的心脏，只有 7 行
# =============================================================================
    def event_loop(self):
        """The event loop that handles requests"""
        while True:  # 永动循环（基础 26）
            # 【Python 基础 38：阻塞式收包】和调度器的 NOBLOCK 不同，
            # 这里不传 NOBLOCK：邮箱空就原地等，有消息才醒——因为除了
            # 翻译 token 它没有别的事干，不需要空转。
            recv_obj = sock_recv(self.recv_from_scheduler)

            # 查分发表并调用处理函数，返回值是要发回去的结果（可能为 None）
            output = self._request_dispatcher(recv_obj)
            if output is not None:  # 【基础：is not None 判空】
                # 发回主进程 → 第 3 篇第七节 handle_loop 收到
                sock_send(self.send_to_tokenizer, output)


# =============================================================================
# 四、handle_batch_token_id_out（L450，节选）—— 处理函数主干
# =============================================================================
    def handle_batch_token_id_out(self, recv_obj: BatchTokenIDOutput):
        # ★ 核心：把 token id 翻译成文本字符串（第五节详讲）★
        output_strs = (
            self._decode_batch_token_id_output(recv_obj)
            if len(recv_obj.rids) > 0        # 批非空才翻译
            else []                          # 空批（心跳批）直接给空列表
        )  # ↑【基础：条件表达式 A if 条件 else B】三元表达式的 Python 写法

        # 把翻译结果和一堆统计字段重新打包成 BatchStrOutput（文本版结果）
        return BatchStrOutput(
            rids=recv_obj.rids,                      # 原样带上的请求号
            finished_reasons=recv_obj.finished_reasons,  # 结束原因
            output_strs=output_strs,                 # ★ 翻译出来的增量文本 ★
            prompt_tokens=recv_obj.prompt_tokens,    # prompt 的 token 数
            completion_tokens=recv_obj.completion_tokens,  # 已生成的 token 数
            cached_tokens=recv_obj.cached_tokens,    # ★ 命中缓存的 token 数（LMCache 指标）★
            # ...(logprob、投机采样统计等几十个字段，全部原样搬运，省略)...
        )


# =============================================================================
# 五、_decode_batch_token_id_output（L310，节选）—— 增量翻译的精髓
# =============================================================================
    def _decode_batch_token_id_output(self, recv_obj: BatchTokenIDOutput):
        bs = len(recv_obj.rids)   # 这批有几个请求
        vocab_size = self.vocab_size

        # decode_status：每个请求一行进度的字典 {rid: DecodeStatus}
        # DecodeStatus 里有三个关键数字：
        #   decoded_text  已经确定、发给用户的文本
        #   decode_ids    目前为止全部的生成 token id
        #   read_offset   已经翻译过的 token 数（避免重复翻译）
        #   surr_offset   "安全翻译起点"（见下面的防截断讲解）
        read_ids, surr_ids = [], []
        for i in range(bs):          # 【基础：range(n)】生成 0..n-1，逐个请求处理
            rid = recv_obj.rids[i]
            if rid not in self.decode_status:      # 【基础：in 判断成员】第一次见
                # 新建一行进度，decode_ids 从本批带来的初始 token 开始
                s = DecodeStatus(
                    decoded_text=recv_obj.decoded_texts[i],
                    decode_ids=self._clamp_decode_ids(
                        recv_obj.decode_ids[i], vocab_size  # 越界 id 夹紧，防崩溃
                    ),
                    surr_offset=0,
                    read_offset=recv_obj.read_offsets[i],
                )
                self.decode_status[rid] = s
            else:                                   # 老朋友：进度续上
                s = self.decode_status[rid]
                s.decode_ids.extend(                # 【基础：list.extend】把另一个
                    self._clamp_decode_ids(recv_obj.decode_ids[i], vocab_size)
                )                                   # 列表的元素逐个追加进来

            # 【Python 基础 39：列表切片】
            # lst[a:b] 取出下标 a 到 b-1 的一段（左闭右开），b 省略就是取到底。
            # 下面两行是增量翻译的关键：
            #   read_ids：从"安全起点"到末尾的 token —— 尝试翻译
            #   surr_ids：从"安全起点"到"已读位置"的 token —— 确认稳定、不会变的部分
            read_ids.append(
                self.trim_matched_stop(          # 如果撞上了停止词，把停止词之后的内容裁掉
                    s.decode_ids[s.surr_offset :],
                    recv_obj.finished_reasons[i],
                    recv_obj.no_stop_trim[i],
                )
            )
            surr_ids.append(s.decode_ids[s.surr_offset : s.read_offset])

        # 调用 tokenizer 翻译（分词器的逆操作：token id 列表 → 字符串）
        # 为什么要分 surr（确定区）和 read（尝试区）两份？
        # 因为一个中文字/emoji 常由 2~3 个 token 拼成：只拿到前半个 token 时
        # 翻译出来是乱码或空串。所以"确定区"直接发，"尝试区"只用于判断
        # 是否撞停止词；等更多 token 到了，下一次循环再把它纳入确定区。
        if not self.disable_tokenizer_batch_decode:
            surr_texts = self._grouped_batch_decode(surr_ids, ...)  # 确定区文本
            read_texts = self._grouped_batch_decode(read_ids, ...)  # 尝试区文本
        # ...(逐条翻译的备用分支省略)...

        # 随后（源码继续）：
        #   1. 算出"确定区比上次多发出去的部分" = 本次增量文本
        #   2. 更新 surr_offset / read_offset / decoded_text
        #   3. 把每个请求的增量文本拼进 results 列表返回
        # 这个增量就是 curl 屏幕上新冒出来的那一小段话。
        # ...(收尾逻辑省略，主干如上)...


# =============================================================================
# 六、LimitedCapacityDict（L520）—— 一个"自动淘汰最老条目"的字典
#    顺手学三个语法：继承、方法重写、super()
# =============================================================================
class LimitedCapacityDict(OrderedDict):  # 【Python 基础 40：继承】
    # 括号里写父类名，表示"继承 OrderedDict 的全部能力，再加点自己的规矩"。
    # OrderedDict 是"记住插入顺序"的字典（Python 3.7 的普通 dict 也记顺序，
    # 这里主要用它的 popitem(first) 能力）。

    def __init__(self, capacity: int, *args, **kwargs):
        # 【基础 41：super()】调用父类的构造函数，先把父类那部分初始化好
        super().__init__(*args, **kwargs)
        self.capacity = capacity     # 最多存多少个请求的翻译进度

    def __setitem__(self, key, value):  # 【基础 42：方法重写】
        # __setitem__ 是 d[key] = value 背后调用的魔术方法。
        # 这里重写它：每次写入前先检查容量。
        if len(self) >= self.capacity:
            # 满了就弹出最老的一条（last=False 表示从最早的一端弹）
            self.popitem(last=False)
        super().__setitem__(key, value)  # 再按父类的正常方式写入


# =============================================================================
# 七、闭环：回到主进程（第 3 篇第七节的回顾）
# =============================================================================
# sock_send(self.send_to_tokenizer, BatchStrOutput) 之后：
#   主进程 handle_loop 的 await async_sock_recv(...) 被唤醒
#   → _handle_batch_output 按 rid 找到请求状态，取出增量文本
#   → 唤醒 generate_request 的 yield
#   → serving_chat 的 async for 收到，包成 SSE 帧："data: {...}\n\n"
#   → uvicorn 写回 HTTP 连接 → curl 屏幕上新出现一小段文字
# 整条请求链闭环完成（图 2 的 D4 → R18 → R19）。
