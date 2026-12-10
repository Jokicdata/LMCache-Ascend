# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 3 篇】请求入口：HTTP 路由 → OpenAIServingChat → TokenizerManager
对应调用图：图 2 的 R1、R2、R3、R18（以及图上没画到的一层 serving_chat，本篇补全）

本篇你将学到的 Python 语法：
  @app.post 路由装饰器、async def / await（异步协程）、async for、
  异步生成器（async def + yield）、zmq 的 PULL/PUSH、while True 循环
"""


# =============================================================================
# 一、srt/entrypoints/http_server.py :: openai_v1_chat_completions（L1871）
#    —— curl 的 HTTP 请求进入 Python 世界的"着陆点"
# =============================================================================
# 【Python 基础 16：@app.post(...) 带参数的装饰器】
# 第 1 篇讲过 @dataclasses.dataclass，这里的 @app.post("/v1/chat/completions")
# 是同一个语法：装饰器作用于下面这个函数，把它"登记"到 FastAPI 的路由表里，
# 内容是：「POST 方法 + /v1/chat/completions 路径 → 回调 openai_v1_chat_completions」。
# 登记动作发生在模块加载时（也就是第 2 篇 uvicorn 启动之前），
# 所以代码里看不到"谁调用了它"——是 uvicorn 收到 HTTP 请求后按路由表回调的。
@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_chat_completions(  # 【基础 17：async def】定义"协程函数"。
    # 调用它不会立刻执行函数体，而是返回一个"协程对象"，必须被 await 才会跑。
    # 好处：等待网络/磁盘这类慢操作时，事件循环可以去处理别的请求，不阻塞。
    request: ChatCompletionRequest,  # FastAPI 自动把 JSON 请求体解析成这个对象
    raw_request: Request,             # 原始 HTTP 请求对象（能读 header、app 状态等）
):
    """OpenAI-compatible chat completion endpoint."""
    return model_json_response(
        # 【基础 18：await】等待右边这个协程跑完并拿到结果。
        # raw_request.app 就是第 2 篇那个 FastAPI app 对象；
        # .state 是它的"全局储物柜"，openai_serving_chat 是启动时存进去的
        # OpenAIServingChat 实例（专门处理 chat 格式的类）。
        await raw_request.app.state.openai_serving_chat.handle_request(
            request, raw_request
        )
    )


# =============================================================================
# 二、srt/entrypoints/openai/serving_base.py :: handle_request（L80，节选）
#    —— 所有 OpenAI 接口共用的"总入口模板"
# =============================================================================
    async def handle_request(
        self,  # 【基础 19：self】类的方法第一个参数永远是 self，代表"当前这个
        # 对象自己"。外部调用时写 obj.method()，Python 会自动把 obj 传给 self。
        request: OpenAIServingRequest,
        raw_request: Request,
    ):
        received_time = monotonic_time()  # 记录收到请求的时刻（算时延用）

        try:
            # 第 1 步：校验请求合法性（模型名存在吗？参数越界吗？）
            error_msg = self._validate_request(request)
            if error_msg:  # 【基础：非空字符串当 True】有错误信息就提前返回错误响应
                return self.create_error_response(error_msg)

            # 第 2 步：把 OpenAI 格式转成 SGLang 内部格式（渲染聊天模板 + 分词）
            # 【基础 20：run_in_executor——别堵住事件循环】
            # 分词是 CPU 密集操作，直接做会卡住整个事件循环（其他请求都动不了）。
            # 所以丢进线程池执行，当前协程 await 等结果，事件循环继续服务别人。
            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                None, self._convert_to_internal_request, request, raw_request
            )

            adapted_request.received_time = received_time

            # 第 3 步：按"是否流式"分两条路
            # hasattr(x, "stream")：判断对象有没有 stream 这个属性
            if hasattr(request, "stream") and request.stream:
                # ★ 我们的 curl 是流式请求（SSE），走这条 ★
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                # 非流式：一次性等完整结果再返回 JSON
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:  # 【基础：捕获特定异常】只接住这两种错误，
            # 转成规范的错误响应；其他异常会继续往上抛
            return self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
        except ValueError as e:
            return self.create_error_response(
                message=str(e), err_type="BadRequest", status_code=400
            )


# =============================================================================
# 三、srt/entrypoints/openai/serving_chat.py :: _handle_streaming_request（L2413）
#    和 _generate_chat_stream（L2440，节选）—— SSE 流式响应的来源
# =============================================================================
    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse:
        """Handle streaming chat completion request"""
        # 注意：调用 _generate_chat_stream() 并不会执行它，只是拿到一个
        # "异步生成器对象"（因为它的函数体里有 yield，见下一节）。
        generator = self._generate_chat_stream(adapted_request, request, raw_request)

        # 【Python 基础 21：异步生成器的"第一口"要手动启动】
        # 生成器的函数体在你第一次取值时才开始执行。这里先手动取第一个值，
        # 目的：如果请求有问题（比如超出上下文长度），能在 HTTP 200 发出之前
        # 就变成一个干净的 400 错误，而不是"先 200 后报错"。
        try:
            first_chunk = await generator.__anext__()  # __anext__ = 异步版的"取下一个"
        except ValueError as e:
            return self.create_error_response(str(e))

        # 定义一个"补上第一口"的小生成器：先把 first_chunk 吐出去，
        # 再把剩余的 chunk 依次转发
        async def prepend_first_chunk():
            yield first_chunk          # 【基础 22：yield】生成器语法：吐出一个值后
            async for chunk in generator:  # 暂停，下次被取值时从暂停处继续执行
                yield chunk

        # ★ 这就是 SSE！★
        # StreamingResponse 会一边生成一边把每个 yield 出来的字符串写回 curl，
        # media_type="text/event-stream" 告诉客户端"这是 SSE 流"。
        return StreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )

    async def _generate_chat_stream(  # 【基础 23：async def + yield = 异步生成器】
        self,                            # 和普通生成器一样"惰性执行"，但每次
        adapted_request: GenerateReqInput,  # 取值要 await，适合"边到边吐"的流式场景
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> AsyncGenerator[str, None]:
        created = int(time.time())
        parser_dict = {}       # 【基础：字典 dict】键值对容器，这里存每个 choice 的解析器
        stream_offsets = {}    # 记录已发送的文本偏移，避免重复发
        # ...(一堆流式状态字典，作用类似，省略)...

        try:
            # ★★★ 整条链路最关键的一行 ★★★
            # async for：异步地"逐个"拿结果。每拿到一片，循环体执行一轮。
            # generate_request 是第 4 节要讲的异步生成器——它 yield 一次，
            # 这里就收到一次，下面就把这一小段文本包成 SSE 帧发回去。
            async for content in self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            ):
                index = content.get("index", 0)  # dict.get：取不到就给默认值 0

                # 从 meta_info（元信息字典）里掏出 token 数等统计字段
                prompt_tokens[index] = self._reported_prompt_tokens(
                    content["meta_info"]
                )
                completion_tokens[index] = content["meta_info"].get("completion_tokens", 0)
                cached_tokens[index] = content["meta_info"].get("cached_tokens", 0)
                # cached_tokens 就是你做 LMCache 实验时关心的"命中缓存 token 数"！

                finish_reason = content["meta_info"].get("finish_reason", None)
                finish_reason_type = finish_reason["type"] if finish_reason else None

                # ...(把增量文本包成 OpenAI 格式的 chunk 并 yield，细节省略)...
                # yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            # 循环结束 = 生成结束，最后发一个带 finish_reason 的收尾帧
            # ...(收尾逻辑省略)...
        # ...(异常处理省略)...


# =============================================================================
# 四、srt/managers/tokenizer_manager.py :: init_ipc_channels（L676）
#    —— 主进程的"两部收发机"（构造 TokenizerManager 时被 __init__ 调用）
# =============================================================================
    def init_ipc_channels(self, port_args: PortArgs):
        # zmq.asyncio.Context：ZMQ 的"异步版上下文"，socket 都从它这里创建
        context = zmq.asyncio.Context(2)

        # 【Python 基础 24：ZMQ 的 PULL / PUSH 模式】
        # PUSH（发件）↔ PULL（收件）必须配对使用，像一根单向水管：
        #   tokenizer --PUSH--> scheduler_input 邮箱 --PULL--> scheduler
        #   detokenizer --PUSH--> tokenizer 邮箱 --PULL--> tokenizer（下面这行）
        self.recv_from_detokenizer = get_zmq_socket(
            context, zmq.PULL, port_args.tokenizer_ipc_name, True
        )
        # 发给调度器的 socket：往 scheduler_input_ipc_name 邮箱里投递
        self.send_to_scheduler = get_zmq_socket(
            context, zmq.PUSH, port_args.scheduler_input_ipc_name, True
        )
        # ...(多 tokenizer 模式分支省略)...

    def _dispatch_to_scheduler(self, obj: Any) -> None:
        # 【基础 25：sock_send】把 Python 对象 pickle 序列化成字节流，
        # 写进 PUSH socket → ZMQ 引擎 → 调度器进程那头的 PULL socket。
        # 进程边界两边"传对象"就是这么实现的。
        sock_send(self.send_to_scheduler, obj)


# =============================================================================
# 五、TokenizerManager.generate_request（L895，节选）—— 主进程侧的请求状态机
# =============================================================================
    async def generate_request(  # 异步生成器：一边往调度器发请求，一边等结果逐片吐回
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()  # 确保后台收件循环（第 6 节）已启动

        obj.normalize_batch_and_arguments()  # 规范化参数（batch 拆分、默认值填充）
        self._set_default_priority(obj)

        # isinstance(obj, GenerateReqInput)：判断 obj 是不是这个类的实例
        if isinstance(obj, GenerateReqInput) and obj.max_thinking_tokens is not None:
            # ...(thinking 相关校验，省略)...
            pass

        # 给这个请求登记一个"状态对象"（ReqState），key 是请求号 rid。
        # 之后调度器的回复就是靠 rid 找回对应请求的。
        self._init_req_state(obj, request)
        request_states = {
            rid: self.rid_to_state[rid]
            for rid in ([obj.rid] if obj.is_single else obj.rid)
        }  # 【基础：字典推导式】{键: 值 for ...}，一行批量建字典

        try:
            # ...(暂停/权重更新锁等通用等待逻辑省略)...

            # ★ 单条请求路径（我们的 curl 就是单条）★
            if obj.is_single:
                # 第 1 步：分词。_tokenize_one_request 返回 TokenizedGenerateReqInput
                # —— 里面装着 input_ids（token id 列表）、采样参数、rid 等
                tokenized_obj = await self._tokenize_one_request(obj)

                # 第 2 步：发给调度器（下一节详讲）
                await self._send_one_request(tokenized_obj)

                # 第 3 步：等结果。_wait_one_response 也是一个异步生成器，
                # 它从该请求的 asyncio 队列里不断取片段并 yield；
                # yield 出去的东西最终被第 3 节的 async for 接住，包成 SSE。
                async for response in self._wait_one_response(obj, request):
                    yield response
            else:
                # batch 请求路径（一次 curl 带多条 prompt），逻辑类似，从略
                async for response in self._handle_batch_request(
                    obj, request, request_states
                ):
                    yield response
        except BaseException:
            # 失败时清理状态登记，防止内存泄漏；dispatched 的要通知调度器取消
            self._release_req_states_on_failure(request_states)
            raise


# =============================================================================
# 六、_send_one_request（L1769，节选）—— 真正"把请求投进邮箱"的函数
# =============================================================================
    async def _send_one_request(
        self,
        tokenized_obj: Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput],
    ):
        dispatched = False  # 标记位：是否已成功投递
        try:
            # 多模态特征用共享内存传输（图片/视频的大块数据不走 pickle，省拷贝）
            prepared_mm_items = (
                await self.cuda_vmm_feature_transport.prepare_for_dispatch_async(
                    (tokenized_obj.mm_inputs,)
                )
            )
            # wrap_shm_features（mm_utils.py L1543）：把多模态特征包装成共享内存句柄
            tokenized_obj = wrap_shm_features(tokenized_obj)
            tokenized_obj.wrap_pickle_fields()  # 大字段预先 pickle 成字节，加快传输

            # ★ 投递动作 ★ 调用第 4 节的 _dispatch_to_scheduler，
            # 请求对象经 ZMQ 飞进调度器进程（第 4 篇的故事从那头开始）
            self._dispatch_to_scheduler(tokenized_obj)
            self._mark_state_dispatched(tokenized_obj.rid)  # 状态机标记"已发出"
            dispatched = True
            # ...(时间统计与 encoder 分支省略)...
        finally:
            # 【基础：try/finally 复习】没投递成功就撤销刚才准备的共享内存
            if not dispatched:
                self.cuda_vmm_feature_transport.cancel_for_dispatch(prepared_mm_items)
                # ...(positional_embeds 的取消，省略)...


# =============================================================================
# 七、handle_loop（L2465）与 _handle_batch_output（L2480，节选）
#    —— 主进程的"后台收件线程"：调度器的回复从这里进来
# =============================================================================
    async def handle_loop(self):
        """The event loop that handles requests"""
        # 【Python 基础 26：while True 无限循环】后台任务的标准写法：
        # 永远循环收消息，除非整个服务退出。
        while True:
            # await 阻塞在这里等消息，收到才往下走（不占 CPU）
            recv_obj = await async_sock_recv(self.recv_from_detokenizer)

            # isinstance 多类型判断：文本结果 / 向量结果 / token id 结果
            if isinstance(
                recv_obj,
                (BatchStrOutput, BatchEmbeddingOutput, BatchTokenIDOutput),
            ):
                await self._handle_batch_output(recv_obj)
            else:
                # 非结果类消息（如 abort 确认、缓存事件）走另一个分发表
                self._result_dispatcher(recv_obj)
            self.last_receive_tstamp = real_time()

    async def _handle_batch_output(self, recv_obj) -> None:
        # 遍历这批结果里的每个 rid。
        # 【基础 27：enumerate】同时给出"下标 i"和"元素 rid"，i 用来对齐平行数组
        for i, rid in enumerate(recv_obj.rids):
            # 按 rid 找回第 5 节登记的状态对象
            state = self.rid_to_state.get(rid, None)
            if state is None:  # 找不到（已取消/健康检查等），跳过
                continue

            # 组装 meta_info 字典：结束原因、prompt token 数、重算次数……
            # 这些字段最终会出现在 SSE 帧的 choices[0].delta 同级的 meta 里
            meta_info = {
                "id": rid,
                "finish_reason": recv_obj.finished_reasons[i],
                "prompt_tokens": recv_obj.prompt_tokens[i],
                "weight_version": self.config_value("weight_version"),
                "num_retractions": recv_obj.retraction_counts[i],
            }
            # ...(logprob、metrics 等分支省略)...

            # ★ 关键收尾（源码在函数更深处）★
            # 把 {text, meta_info} 追加进该请求的状态对象，并唤醒
            # _wait_one_response 里正在 await 的 asyncio 队列 ——
            # 于是第 5 节 generate_request 的 yield 被触发，
            # 第 3 节的 async for 收到这一片，包成 SSE 发给 curl。
            # 一圈闭环就此完成（对应图 2 的 R18 → R19）。
