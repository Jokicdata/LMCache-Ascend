# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 2 篇】启动第二步：Engine 拉起三个进程 → HTTP 服务就绪
对应调用图：图 2 的 I3、I4、I5、I11（图 3 的 W1~W3 发生在子进程内部，见第 7 篇）

本篇你将学到的 Python 语法：
  classmethod（类方法）、元组解包、multiprocessing（多进程）、
  mp.Process / proc.start()、mp.Pipe（进程间管道）、lambda、uvicorn
"""


# =============================================================================
# 一、srt/entrypoints/http_server.py :: launch_server（L3125，节选）
#    —— 第 1 篇 run_server() 的 else 分支调用的就是它
# =============================================================================
def launch_server(
    server_args: ServerArgs,
    # 【Python 基础 9：默认参数】下面这些参数带 = 默认值，调用时不传就用默认的。
    # 把"要启动的函数"当参数传进来，是为了方便测试时替换成假的实现。
    init_tokenizer_manager_func: Callable = init_tokenizer_manager,
    run_scheduler_process_func: Callable = run_scheduler_process,
    run_detokenizer_process_func: Callable = run_detokenizer_process,
    # ...(其余可省参数)...
):
    """
    Launch SRT (SGLang Runtime) Server.

    引擎由三个角色组成：
      1. TokenizerManager：跑在主进程，负责分词，并把请求发给调度器
      2. Scheduler（子进程）：排队、组批、调模型前向，把产出的 token 发给 Detokenizer
      3. DetokenizerManager（子进程）：把 token id 翻译回文本，发回 TokenizerManager
    进程间通信用 ZMQ（就是第 1 篇 PortArgs 里那三个 ipc:// 邮箱）。
    """

    # ★ 第一步：把两个子进程和 TokenizerManager 全部拉起来 ★
    # 【Python 基础 10：元组解包】右边函数返回一个元组（可以理解为打包的多个值），
    # 左边用括号把每个位置的值接住，一次给 6 个变量赋值。
    (
        tokenizer_manager,      # 主进程里的分词管理器（第 3 篇主角）
        template_manager,       # 聊天模板管理器
        port_args,              # 三个 ipc 邮箱地址表（第 1 篇讲过）
        scheduler_init_result,  # 调度器启动结果（含"就绪等待"工具）
        subprocess_watchdog,    # 子进程看门狗：子进程死了要能发现
        _weight_cache_daemon_procs,
    ) = Engine._launch_subprocesses(  # ← 本篇第二节详讲
        server_args=server_args,
        init_tokenizer_manager_func=init_tokenizer_manager_func,
        run_scheduler_process_func=run_scheduler_process_func,
        run_detokenizer_process_func=run_detokenizer_process_func,
    )

    # ...(多机 rank>=1 分支、Rust 服务器分支：与本链无关，省略)...

    # ★ 第二步：一切就绪后，启动 HTTP 服务，开始监听端口 ★
    # 注意：从命令敲下到这里，模型已经加载完了；此后进程阻塞在 uvicorn
    # 的循环里，直到你按 Ctrl+C。第 3 篇的故事从 curl 进来开始。
    _setup_and_run_http_server(
        server_args,
        tokenizer_manager,
        template_manager,
        port_args,
        scheduler_init_result.scheduler_infos,
        subprocess_watchdog,
    )


# =============================================================================
# 二、srt/entrypoints/engine.py :: Engine._launch_subprocesses（L1129，节选）
#    —— 真正的"进程总装配"函数
# =============================================================================
class Engine:  # 【基础：class 复习】Engine 是引擎门面类，第 1 篇 __init__.py 里
    # 用 LazyImport 懒加载的就是它。

    # 【Python 基础 11：@classmethod 类方法】
    # 普通方法第一个参数是 self（实例）；类方法第一个参数是 cls（类本身），
    # 不需要先创建对象就能调用：Engine._launch_subprocesses(...)。
    @classmethod
    def _launch_subprocesses(
        cls,
        server_args: ServerArgs,
        init_tokenizer_manager_func: Callable,
        run_scheduler_process_func: Callable,  # 要在子进程里跑的函数（第 4 篇主角）
        run_detokenizer_process_func: Callable,  # 要在另一个子进程里跑的函数（第 6 篇主角）
        port_args: Optional[PortArgs] = None,
        placement_group=None,
    ) -> Tuple[TokenizerManager, TemplateManager, PortArgs, SchedulerInitResult, ...]:
        """在主进程建 TokenizerManager，在子进程建 Scheduler 和 Detokenizer。"""
        startup_tic = time.perf_counter()  # 记个时间戳，统计启动耗时用

        configure_logger(server_args)  # 配日志格式
        server_args.resolve_once()      # 配置定型（第 1 篇讲过）
        _set_envs_and_config(server_args)
        load_plugins()                  # 再兜底加载一次插件
        server_args.check_server_args() # 校验参数合法性，不合法直接抛异常

        publish(server_args, role="tokenizer")  # 把配置登记到全局上下文

        try:
            # 分配三个进程互通信的 ipc 邮箱地址（第 1 篇 PortArgs.init_new）
            if port_args is None:
                port_args = PortArgs.init_new(server_args)
            # ...(权重缓存守护进程等分支省略)...
        except BaseException:
            restore_context(context_before_publish)  # 失败就回滚配置上下文
            raise  # 【基础：raise】把异常继续往上抛，通知调用者"这里出错了"

        # ★ 第三步：拉起 Scheduler 子进程 ★
        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
            server_args, port_args, run_scheduler_process_func,
        )

        # ...(多机分支省略)...

        # ★ 第四步：拉起 Detokenizer 子进程 ★
        detoken_procs, detoken_names = cls._launch_detokenizer_subprocesses(
            server_args=server_args,
            port_args=port_args,
            run_detokenizer_process_func=run_detokenizer_process_func,
        )
        # 内部做法和拉 Scheduler 一模一样：mp.Process(target=...) + start()
        # 子进程里跑的 run_detokenizer_process 在第 6 篇详解。

        # ★ 第五步：在主进程里建 TokenizerManager ★
        # 单 tokenizer 模式（绝大多数部署）直接在主进程构造；
        # 它的 __init__ 会调 init_ipc_channels() 连上刚分配的 ZMQ 邮箱（第 3 篇）。
        tokenizer_manager, template_manager = init_tokenizer_manager_func(
            server_args, port_args
        )

        # ★ 第六步：等模型加载完成 ★
        # wait_for_ready() 会阻塞，直到 Scheduler 子进程发回"模型加载好了"。
        # 也就是说：curl 能打通之前，模型一定已经在 NPU 上就绪了。
        scheduler_init_result.wait_for_ready()

        # 把调度器上报的信息（比如最大输入长度）转交给 tokenizer_manager
        tokenizer_manager.max_req_input_len = scheduler_init_result.scheduler_infos[0][
            "max_req_input_len"
        ]

        # 启动看门狗线程：任何一个子进程意外退出，主进程要能感知并收尸
        subprocess_watchdog = SubprocessWatchdog(
            processes=list(scheduler_procs or []) + detoken_procs,
            process_names=[f"scheduler_{i}" for i in range(len(scheduler_procs or []))]
            + detoken_names,
        )
        subprocess_watchdog.start()

        # 把 6 样东西打包返回 → 回到第一节的元组解包处
        return (
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result,
            subprocess_watchdog,
            weight_cache_daemon_procs,
        )


# =============================================================================
# 三、Engine._launch_scheduler_processes（L894，节选）
#    —— "如何用 Python 创建子进程"的最标准写法
# =============================================================================
    @classmethod
    def _launch_scheduler_processes(
        cls,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
        *,
        placement_group=None,
    ):
        """用 multiprocessing 拉起调度器子进程。"""
        scheduler_procs = []  # 空列表，收集创建出来的进程对象
        # ...(dp controller 等分支判断省略)...

        # 两个 for 循环：流水线并行 pp_rank × 张量并行 tp_rank，
        # 单卡场景都只循环一次，创建 1 个调度器进程
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                # 【Python 基础 12：mp.Pipe 进程间管道】
                # 建一根双向/单向"水管"，一头 writer 一头 reader，
                # 子进程可以通过它把启动信息发回父进程。
                reader, writer = mp.Pipe(duplex=prelaunch_dp_schedulers)
                gpu_id = ...  # 计算这个进程用哪张卡（NPU 同理）

                # 【Python 基础 13：创建进程对象 mp.Process】
                # target=子进程里要执行的函数；args=传给它的参数元组。
                # 注意：此时还没有真正启动，只是创建了"进程对象"。
                proc = mp.Process(
                    target=run_scheduler_process_func,  # ← 第 4 篇主角 run_scheduler_process
                    args=(server_args, port_args, gpu_id, tp_rank, pp_rank, None, writer),
                )
                # 【基础 14：with 上下文管理器】进入 with 块时先做准备工作（这里是
                # 设置显存优化/NUMA 绑定），退出时自动恢复，哪怕中间抛异常。
                with (
                    memory_saver_adapter.configure_subprocess(),
                    numa_utils.configure_subprocess(server_args, gpu_id),
                ):
                    proc.start()  # ★ 真正 fork/spawn 出子进程的一行！
                    # start() 之后，run_scheduler_process 函数就在一个
                    # 全新的 Python 进程里运行，拥有独立的内存空间——
                    # 这就是为什么 Scheduler 与主进程只能靠 ZMQ 传消息。

                scheduler_procs.append(proc)  # 创建一个就登记一个
                scheduler_pipe_readers.append(reader)

        # 用一根 Pipe 等（single 卡场景）所有调度器发回"我准备好了"
        def wait_for_ready():
            infos = _wait_for_scheduler_ready(scheduler_pipe_readers, scheduler_procs)
            # ...(信息整理省略)...

        # ...(dp controller 分支省略)...
        scheduler_init_result = SchedulerInitResult(
            scheduler_procs=scheduler_procs,
            scheduler_pipe_readers=scheduler_pipe_readers,
            # ...(其余字段省略)...
        )
        return scheduler_init_result, scheduler_procs


# =============================================================================
# 四、srt/entrypoints/http_server.py :: _setup_and_run_http_server（L2841，节选）
#    —— 主进程最后的动作：把 FastAPI 应用跑起来
# =============================================================================
def _setup_and_run_http_server(
    server_args: ServerArgs,
    tokenizer_manager,          # Engine 造好的分词管理器
    template_manager,
    port_args: PortArgs,
    scheduler_infos: List[Dict],
    subprocess_watchdog: Optional[SubprocessWatchdog],
    # ...(其余可省参数)...
):
    """Set up global state, configure middleware, and run uvicorn."""

    # 把 tokenizer_manager 存进 FastAPI 应用的全局状态里。
    # 【Python 基础 15：app.state 是什么】FastAPI 的应用对象 app 上有个 state
    # 属性，相当于"全局储物柜"。第 3 篇你会看到路由函数通过
    # raw_request.app.state.xxx 把它再取出来用。
    set_global_state(
        _GlobalState(
            tokenizer_manager=tokenizer_manager,
            template_manager=template_manager,
            scheduler_info=scheduler_infos[0],
        )
    )

    # 把看门狗挂在 tokenizer_manager 上（SIGQUIT 处理要用，与本链关系不大）
    if tokenizer_manager is not None:
        tokenizer_manager._subprocess_watchdog = subprocess_watchdog

    # 单 tokenizer 模式：把参数直接挂到 app 对象上（又一个"储物柜"用法）
    if get_serving().tokenizer_worker_num == 1:
        app.is_single_tokenizer_mode = True
        app.server_args = server_args
        app.warmup_thread_kwargs = dict(  # dict() 建"键值对字典"，和 {...} 等价
            server_args=server_args,
            launch_callback=launch_callback,
            execute_warmup_func=execute_warmup_func,
        )
        # ...(API key 中间件分支省略)...

    try:
        set_uvicorn_logging_configs(server_args)

        # ★★★ 最核心的一行（简化后）★★★
        # uvicorn 是一个高性能的 Python Web 服务器；这一行执行后，
        # 进程就"陷"在这里不停地接收 HTTP 连接、分发请求，永不停歇。
        # 真实代码分支较多（HTTP/2、SSL 证书热更新等），主干是：
        #
        #     config = uvicorn.Config(
        #         app,                        # FastAPI 应用（第 3 篇的路由都挂在它上面）
        #         host=get_serving().host,    # 监听地址，如 0.0.0.0
        #         port=get_serving().port,    # 监听端口，如 31000
        #         log_level=...,              # 访问日志级别
        #         loop="uvloop",              # 用 uvloop 加速 asyncio 事件循环
        #     )
        #     server = uvicorn.Server(config)
        #     server.run()                    # ← 阻塞在这里，直到 Ctrl+C
        #
        # 至此启动链全部走完（对应图 2 的 I11、I12）：
        # 三个进程 + 三条 ZMQ 邮箱 + 一个监听中的 HTTP 端口，全部就绪。
        # ...(HTTP/2 与 SSL 分支的实际代码省略，主干逻辑如上注释)...
    finally:
        # 退出时做清理：关掉看门狗等
        # ...(清理逻辑省略)...
        pass
