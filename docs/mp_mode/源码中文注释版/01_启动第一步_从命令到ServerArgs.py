# -*- coding: utf-8 -*-
"""
=============================================================================
【源码中文注释版 · 第 1 篇】启动第一步：从终端命令到 ServerArgs
=============================================================================
对应调用图：图 2 的 C1、I1、I2、I2b、I5（PortArgs 部分）

阅读顺序建议（共 7 篇，按一次请求的真实执行顺序排列）：
    01 启动第一步：命令 → __init__.py → launch_server.py → ServerArgs   （本文件）
    02 启动第二步：Engine 拉起子进程 → HTTP 服务就绪
    03 请求入口：HTTP 路由 → OpenAIServingChat → TokenizerManager
    04 调度大脑：Scheduler 的接收 / 排队 / 组批
    05 前向计算：TpWorker → ModelRunner（NPU 上跑模型）
    06 输出返回：Detokenizer → TokenizerManager → SSE 流式响应
    07 MP 模式：LMCacheUnifiedRadixCache 的武装 / 冷请求 / 热请求

说明：
- 下面的代码都是 SGLang v0.5.23 的真实源码（容器内实测版本）。
- 与调用链无关的分支用 `# ...(无关分支省略)...` 代替，保证你看到的每一行
  都在这条链上，不会迷路。
- 注释从 Python 最基础的语法讲起：import 是什么、__name__ 是什么、
  装饰器怎么用、class / self / __init__ 是什么，都会在第一次出现时解释。
=============================================================================
"""


# =============================================================================
# 一、sglang/__init__.py（节选）—— 整个包最先被执行的文件
# =============================================================================
# 【Python 基础 1：import 的副作用】
# 当你在终端执行 `python -m sglang.launch_server` 时，Python 解释器会：
#   1) 在 sys.path（一个目录列表）里寻找名为 sglang 的"包"（就是一个含
#      __init__.py 的文件夹）。所以源码放哪个目录都行，只要那个目录在
#      sys.path 里（pip install 的包在 site-packages 里，自动就在）。
#   2) 找到后，立刻从头到尾执行 sglang/__init__.py 里写在"模块级"的代码
#      （顶格写的代码，不在任何 def/class 里面的代码）。
#   3) 之后才轮到 sglang/launch_server.py 被当作 __main__ 模块执行。
# 这就是为什么说"一次启动最先执行的是 __init__.py 的模块级代码"。

"""SGLang public API."""  # 文件第一行的字符串叫"文档字符串"(docstring)，
# 只是说明文字，不产生任何动作。

import platform as _platform  # 【基础：import X as 别名】导入标准库 platform，
# 起个别名 _platform。下划线开头的名字是一种约定：表示"模块内部使用"。
import sys as _sys  # 标准库 sys：sys.argv 是命令行参数列表，sys.platform 是操作系统名

# 【基础：from X import Y】只把 X 模块里的 Y 这一个名字拿进来，
# 后面可以直接写 Y，不用写 X.Y。
from sglang.srt.environ import (
    redirect_third_party_caches as _redirect_third_party_caches,
)

_redirect_third_party_caches()  # 模块级"函数调用"：import 这个包的瞬间就会执行！
# 作用：把 HuggingFace 等第三方库的缓存目录重定向，必须赶在 torch 导入之前做。

if _sys.platform == "darwin" and _platform.machine() == "arm64":
    # 【基础：if 条件 + and】两边都为 True 才进入分支；这里判断"是不是 Mac M 系列芯片"
    from sglang._platform_stubs import install_platform_stubs as _install_platform_stubs

    _install_platform_stubs()

from sglang.srt.utils.hf_transformers_patches import apply_all as _apply_hf_patches

_apply_hf_patches()  # 同样是 import 时就执行的模块级调用：给 transformers 打补丁

from sglang.lang.api import (  # 一次性导入很多名字：括号内可以换行
    Runtime,
    assistant,
    # ...(与调用链无关的接口名省略)...
)
from sglang.lang.global_config import global_config

# 【Python 基础 2：懒加载 LazyImport】
# 直接 import torch 会花好几秒并占用大量内存。LazyImport 把"真正的 import"
# 推迟到第一次用到这个名字时才做——这是大框架常见的启动加速技巧。
from sglang.utils import LazyImport
from sglang.version import __version__

Engine = LazyImport("sglang.srt.entrypoints.engine", "Engine")
# 注意：这个 Engine 只是"占位符"，第 02 篇里 launch_server 真正用到它时
# 才会触发 import sglang.srt.entrypoints.engine。

__all__ = [  # 【基础：列表 list】方括号 + 逗号分隔。__all__ 约定了
    # "from sglang import *" 时对外暴露哪些名字，只是约定，不影响运行。
    "Engine",
    "Runtime",
    "ServerArgs",
    "__version__",
    # ...(其余名字省略)...
]


# =============================================================================
# 二、sglang/launch_server.py（完整文件，共 86 行）—— -m 命令真正执行的模块
# =============================================================================
"""Launch the inference server."""  # 模块 docstring

import asyncio  # 异步编程库：async def / await / asyncio.run 都靠它
import os  # 操作系统接口：读环境变量、取进程号等
import sys  # 命令行参数在这里：sys.argv[0] 是脚本名，[1:] 才是用户敲的参数
import warnings  # 警告库：提醒用户"这个用法过时了"但不算报错

# 【Python 基础 3：为什么函数还没定义就能出现在 import 里？】
# from ... import x 执行时，Python 会去那个模块里找名字 x。模块里的 def /
# class 在"模块被加载时"就已经创建好了，所以这里能直接拿到函数对象本身。
from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args  # ← 第 2.5 节讲它
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()  # 又一个模块级调用：关掉一些没用的警告，保持日志干净


# 【Python 基础 4：def 定义函数】
# def 函数名(参数: 类型提示) -> 返回类型:  —— 冒号后缩进的部分是函数体。
# 类型提示（server_args: 后面的东西）只是给人和工具看的，不写也能跑。
def run_server(server_args):
    """Run the server based on the gRPC flags and server_args.encoder_only."""
    # 函数 docstring：help(run_server) 时会显示

    # 【基础：if 多行条件】括号可以把长条件拆行；not in / and / or 是逻辑运算
    if (
        server_args.smg_grpc_mode or server_args.grpc_mode
    ) and server_args.tokenizer_path is None:
        # 【基础：对象.属性】server_args 是个对象，.tokenizer_path 读它的属性；
        # "对象.属性 = 值" 就是给属性赋值。
        server_args.tokenizer_path = server_args.model_path

    # 【基础：调用方法】resolve_once() 是 server_args 对象自带的方法（函数），
    # 作用是"把配置整理定型，之后只读"。self 在类内部才有，这里因为是外部
    # 调用，写成 对象.方法() 的形式。
    server_args.resolve_once()
    cfg = resolving_view(server_args)  # 得到一个只读视图，后面用 cfg.xxx 读配置

    # 【基础：if / elif / else 多分支】从上往下挨个判断，命中一个就进去了
    if cfg.encoder_only:
        # ...(encoder 分离部署分支，与本链无关，省略)...
        pass
    elif cfg.smg_grpc_mode:
        # ...(旧版 gRPC 分支，与本链无关，省略)...
        pass
    elif cfg.use_ray:
        # ...(Ray 后端分支，与本链无关，省略)...
        pass
    else:
        # ★★★ 我们的默认路径：HTTP 模式 ★★★
        # 【基础：函数内部 import】把 import 写在函数里，只有执行到这一行才
        # 导入，可以加快启动、避免循环导入。效果和写在文件顶部一样。
        from sglang.srt.entrypoints.http_server import launch_server

        launch_server(server_args)  # ← 跳到第 02 篇的 http_server.launch_server


# =============================================================================
# 【Python 基础 5：if __name__ == "__main__" —— 本文件最核心的语法】
# 每个 .py 文件被加载时，Python 都会给它一个内置变量 __name__：
#   - 被 import 时：__name__ == "sglang.launch_server"（模块名）
#   - 被 python -m 直接运行时：__name__ == "__main__"
# 所以这个 if 的意思是："只有直接运行我的时候，才执行下面这些代码"。
# 这就是 `python -m sglang.launch_server` 的入口！
# =============================================================================
if __name__ == "__main__":
    # 发一条警告：官方推荐用 `sglang serve`，但旧命令仍然支持
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,  # 警告类别：代表"用户代码层面的提醒"
        stacklevel=1,  # 警告指向调用位置，方便定位
    )

    load_plugins()  # 加载插件（比如 LMCache 的集成就是在插件阶段挂进来的）

    # sys.argv[1:] 切片语法：[起点:终点]，1: 表示"从下标 1 取到最后"。
    # 也就是扔掉下标 0（命令本身），只留用户敲的参数。
    server_args = prepare_server_args(sys.argv[1:])  # ← 下一节详讲

    # 【Python 基础 6：try / finally】
    # try 里的代码不管成功还是抛异常，finally 都一定会执行——适合放"收尾"，
    # 比如这里的 kill_process_tree：服务退出时把所有子进程一起带走，
    # 不留僵尸进程。
    try:
        run_server(server_args)  # ← 正式启动，之后会一直阻塞在这里
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
        # os.getpid()：取当前进程号；include_parent=False 表示不杀自己这个父进程


# =============================================================================
# 三、srt/server_args.py :: prepare_server_args（L668，节选）
#    —— 把命令行字符串变成一个 ServerArgs 配置对象
# =============================================================================
def prepare_server_args(argv: list[str]) -> ServerArgs:
    """
    Prepare the server arguments from the command line arguments.

    Args:
        args: The command line arguments. Typically, it should be `sys.argv[1:]`
    Returns:
        The server arguments.
    """
    # 【Python 基础 7：argparse —— 标准库的命令行解析器】
    # 三步走：建解析器 → 告诉它有哪些参数 → parse_args 把字符串变成对象。
    parser = argparse.ArgumentParser(prog="sglang serve")  # prog：帮助信息里显示的程序名
    ServerArgs.add_cli_args(parser)  # 把 --model-path、--port 等几百个参数注册进去

    # 【基础：in 成员运算】"--config" in argv 判断列表里有没有这个元素
    if "--config" in argv:
        # ...(把 yaml 配置文件里的参数和命令行合并，与本链无关，节略)...
        pass

    # 【基础：any() + 生成器表达式】any(...) 对每个元素判断，有一个 True 就 True。
    # arg.startswith("--radix-eviction-policy") 判断字符串是否以它开头。
    radix_eviction_policy_explicitly_set = any(
        arg == "--radix-eviction-policy" or arg.startswith("--radix-eviction-policy=")
        for arg in argv  # ← 这叫生成器：挨个取出 argv 里的元素，不用写 for 循环
    )

    # parse_args 是关键一步：把 ['--model-path', 'xxx', '--port', '31000']
    # 这样的字符串列表，解析成一个带属性的 Namespace 对象 raw_args。
    raw_args = parser.parse_args(argv)
    raw_args._radix_eviction_policy_explicitly_set = (
        radix_eviction_policy_explicitly_set
    )

    # 【基础：配置日志】level=日志级别，format=每行日志的格式模板，
    # %(asctime)s 会被替换成时间。force=True 表示覆盖已有配置。
    logging.basicConfig(
        level=getattr(logging, raw_args.log_level.upper()),  # getattr：按字符串名字取属性
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    # 把 Namespace 转成 ServerArgs 对象（一个 dataclass，见下面第四节的语法解释）
    server_args = ServerArgs.from_cli_args(raw_args)

    # 记录启动命令（做个脱敏，防止密码之类的敏感参数进日志）
    from sglang.srt.sampling.watermarking.core import redact_watermark_command_line

    server_args._launch_command = redact_watermark_command_line(
        argv, raw_args.watermark_config
    )
    return server_args  # 返回配置对象 → 回到 launch_server.py 的 __main__ 块


# =============================================================================
# 四、srt/server_args.py :: PortArgs 与 init_new（L733 / L765，节选）
#    —— 三个进程之间"写信用的邮箱地址"表
# =============================================================================
# 【Python 基础 8：@dataclasses.dataclass 装饰器】
# 以 @ 开头的这一行叫"装饰器"：作用于下面这个 class，自动帮它生成
# __init__（构造函数）、__repr__（打印格式）等样板代码。不加的话，
# 同样的功能要手写二十多行。
@dataclasses.dataclass
class PortArgs:  # 【基础：class 定义类】类 = 数据 + 操作数据的方法的集合
    # 缩进里的这些是"类属性"，这里充当 dataclass 的字段声明（名字: 类型）
    # ipc:// 开头的是 ZMQ 的"本地进程间通信"地址，可以理解成文件系统里的
    # 一个邮箱文件：往它里面写消息，另一个进程就能收到。
    tokenizer_ipc_name: str  # tokenizer 收 detokenizer 回信的地址
    scheduler_input_ipc_name: str  # scheduler 收 tokenizer 来信的地址
    detokenizer_ipc_name: str  # detokenizer 收 scheduler 来信的地址
    # ...(其余字段与本链无关，省略)...

    @staticmethod  # 【基础：@staticmethod】静态方法：不需要 self 的方法，
    # 就是"寄居在类名空间里的普通函数"，用 PortArgs.init_new(...) 调用。
    def init_new(
        server_args: ServerArgs,
        dp_rank: int | None = None,  # 【基础：类型 int | None】表示可以是 int 或 None
        worker_ports: list[int] | None = None,
    ) -> PortArgs:  # 返回值类型提示
        cfg = resolving_view(server_args)
        if server_args.nccl_port is None:  # is None：判断"是不是空值"
            nccl_port = get_free_port_below_ephemeral()
        else:
            nccl_port = server_args.nccl_port

        instance_id = uuid.uuid4().hex[:12]  # 随机 12 位十六进制串，当本次启动的身份证号

        if not attn_dp_enabled_of(cfg):
            # 正常单机场景：三条 ipc 邮箱地址，用临时文件名保证不冲突
            # 【基础：f-string】f"ipc://{表达式}" 会把大括号里的值填进字符串
            return PortArgs(
                tokenizer_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                scheduler_input_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                detokenizer_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                # ...(其余字段省略)...
            )
        # ...(多机 TCP 分支，与本链无关，省略)...
