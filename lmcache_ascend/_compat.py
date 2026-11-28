# SPDX-License-Identifier: Apache-2.0
"""LMCache-Ascend 插件的跨版本导入兼容层。

LMCache dev 在 0.5.x 之后把 ``lmcache.logging`` 迁到了
``lmcache.v1.common.logging``。本插件在 ``import lmcache`` 中途被首次加载
（``NpuDeviceOps.ensure_native`` -> ``import lmcache_ascend.ops``），那时
``lmcache/__init__.py`` 还没执行完，所以这里的兼容必须在该时点可导入。
"""

# Standard
from typing import Any


def import_init_logger() -> Any:
    """返回当前 LMCache 版本的 ``init_logger``。

    先按 dev 的新路径导入，失败时回退到 v0.5.6 及更早的 ``lmcache.logging``。
    """
    try:
        # Third Party
        from lmcache.v1.common.logging import init_logger
    except ImportError:
        # Third Party
        from lmcache.logging import init_logger

    return init_logger
