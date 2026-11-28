# SPDX-License-Identifier: Apache-2.0
"""让上游的描述符工厂产出插件自己的 ``PageBufferShapeDesc``。

LMCache-Ascend 的 ``c_ops`` 在 ``csrc/mp_mem_kernels.h`` 里定义了自己的
``PageBufferShapeDesc``：与上游同名字段逐一对应，但多出一个昇腾专有的
``plane_engine_base_offset_bytes[4]``（仅格式 2 使用）。两个 pybind 类各自用
``py::module_local()`` / 独立模块注册，C++ 类型名相同，所以 pybind 会把上游
``lmcache_native.PageBufferShapeDesc`` 的实例按值"兼容"地传给昇腾内核——拷贝
的是插件结构体的大小，超出上游结构体的 32 字节是未初始化内存，内核随即以
``plane N engine base offset is only valid for format 2, got <随机值>`` 拒绝。

LMCache v0.5.6 的 ``make_page_buffer_shape_desc`` 通过
``device_ops.PageBufferShapeDesc()`` 构造描述符，``NpuDeviceOps.bind_native``
之后拿到的就是插件类。LMCache dev 改成了模块级的静态类
（``lmcache.v1.common.ops_types.PageBufferShapeDesc``），本模块把工厂所在模块
的这个名字重新绑定到插件类，恢复"内核收到插件结构体"这一约定。对 v0.5.6
无副作用（它的工厂不读这个模块级名字）。
"""

# Standard
import importlib

# First Party
from lmcache_ascend._compat import import_init_logger

logger = import_init_logger()(__name__)

# 工厂所在模块：dev 在 common.utils，v0.5.x 早期在 gpu_connector.utils。
_FACTORY_MODULES = (
    "lmcache.v1.common.utils",
    "lmcache.v1.gpu_connector.utils",
)

# 打在模块上的标记，避免重复安装。
_PATCHED_FLAG = "_lmcache_ascend_plugin_shape_desc"


def install_plugin_shape_desc_factory() -> None:
    """把描述符工厂所在模块的 ``PageBufferShapeDesc`` 指向插件类（幂等）。

    ``make_page_buffer_shape_desc`` 在调用时才解析模块级的
    ``PageBufferShapeDesc``，所以重新绑定模块属性即可生效，与导入顺序无关。
    """
    # First Party
    import lmcache_ascend.c_ops as c_ops

    plugin_cls = c_ops.PageBufferShapeDesc
    for module_name in _FACTORY_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if not hasattr(module, "make_page_buffer_shape_desc"):
            continue
        if getattr(module, _PATCHED_FLAG, False):
            continue
        module.PageBufferShapeDesc = plugin_cls  # type: ignore[attr-defined]
        setattr(module, _PATCHED_FLAG, True)
        logger.info(
            "LMCache-Ascend bound %s.PageBufferShapeDesc to the plugin class "
            "so Ascend kernels receive the full descriptor",
            module_name,
        )
