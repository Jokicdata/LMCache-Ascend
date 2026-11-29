# SPDX-License-Identifier: Apache-2.0

# The version.py should be independent library, and we always import the
# version library first.  Such assumption is critical for some customization.
from ._version import __version__ as __version__  # noqa: F401  # isort:skip
from ._version import __version_tuple__ as __version_tuple__  # noqa: F401  # isort:skip

# Standard
from typing import Any
import sys

# First Party
from lmcache_ascend._compat import import_init_logger

# ``lmcache.logging`` moved to ``lmcache.v1.common.logging`` on LMCache dev;
# 本文件在 ``import lmcache`` 中途首次执行，导入位置必须对两个版本都成立。
init_logger = import_init_logger()

# NOTE: Must be manually edited per each version and
# is also used by the test infrastructure.
LMCACHE_UPSTREAM_TAG = "v0.5.6"
LMCACHE_ASCEND_PATCHED = False


def _is_vllm_runtime():
    return "vllm" in sys.modules or any("vllm" in arg for arg in sys.argv)


def _is_sglang_runtime():
    """判断当前进程是否处于 SGLang 运行时。

    由本文件底部的插件激活逻辑调用；已加载 ``sglang`` 模块，或命令行参数包含
    ``sglang`` 时返回 ``True``，据此决定是否安装需要导入 SGLang 自身模块的
    引擎侧补丁。SGLang 的 scheduler 进程在首次 ``import lmcache`` 之前就已完整
    加载 ``sglang``。
    """
    return "sglang" in sys.modules or any("sglang" in arg for arg in sys.argv)


def _seed_partial_lmcache_device_ops() -> None:
    """Bridge ``lmcache.device_ops`` while ``import lmcache`` is still running.

    On the serving path the plugin is first pulled in by lmcache's own
    platform init (``NpuDeviceOps.ensure_native`` -> ``import
    lmcache_ascend.c_ops``), i.e. in the middle of ``import lmcache`` --
    before ``lmcache/__init__.py`` binds its ``device_ops`` singleton (which
    lives after the platform import that invoked us). Core modules imported
    during the patch activation (``lmcache.v1.kv_layer_groups``, ...) do
    ``from lmcache import device_ops`` at module level and would raise
    ``ImportError`` on the half-initialized package, aborting the whole
    activation -- lmcache then soft-fails to "plugin not found" and every MP
    transfer stays on the torch baseline (~8x slower).

    Seed a lazy proxy for exactly that window: ``lmcache/__init__.py``
    overwrites the attribute with the real singleton right after platform
    init returns, and any proxy holder bound during the window transparently
    delegates to it on every access. No-op whenever ``device_ops`` already
    exists (plugin imported after lmcache finished, or plugin-first).
    """
    # Third Party
    import lmcache

    if hasattr(lmcache, "device_ops"):
        return

    class _LazyDeviceOpsProxy:
        """Resolve the real ``lmcache.device_ops`` singleton per access.

        Accesses before lmcache binds its singleton (module-level grabs such
        as ``system_detection``'s ``get_gpu_pci_bus_id = device_ops.
        get_gpu_pci_bus_id``) are served from the ascend extension directly
        -- the same function objects ``bind_native`` later puts on the real
        instance -- and anything the extension does not export falls back to
        the torch-baseline method, so no caller degrades to a broken binding.
        """

        def __getattr__(self, name: str) -> Any:
            # Standard
            import sys

            real = getattr(sys.modules.get("lmcache"), "device_ops", None)
            if real is not None and not isinstance(real, _LazyDeviceOpsProxy):
                return getattr(real, name)
            # First Party
            import lmcache_ascend.c_ops as ascend_c_ops

            sym = getattr(ascend_c_ops, name, None)
            if sym is not None:
                return sym
            # Third Party
            from lmcache.v1.platform.base.device_ops import DeviceOps

            return getattr(DeviceOps(), name)

    # Overwritten with the real singleton by lmcache's own __init__ as soon
    # as the platform import currently in progress returns.
    lmcache.device_ops = _LazyDeviceOpsProxy()  # type: ignore[assignment]

    # Third Party
    from lmcache.v1.common.logging import init_logger

    init_logger(__name__).debug("Seeded lazy lmcache.device_ops proxy (partial import)")


def _patch_logical_block_size():
    """Wrap LMCache ``get_tokens_per_block`` when Ascend ``block_size`` is physical.

    Pre-#13242 pool math still uses ``block_size * compress_ratio``; the wrap
    reports that span for Ascend leaves. Post-#13242 ``block_size`` is already
    logical, so LMCache core is left unpatched. Never mutate ``spec.block_size``.
    """
    # First Party
    from lmcache_ascend.integration.vllm.logical_block_size import install_overrides

    install_overrides()


def _patch_shape_desc_factory():
    """Point upstream's descriptor factory at the plugin's PageBufferShapeDesc.

    昇腾 ``c_ops`` 的 ``PageBufferShapeDesc`` 比上游同名的 ``lmcache_native``
    结构多一个昇腾专有字段。LMCache dev 的工厂改为构造上游静态类后，内核按值
    拷贝会越过上游结构体末尾读到未初始化内存，传输随即被
    ``engine base offset is only valid for format 2`` 拒绝。该修复与推理引擎
    无关，所以无条件安装。

    本函数由模块导入激活逻辑调用，并委托
    ``shape_desc_factory.install_plugin_shape_desc_factory`` 把工厂所在模块的
    ``PageBufferShapeDesc`` 重新绑定到插件类。
    """
    # First Party
    from lmcache_ascend.integration.shape_desc_factory import (
        install_plugin_shape_desc_factory,
    )

    install_plugin_shape_desc_factory()


def _patch_sglang_unified_layout_relay():
    """Arm the server-side relay of SGLang's unified KV registration.

    上游 SGLang 探测器把 ``UnifiedLMCacheMPConnector`` 注册的扁平张量列表
    （每层一个 4 维张量）一律判成 ``NL_X_NB_BS_NH_HS``，昇腾块传输内核不支持
    该格式。桥接在 ``lmcache server`` 进程内按 ``EngineGroupInfo`` 逐内核组
    重排：K / V 分量配成逐层 ``(K, V)`` 元组，其余（MLA 平面、DSA 索引器、
    循环状态）重看成不透明的单平面元组。它不依赖当前进程加载了哪个推理引擎，
    无条件武装。

    本函数由模块导入激活逻辑调用，并委托
    ``unified_layout_relay.install_unified_layout_relay`` 包装
    ``NpuDeviceSpec.create_cache_context``，把真正的绑定推迟到第一次构造
    缓存上下文时。
    """
    # First Party
    from lmcache_ascend.integration.sglang.unified_layout_relay import (
        install_unified_layout_relay,
    )

    install_unified_layout_relay()


def _patch_sglang_npu_pool_views():
    """Teach LMCache's unified KV adapter about SGLang's stacked NPU KV pool.

    SGLang 的 ``NPUMHATokenToKVPool`` 把所有层的 K / V 各放进一张堆叠张量，
    上游 ``SGLangUnifiedKVAdapter._resolve_pool_tensors`` 只认识逐层列表，
    构造连接器时会对张量求布尔值而报错。该补丁需要导入 SGLang 自己的模块，
    所以只在 SGLang 引擎进程（scheduler）里安装。

    本函数由模块导入激活逻辑在检测到 SGLang 运行时调用，并委托
    ``npu_pool_views.install_npu_pool_views`` 包装该方法，按层切出零拷贝的
    槽原生视图。
    """
    # First Party
    from lmcache_ascend.integration.sglang.npu_pool_views import (
        install_dsv4_full_page_fold,
        install_dsv4_skip_request_scoped,
        install_dsv4_validate_flatten,
        install_npu_pool_views,
    )

    install_npu_pool_views()
    install_dsv4_full_page_fold()
    install_dsv4_skip_request_scoped()
    install_dsv4_validate_flatten()


# Check if we've already patched to avoid redundant work
if not LMCACHE_ASCEND_PATCHED:
    # Must run before any patch: the activation imports core modules that
    # bind ``lmcache.device_ops`` at module level, which only exists once
    # ``import lmcache`` finished -- and we are typically invoked from inside
    # it (see the docstring).
    _seed_partial_lmcache_device_ops()

    if _is_vllm_runtime():
        _patch_logical_block_size()

    # Descriptors reach the Ascend kernels in every MP process, so this is
    # armed unconditionally. 单独守卫：失败时内核仍会以原来的描述符错误暴露。
    try:
        _patch_shape_desc_factory()
    except Exception as exc:  # noqa: BLE001
        init_logger(__name__).warning(
            "%s not installed: %s", "_patch_shape_desc_factory", exc
        )

    # Engine-side patches need SGLang's own modules, which are only importable
    # in the serving process. 单独守卫：失败时连接器会以原来的构造错误暴露。
    if _is_sglang_runtime():
        try:
            _patch_sglang_npu_pool_views()
        except Exception as exc:  # noqa: BLE001
            init_logger(__name__).warning(
                "%s not installed: %s", "_patch_sglang_npu_pool_views", exc
            )

    # The relay acts in the ``lmcache server`` process, where no engine module
    # is importable, so it is armed unconditionally. 单独守卫：这里失败不能
    # 中断整个激活流程，否则 ``device_ops`` 单例不会绑定原生算子；布局不匹配
    # 只会在第一次传输时以原来的"不支持的格式"报错重新暴露。
    try:
        _patch_sglang_unified_layout_relay()
    except Exception as exc:  # noqa: BLE001
        init_logger(__name__).warning(
            "%s not installed: %s", "_patch_sglang_unified_layout_relay", exc
        )

    LMCACHE_ASCEND_PATCHED = True
