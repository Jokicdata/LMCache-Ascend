# SPDX-License-Identifier: Apache-2.0

# The version.py should be independent library, and we always import the
# version library first.  Such assumption is critical for some customization.
from ._version import __version__ as __version__  # noqa: F401  # isort:skip
from ._version import __version_tuple__ as __version_tuple__  # noqa: F401  # isort:skip

# Standard
from typing import Any
import sys

# Third Party
from lmcache.v1.common.logging import init_logger

# NOTE: Must be manually edited per each version and
# is also used by the test infrastructure.
LMCACHE_UPSTREAM_TAG = "v0.5.6"
LMCACHE_ASCEND_PATCHED = False


def _is_vllm_runtime():
    return "vllm" in sys.modules or any("vllm" in arg for arg in sys.argv)


def _is_sglang_runtime():
    """Return True if the current process runs inside the SGLang runtime.

    Called by the plugin activation logic at the bottom of this file. Returns
    True when ``sglang`` is already loaded (``sys.modules``) or appears in the
    command line arguments, which decides whether engine-side patches that
    import SGLang's own modules may be installed. The SGLang scheduler
    process fully loads ``sglang`` before the first ``import lmcache``.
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


def _patch_sglang_unified_layout_relay():
    """Arm the server-side relay of SGLang's unified KV registration.

    The upstream SGLang detector classifies every flat tensor registered by
    ``UnifiedLMCacheMPConnector`` (one 4-D tensor per layer) as
    ``NL_X_NB_BS_NH_HS``, a layout the Ascend block-transfer kernels do not
    support. The relay rearranges the registration inside the ``lmcache
    server`` process, per kernel group as reported by ``EngineGroupInfo``:
    K / V components are paired into per-layer ``(K, V)`` tuples, while
    everything else (MLA planes, DSA indexer, recurrent state) is
    re-registered as an opaque single-plane tuple. It does not depend on
    which inference engine the current process loaded, and is armed
    unconditionally.

    Called by the module-import activation logic; delegates to
    ``unified_layout_relay.install_unified_layout_relay``, which wraps
    ``NpuDeviceSpec.create_cache_context`` so the actual binding is deferred
    until the first cache-context construction.
    """
    # First Party
    from lmcache_ascend.integration.sglang.unified_layout_relay import (
        install_unified_layout_relay,
    )

    install_unified_layout_relay()


def _patch_sglang_npu_pool_views():
    """Teach LMCache's unified KV adapter about SGLang's stacked NPU KV pool.

    SGLang's ``NPUMHATokenToKVPool`` stores the K / V of all layers in one
    stacked tensor each, while the upstream
    ``SGLangUnifiedKVAdapter._resolve_pool_tensors`` only understands a
    per-layer list and raises a truth-value error on the tensor when the
    connector is constructed. The patch imports SGLang's own modules, so it
    is installed only inside the SGLang engine (scheduler) process.

    Called by the module-import activation logic when an SGLang runtime is
    detected; delegates to ``npu_pool_views.install_npu_pool_views``, which
    wraps that method and cuts zero-copy slot-native views per layer.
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

    # Engine-side patches need SGLang's own modules, which are only importable
    # in the serving process. Guarded individually: on failure the connector
    # surfaces the original construction error.
    if _is_sglang_runtime():
        try:
            _patch_sglang_npu_pool_views()
        except Exception as exc:  # noqa: BLE001
            init_logger(__name__).warning(
                "%s not installed: %s", "_patch_sglang_npu_pool_views", exc
            )

    # The relay acts in the ``lmcache server`` process, where no engine module
    # is importable, so it is armed unconditionally. Guarded individually:
    # a failure here must not abort the activation, otherwise the
    # ``device_ops`` singleton never binds the native ops and a layout
    # mismatch only resurfaces at the first transfer as the original
    # "unsupported format" error.
    try:
        _patch_sglang_unified_layout_relay()
    except Exception as exc:  # noqa: BLE001
        init_logger(__name__).warning(
            "%s not installed: %s", "_patch_sglang_unified_layout_relay", exc
        )

    LMCACHE_ASCEND_PATCHED = True
