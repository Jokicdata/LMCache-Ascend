# SPDX-License-Identifier: Apache-2.0
"""Teach LMCache's unified KV adapter about SGLang's stacked NPU KV pool.

SGLang's ``NPUMHATokenToKVPool`` stores the K (and V) of all layers in one
contiguous tensor each, ``[num_layers, num_pages, page_size, num_heads,
head_dim]`` (``_hicache_k_buffer``), and points ``pool.k_buffer`` /
``pool.v_buffer`` straight at it. The upstream
``SGLangUnifiedKVAdapter._resolve_pool_tensors`` assumes those two
attributes are per-layer ``list[Tensor]``; its ``if not k_buffer`` raises
on a multi-dimensional tensor::

    RuntimeError: Boolean value of Tensor with more than one value is ambiguous

This module wraps that method: on stacked tensors it cuts zero-copy views
per layer and folds the page-native
``[num_pages, page_size, num_heads, head_dim]`` into the slot-native
``[num_pages * page_size, num_heads, head_dim]``. The connector requires
dim 0 of a registered tensor to be token slots divisible by ``page_size``;
it later re-folds them with ``view(num_blocks, page_size, num_heads,
head_dim)``, so the byte layout matches the engine-native view exactly.
The engine's own attention kernels keep reading ``pool.k_buffer``; this
module rewrites no attribute on the pool object.

NPU pools of the MLA family are stacked tensors too, but the Ascend
kernels do not support the MLA layout SGLang's unified path derives
(``NL_X_NB_BS_HS``). This module leaves those pools alone so the upstream
keeps its original error at connector construction, instead of degrading
into "boots fine but every transfer fails".

The patch is effective inside the SGLang engine (scheduler) process and is
installed by the plugin activation logic once an SGLang runtime is
detected. It imports no SGLang module: the pool is recognized purely by
attribute probing (duck typing), with zero dependency on and zero
modification to the ``sglang`` namespace.
"""

# Standard
from typing import Any, Optional

# Third Party
import torch

# Third Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# Marker set on the wrapped method; keeps installation idempotent.
_PATCHED_FLAG = "_lmcache_ascend_npu_pool_views"


def _per_layer_slot_native(
    stacked: torch.Tensor, page_size: int
) -> Optional[list[torch.Tensor]]:
    """Cut per-layer zero-copy views and fold page-native 4-D into slot-native 3-D.

    Returns ``None`` when the shape is unrecognized (neither slot-native 3-D
    nor page-native 4-D whose dim 1 equals ``page_size``).
    """
    layers: list[torch.Tensor] = []
    for layer in range(stacked.shape[0]):
        view = stacked[layer]
        if view.dim() == 4 and page_size > 0 and view.shape[1] == page_size:
            view = view.reshape(-1, *view.shape[2:])
        elif view.dim() != 3:
            return None
        layers.append(view)
    return layers


def _looks_like_mla_family(kv_pool: Any) -> bool:
    """Return True if the pool belongs to the MLA family (latent or sidecar,
    without independent K / V buffers).

    Pure attribute probing, no SGLang import: an MLA-family pool has either
    the latent ``kv_buffer`` or the compressed-sidecar dict ``kv_pools``,
    while an MHA-family pool has independent ``k_buffer`` / ``v_buffer``.
    Odd pools with none of the three are also treated as "unrecognized"
    (return True and stay out of the way; the upstream surfaces its own
    error).
    """
    if getattr(kv_pool, "kv_buffer", None) is not None:
        return True
    if getattr(kv_pool, "kv_pools", None) is not None:
        return True
    return getattr(kv_pool, "k_buffer", None) is None


def stacked_pool_views(kv_pool: Any, page_size: int) -> Optional[tuple]:
    """Return per-layer slot-native views ``(K_0..K_n, V_0..V_n)`` of a stacked
    NPU pool.

    Returns ``None`` when the pool is not in stacked-tensor form (per-layer
    lists, the MLA ``kv_buffer``, or an unrecognized shape), handing control
    back to the upstream logic.

    Args:
        kv_pool: the SGLang KV pool object
            (``token_to_kv_pool_allocator.get_kvcache()``).
        page_size: the engine page size, in tokens.
    """
    # MLA pools are recognized by the latent buffer or the sidecar dict; stay
    # out of the way here (duck typing, no sglang import).
    if _looks_like_mla_family(kv_pool):
        return None
    # MLA-family NPU pools are stacked tensors too, but the Ascend kernels do
    # not support the MLA layout of SGLang's unified path (NL_X_NB_BS_HS).
    # Stay out of the way and keep the upstream connector-construction error.
    k_buffer = getattr(kv_pool, "k_buffer", None)
    v_buffer = getattr(kv_pool, "v_buffer", None)
    if not (isinstance(k_buffer, torch.Tensor) and isinstance(v_buffer, torch.Tensor)):
        return None
    if k_buffer.dim() < 3 or v_buffer.dim() != k_buffer.dim():
        return None
    num_layers = k_buffer.shape[0]
    if v_buffer.shape[0] != num_layers:
        return None
    k_layers = _per_layer_slot_native(k_buffer, page_size)
    v_layers = _per_layer_slot_native(v_buffer, page_size)
    if k_layers is None or v_layers is None:
        return None
    return (*k_layers, *v_layers)


def install_npu_pool_views() -> None:
    """Wrap ``SGLangUnifiedKVAdapter._resolve_pool_tensors`` (idempotent)."""
    # Third Party
    import lmcache.integration.sglang.unified_kv_adapter as unified_kv_adapter

    adapter_cls = unified_kv_adapter.SGLangUnifiedKVAdapter
    if getattr(adapter_cls._resolve_pool_tensors, _PATCHED_FLAG, False):
        return
    upstream_resolve = adapter_cls._resolve_pool_tensors

    def _resolve_pool_tensors(self: Any, kv_pool: Any) -> tuple:
        views = stacked_pool_views(kv_pool, self.page_size)
        if views is None:
            return upstream_resolve(self, kv_pool)
        logger.info(
            "LMCache-Ascend split the SGLang stacked NPU KV pool into per-layer "
            "slot-native views: %s k%s v%s -> %d layers, page_size=%d",
            type(kv_pool).__name__,
            tuple(kv_pool.k_buffer.shape),
            tuple(kv_pool.v_buffer.shape),
            len(views) // 2,
            self.page_size,
        )
        return views

    _resolve_pool_tensors.__name__ = "_resolve_pool_tensors"
    setattr(_resolve_pool_tensors, _PATCHED_FLAG, True)
    adapter_cls._resolve_pool_tensors = _resolve_pool_tensors
    logger.info("Installed SGLang stacked NPU KV pool views on SGLangUnifiedKVAdapter")


# Marker set on the DSV4 fold wrapper; keeps installation idempotent.
_FOLD_PATCHED_FLAG = "_lmcache_ascend_dsv4_full_page_fold"


def install_dsv4_full_page_fold() -> None:
    """Let DSV4's FULL-page fold accept NPU multi-D contiguous buffers
    (idempotent).

    The upstream ``_resolve_dsv4_full_page_rows`` (DeepSeek-V4 FULL sidecar
    pools, e.g. the C4 compression pool and the DSA indexer) requires a 2-D
    contiguous tensor and uses ``tensor[:rows].view(uint8)`` to expand it
    "per page" into ``[full_block_count, bytes_per_page]``. On NPU, SGLang
    registers those pools with a multi-dimensional layout (e.g. the C4
    compression pool as ``[full_block_count, 32, 1, 512]``): dim 0 is still
    the page and every page stays contiguous in memory, only the in-page
    layout is split into extra dims, so the ``dim != 2`` check rejects them.

    The patch flattens the in-page dims before the fold:
    ``tensor.reshape(tensor.shape[0], -1)``. Because dim 0 is the outermost
    and the tensor is contiguous, this is a zero-copy view whose per-page
    byte layout is identical to the upstream 2-D case;
    ``_validate_page_native_tensors`` downstream then sees the same 2-D
    page-native tensors as before.
    """
    # Third Party
    import lmcache.integration.sglang.unified_kv_adapter as unified_kv_adapter

    adapter_cls = unified_kv_adapter.SGLangUnifiedKVAdapter
    if getattr(adapter_cls._fold_dsv4_full_page_rows, _FOLD_PATCHED_FLAG, False):
        return
    upstream_fold = adapter_cls._fold_dsv4_full_page_rows

    def _fold_dsv4_full_page_rows(
        self: Any,
        pool_name: str,
        tensor: torch.Tensor,
        *,
        rows_per_full_block: int,
        full_block_count: int,
    ) -> torch.Tensor:
        if tensor.dim() > 2 and tensor.is_contiguous():
            flattened = tensor.reshape(tensor.shape[0], -1)
            logger.info(
                "LMCache-Ascend folded multi-D DeepSeek-V4 %s buffer %s -> "
                "2-D page-native %s for the MP transfer kernel",
                pool_name,
                tuple(tensor.shape),
                tuple(flattened.shape),
            )
            tensor = flattened
        return upstream_fold(
            self,
            pool_name,
            tensor,
            rows_per_full_block=rows_per_full_block,
            full_block_count=full_block_count,
        )

    _fold_dsv4_full_page_rows.__name__ = "_fold_dsv4_full_page_rows"
    setattr(_fold_dsv4_full_page_rows, _FOLD_PATCHED_FLAG, True)
    adapter_cls._fold_dsv4_full_page_rows = _fold_dsv4_full_page_rows
    logger.info("Installed DeepSeek-V4 FULL page fold for multi-D NPU buffers")


# Marker set on the "skip request-scoped pools" wrapper; keeps installation
# idempotent.
_REQ_SCOPED_FLAG = "_lmcache_ascend_dsv4_skip_request_scoped"


def install_dsv4_skip_request_scoped() -> None:
    """Keep only FULL-page-aligned sidecar pools in DSV4's content-addressed
    registration (idempotent).

    The upstream ``_resolve_dsv4_full_page_tensors`` assumes every
    compression / indexer sidecar's ``kv_buffer`` is **addressed by the FULL
    block-id space** (rows == ``full_block_count``). That holds under the
    CUDA layout but not on Ascend NPU: the C128 compression pool is its own
    small address space (``c128_size=256`` for this model, per-layer buffers
    shaped ``(17, 16, 1, 512)`` -- 16 logical pages + 1, i.e. 17 rows),
    totally misaligned with FULL's ``full_block_count=257``. Folding it as
    257 rows trips ``rows=17 < required=257``.

    Before calling upstream, this patch keeps only pools whose
    ``kv_buffer[0].shape[0] == full_block_count`` (C4 KV / C4 indexer / the
    1:2 ratio KV aligned with FULL), drops geometrically misaligned pools
    such as C128, and restores the dict after registration. Dropped
    compression pools are rebuilt by the engine per request within their own
    address space (same semantics as plain SGLang); they simply do not enter
    the cross-request content-addressed KV cache.
    """
    # Third Party
    import lmcache.integration.sglang.unified_kv_adapter as unified_kv_adapter

    adapter_cls = unified_kv_adapter.SGLangUnifiedKVAdapter
    upstream_resolve = getattr(
        adapter_cls, "_resolve_dsv4_full_page_tensors", None
    )
    if upstream_resolve is None or getattr(upstream_resolve, _REQ_SCOPED_FLAG, False):
        return

    def _resolve_dsv4_full_page_tensors(self: Any, kv_pool: Any) -> tuple:
        pools = getattr(kv_pool, "kv_pools", None)
        full_size = getattr(kv_pool, "full_size", None)
        page_size = getattr(self, "page_size", 0)
        if not isinstance(pools, dict) or not full_size or not page_size:
            return upstream_resolve(self, kv_pool)
        if full_size % page_size != 0:
            return upstream_resolve(self, kv_pool)
        full_block_count = full_size // page_size + 1

        kept: dict = {}
        dropped: list = []
        for ratio, pool in pools.items():
            if pool is None:
                kept[ratio] = pool
                continue
            try:
                rows = pool.kv_buffer[0].shape[0]
            except Exception:  # noqa: BLE001 - shape probe only
                kept[ratio] = pool
                continue
            if rows == full_block_count:
                kept[ratio] = pool
            else:
                dropped.append((ratio, rows))
        if not dropped:
            return upstream_resolve(self, kv_pool)
        kv_pool.kv_pools = kept
        try:
            logger.info(
                "LMCache-Ascend DSV4: register only FULL-page-aligned sidecars "
                "(full_block_count=%d); kept ratios=%s, dropped (own address space)=%s",
                full_block_count,
                sorted(kept),
                dropped,
            )
            return upstream_resolve(self, kv_pool)
        finally:
            kv_pool.kv_pools = pools

    _resolve_dsv4_full_page_tensors.__name__ = "_resolve_dsv4_full_page_tensors"
    setattr(_resolve_dsv4_full_page_tensors, _REQ_SCOPED_FLAG, True)
    adapter_cls._resolve_dsv4_full_page_tensors = _resolve_dsv4_full_page_tensors
    logger.info(
        "Installed DeepSeek-V4 FULL-page-aligned sidecar filter for content-addressed "
        "MP registration"
    )


# Marker set on the "page-native validation flatten" wrapper; keeps
# installation idempotent.
_VALIDATE_FLAT_FLAG = "_lmcache_ascend_dsv4_validate_flatten"


def install_dsv4_validate_flatten() -> None:
    """Let DSV4's page-native validation accept NPU multi-D contiguous
    buffers (idempotent).

    The upstream ``_validate_page_native_tensors`` requires SWA / state /
    FULL sidecar tensors to be **2-D page-native**. On NPU, SGLang registers
    those pools with multi-dimensional page layouts (e.g. SWA per layer as
    ``(26, 128, 1, 512)`` -- ``26`` pages, the rest is the in-page layout,
    contiguous in memory), so the ``dim != 2`` check rejects them.

    Before calling upstream validation, the patch flattens any contiguous
    ``dim > 2`` tensor into a 2-D page-native view with
    ``reshape(shape[0], -1)`` (zero-copy: dim 0 is outermost and the tensor
    is contiguous, so the per-page byte layout is unchanged), then hands it
    to the upstream shape / contiguity / page-count checks. FULL sidecars
    were already flattened by the fold patch, so this is a no-op for them.
    """
    # Third Party
    import lmcache.integration.sglang.unified_kv_adapter as unified_kv_adapter

    adapter_cls = unified_kv_adapter.SGLangUnifiedKVAdapter
    upstream_validate = getattr(
        adapter_cls, "_validate_page_native_tensors", None
    )
    if upstream_validate is None or getattr(
        upstream_validate, _VALIDATE_FLAT_FLAG, False
    ):
        return

    def _validate_page_native_tensors(
        self: Any, pool_name: str, tensors: tuple
    ) -> tuple:
        if tensors:
            flattened = []
            for tensor in tensors:
                if tensor.dim() > 2 and tensor.is_contiguous():
                    tensor = tensor.reshape(tensor.shape[0], -1)
                flattened.append(tensor)
            tensors = tuple(flattened)
        return upstream_validate(self, pool_name, tensors)

    _validate_page_native_tensors.__name__ = "_validate_page_native_tensors"
    setattr(_validate_page_native_tensors, _VALIDATE_FLAT_FLAG, True)
    adapter_cls._validate_page_native_tensors = _validate_page_native_tensors
    logger.info(
        "Installed DeepSeek-V4 multi-D page-native validation flatten"
    )
