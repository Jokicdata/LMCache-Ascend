# SPDX-License-Identifier: Apache-2.0
"""Relay SGLang's unified MP registration into the layout the Ascend
block-transfer kernels accept.

SGLang's ``UnifiedLMCacheMPConnector`` flattens every KV component into a
list and registers the tensors one by one; the server-side
``SGLANG_Detector`` classifies that "one 4-D tensor per layer" structure as
``NL_X_NB_BS_NH_HS`` (``kv_size == 1``). LMCache-Ascend's block-transfer
kernels only accept formats 2 / 13 / 16 / 17 (see
``csrc/kernels/kernels/multi_layer/block_transfer_contract.md``), so every
store / retrieve would be rejected in ``prepare_group``.

Each registered tensor also carries an ``EngineGroupInfo`` in the
registration message: it buckets by (shape, dtype), one info maps exactly
onto one kernel group of the upstream ``KVLayerGroupsManager``, and it
declares the group's ``tokens_per_block`` / ``recurrent_state`` / sliding
window. This module rearranges per kernel group accordingly:

1. **K / V components** (``[NB, BS, NH, HS]``, ``BS`` equal to
   ``tokens_per_block``): the first half of the group is K and the second
   half V; pair them into per-layer ``(K_i, V_i)`` tuples, format
   ``NL_X_TWO_X_NB_BS_NH_HS`` (16).
2. **Everything else** (MLA latent / RoPE planes, the DSA indexer,
   recurrent state, page-resident 2-D buffers): treat as opaque byte
   planes, re-viewed as single-plane tuples ``[NB, T, 1,
   elements_per_block / T]``, format ``NL_X_NP_X_NB_BS_ONE_HS`` (17). ``T``
   is the info-declared ``tokens_per_block``.

Spreading one large page across multiple rows along the in-block token dim
is mandatory: the kernels require one plane row to fit a single UB queue
slot (``AlignUp32(payload_bytes) <= ub_segment``), while a recurrent-state
slot or an MLA latent page easily spans 64KB to 2MB. The transfer logic is
entirely block-granular (whole-block moves, whole-block skips), so slicing
rows changes no block-level semantics.

The relay only rewrites Python nesting and tensor views; no data is
copied. ``EngineGroupInfo.layer_indices`` is rewritten to the new layer
indices in sync: ``KVLayerGroupsManager`` requires each kernel group's
layer indices to match the engine-group declaration exactly.

This module runs inside the ``lmcache server`` process and completes
during NPU cache-context construction. The interception point is
``NpuDeviceSpec.create_cache_context``: the ``cache_context`` module is
lazily imported inside it, and the plugin activates midway through
``import lmcache``, at which point importing it early is not possible.
"""

# Future
from __future__ import annotations

# Standard
from typing import Any, Optional, Sequence
import contextvars

# Third Party
import lmcache.lmcache_native as lmcache_native
import msgspec.structs
import torch
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# What the upstream detector concludes for SGLang's unified path
# ("one 4-D tensor per layer", kv_size == 1).
_FLAT_FORMAT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS
# Per-layer (K, V) tuples.
_KV_TUPLE_FORMAT = lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS
# Per-layer tuples of 1..4 single-head planes of possibly differing widths.
_PLANE_TUPLE_FORMAT = lmcache_native.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS

# Marker attribute set on wrapped functions / classes; keeps installation
# idempotent.
_PATCHED_FLAG = "_lmcache_ascend_sglang_unified_layout_relay"

# Hand-off between the three interception points: registration completes
# synchronously on the server main loop, so a ContextVar isolates concurrent
# registrations from different threads.
_PENDING_INFOS: contextvars.ContextVar = contextvars.ContextVar(
    "lmcache_ascend_pending_engine_group_infos", default=None
)
_RELAYED_INFOS: contextvars.ContextVar = contextvars.ContextVar(
    "lmcache_ascend_relayed_engine_group_infos", default=None
)


def _rows_per_block(elements_per_block: int, tokens_per_block: int) -> int:
    """Return how many rows one page is cut into: the largest divisor of
    ``tokens_per_block`` that also divides the per-block element count.

    The upstream requires ``tokens_per_block`` to be a multiple of
    ``slots_per_block`` (the row count), and the kernels require each row to
    fit a UB queue slot. Search downward from ``tokens_per_block``; 1 always
    satisfies both.
    """
    for rows in range(tokens_per_block, 0, -1):
        if tokens_per_block % rows == 0 and elements_per_block % rows == 0:
            return rows
    return 1


def opaque_plane(tensor: torch.Tensor, tokens_per_block: int) -> torch.Tensor:
    """Re-view a block-resident tensor as a single plane ``[NB, rows, 1,
    elements_per_row]``.

    The input is the wire format the SGLang connector registered (``[NB, 1,
    1, W]`` or ``[NB, bytes]``), dim 0 being blocks. The returned view
    shares the same storage, zero-copy.

    Args:
        tensor: a contiguous registered tensor whose dim 0 is blocks.
        tokens_per_block: tokens per block declared by the info; must be
            positive.

    Returns:
        A view shaped ``[NB, rows, 1, W]`` where ``rows`` is a factor of
        ``tokens_per_block``.
    """
    num_blocks = tensor.shape[0]
    elements_per_block = tensor.numel() // num_blocks
    rows = _rows_per_block(elements_per_block, tokens_per_block)
    return tensor.reshape(num_blocks, rows, 1, -1)


def _is_kv_component(tensors: Sequence[torch.Tensor], tokens_per_block: int) -> bool:
    """Return True if this group of tensors is a K / V component shaped
    ``[NB, BS, NH, HS]``.

    ``BS`` must equal the info-declared ``tokens_per_block``: opaque planes
    always have dim 1 equal to 1 in the wire format, and when
    ``tokens_per_block`` is 1 the two are indistinguishable -- in that case
    do not pair, and treat them as opaque planes instead (byte-level moves
    are still correct).
    """
    if tokens_per_block <= 1 or len(tensors) < 2 or len(tensors) % 2:
        return False
    first = tensors[0]
    if first.dim() != 4 or first.shape[1] != tokens_per_block:
        return False
    return all(
        tensor.shape == first.shape and tensor.dtype == first.dtype
        for tensor in tensors
    )


def relay_sglang_registration(
    discovered: Any,
    formats: Sequence[Any],
    engine_group_infos: Optional[Sequence[Any]],
) -> Optional[tuple[list, list, list]]:
    """Rewrite the flat registered-tensor list into the per-layer structure
    the Ascend kernels accept.

    Args:
        discovered: per-registered-item tensor list returned by the upstream
            detector.
        formats: per-item ``EngineKVFormat`` list, same length as
            ``discovered``.
        engine_group_infos: raw group declarations sent with the registration
            message from the engine side.

    Returns:
        ``(layers, formats, engine_group_infos)``: each entry of ``layers``
        is one layer of one kernel group (K / V components become
        ``(K_i, V_i)`` tuples, the rest single-plane tuples), and the
        ``layer_indices`` of ``engine_group_infos`` are rewritten to the new
        indices. Returns ``None`` -- leaving the upstream result untouched
        -- when the structure is not an SGLang unified-path registration (no
        group declarations, mismatched formats, non-contiguous tensors, or
        declarations that do not partition the items exactly).
    """
    if not isinstance(discovered, list) or not engine_group_infos:
        return None
    num_registered = len(discovered)
    if len(formats) != num_registered:
        return None
    if any(fmt is not _FLAT_FORMAT for fmt in formats):
        return None
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.is_contiguous()
        for tensor in discovered
    ):
        return None
    if any(info.tokens_per_block <= 0 for info in engine_group_infos):
        return None

    # Every registered item must belong to exactly one EngineGroupInfo.
    owner_of: dict[int, int] = {}
    for ordinal, info in enumerate(engine_group_infos):
        for flat_idx in info.layer_indices:
            if not 0 <= flat_idx < num_registered or flat_idx in owner_of:
                return None
            owner_of[flat_idx] = ordinal
    if len(owner_of) != num_registered:
        return None

    layers: list[tuple] = []
    layer_formats: list[Any] = []
    relayed_infos = []
    for info in engine_group_infos:
        indices = list(info.layer_indices)
        tensors = [discovered[flat_idx] for flat_idx in indices]
        first_new_index = len(layers)
        if _is_kv_component(tensors, info.tokens_per_block):
            half = len(indices) // 2
            for key_idx, value_idx in zip(indices[:half], indices[half:], strict=True):
                layers.append((discovered[key_idx], discovered[value_idx]))
            layer_formats.extend([_KV_TUPLE_FORMAT] * half)
            new_indices = list(range(first_new_index, len(layers)))
        else:
            for tensor in tensors:
                layers.append((opaque_plane(tensor, info.tokens_per_block),))
            layer_formats.extend([_PLANE_TUPLE_FORMAT] * len(tensors))
            new_indices = list(range(first_new_index, len(layers)))
        relayed_infos.append(
            msgspec.structs.replace(info, layer_indices=tuple(new_indices))
        )

    num_kv_layers = layer_formats.count(_KV_TUPLE_FORMAT)
    logger.info(
        "LMCache-Ascend relayed SGLang unified registration for the NPU transfer "
        "kernel: %d registered tensors in %d kernel groups -> %d (K, V) layers "
        "(format %s) + %d opaque planes (format %s)",
        num_registered,
        len(engine_group_infos),
        num_kv_layers,
        _KV_TUPLE_FORMAT.name,
        len(layers) - num_kv_layers,
        _PLANE_TUPLE_FORMAT.name,
    )
    for ordinal, info in enumerate(relayed_infos):
        first = layers[info.layer_indices[0]]
        logger.info(
            "    kernel group %d: %d layers, %s, plane shape %s dtype %s, "
            "tokens_per_block=%d recurrent=%s sw=%s",
            ordinal,
            len(info.layer_indices),
            layer_formats[info.layer_indices[0]].name,
            tuple(first[0].shape),
            first[0].dtype,
            info.tokens_per_block,
            info.recurrent_state,
            info.sw_size_tokens,
        )
    return layers, layer_formats, relayed_infos


def _bind_relay_once() -> None:
    """Bind the relay onto the already-imported NPU cache-context module
    (idempotent, never triggers an import).
    """
    # Third Party
    from lmcache.utils import EngineType
    import lmcache.v1.platform.devices.npu.cache_context as npu_cache_context

    bound_detect = npu_cache_context.normalize_and_discover_per_layer_formats
    if getattr(bound_detect, _PATCHED_FLAG, False):
        return
    upstream_detect = bound_detect
    upstream_manager = npu_cache_context.KVLayerGroupsManager

    def detect_with_relay(
        kv_caches: Any,
        layer_index_groups: Any,
        serving_engine: Any,
        layout_hints: Any = None,
    ) -> Any:
        discovered, formats = upstream_detect(
            kv_caches, layer_index_groups, serving_engine, layout_hints
        )
        if serving_engine != EngineType.SGLANG:
            return discovered, formats
        relayed = relay_sglang_registration(discovered, formats, _PENDING_INFOS.get())
        if relayed is None:
            return discovered, formats
        layers, relayed_formats, relayed_infos = relayed
        _RELAYED_INFOS.set(relayed_infos)
        return layers, relayed_formats

    class _RelayAwareKVLayerGroupsManager(upstream_manager):
        """Pass-through subclass: when this registration went through the
        relay, construct with the rewritten group declarations.
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            relayed_infos = _RELAYED_INFOS.get()
            if relayed_infos is not None:
                if len(args) > 2:
                    args = (*args[:2], relayed_infos, *args[3:])
                else:
                    kwargs["engine_group_infos"] = relayed_infos
                _RELAYED_INFOS.set(None)
            super().__init__(*args, **kwargs)

    detect_with_relay.__name__ = "normalize_and_discover_per_layer_formats"
    setattr(detect_with_relay, _PATCHED_FLAG, True)
    setattr(_RelayAwareKVLayerGroupsManager, _PATCHED_FLAG, True)
    npu_cache_context.normalize_and_discover_per_layer_formats = detect_with_relay
    npu_cache_context.KVLayerGroupsManager = _RelayAwareKVLayerGroupsManager
    logger.info(
        "Installed SGLang unified registration relay on the NPU cache context"
    )


def install_unified_layout_relay() -> None:
    """Wrap ``NpuDeviceSpec.create_cache_context`` to defer binding until
    the first construction.

    The ``cache_context`` module is lazily imported inside
    ``create_cache_context``, while the plugin activates midway through
    ``import lmcache``; importing it right away would recurse into
    submodules that have not finished initializing. Wrapping the already
    loaded ``create_cache_context`` defers the binding until the server
    registers its first KV cache.
    """
    # Third Party
    from lmcache.v1.platform.devices.npu import NpuDeviceSpec

    if getattr(NpuDeviceSpec.create_cache_context, _PATCHED_FLAG, False):
        return
    upstream_create = NpuDeviceSpec.create_cache_context

    def create_cache_context_with_relay(self: Any, *args: Any, **kwargs: Any) -> Any:
        # engine_group_infos is the 4th positional argument; it may also be
        # passed by keyword.
        infos = kwargs.get("engine_group_infos")
        if infos is None and len(args) > 3:
            infos = args[3]
        pending_token = _PENDING_INFOS.set(infos)
        relayed_token = _RELAYED_INFOS.set(None)
        try:
            _bind_relay_once()
            return upstream_create(self, *args, **kwargs)
        finally:
            _RELAYED_INFOS.reset(relayed_token)
            _PENDING_INFOS.reset(pending_token)

    create_cache_context_with_relay.__name__ = "create_cache_context"
    setattr(create_cache_context_with_relay, _PATCHED_FLAG, True)
    NpuDeviceSpec.create_cache_context = create_cache_context_with_relay
    logger.info(
        "SGLang unified registration relay armed for the NPU transfer kernel "
        "(binds on first cache-context construction)"
    )
