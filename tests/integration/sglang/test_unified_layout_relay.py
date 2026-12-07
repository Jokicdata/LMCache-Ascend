# SPDX-License-Identifier: Apache-2.0
"""Pure-logic unit tests for ``unified_layout_relay`` (no NPU required)."""

# Third Party
import pytest
import torch

# First Party
from lmcache_ascend.integration.sglang.unified_layout_relay import (
    _FLAT_FORMAT,
    _KV_TUPLE_FORMAT,
    _PLANE_TUPLE_FORMAT,
    _rows_per_block,
    opaque_plane,
    relay_sglang_registration,
)

NUM_BLOCKS = 16
BLOCK_SIZE = 64
HEADS = 4
HEAD_DIM = 128


def _engine_group_info(**kwargs):
    """Import ``EngineGroupInfo`` from the path matching the installed LMCache version."""
    # Third Party
    try:
        from lmcache.v1.common.group_view import EngineGroupInfo
    except ImportError:
        from lmcache.v1.multiprocess.group_view import EngineGroupInfo

    return EngineGroupInfo(**kwargs)


def _wire_mha(num_layers, heads=HEADS, block_size=BLOCK_SIZE):
    """``[NB, BS, NH, HS]``: K first, V after — the wire format SGLang registers K / V components in."""
    shape = (NUM_BLOCKS, block_size, heads, HEAD_DIM)
    keys = [torch.zeros(shape) for _ in range(num_layers)]
    values = [torch.zeros(shape) for _ in range(num_layers)]
    return [*keys, *values], keys, values


def _relay(flat, infos):
    return relay_sglang_registration(flat, [_FLAT_FORMAT] * len(flat), infos)


def test_kv_component_is_paired_per_layer():
    flat, keys, values = _wire_mha(num_layers=3)
    info = _engine_group_info(
        engine_group_id=0, layer_indices=(0, 1, 2, 3, 4, 5), tokens_per_block=BLOCK_SIZE
    )

    result = _relay(flat, [info])

    assert result is not None
    layers, formats, infos = result
    assert [(t[0] is k, t[1] is v) for t, k, v in zip(layers, keys, values)] == [
        (True, True)
    ] * 3
    assert formats == [_KV_TUPLE_FORMAT] * 3
    assert len(infos) == 1
    assert infos[0].layer_indices == (0, 1, 2)
    # The declared objects passed in are never rewritten (EngineGroupInfo is a
    # frozen msgspec.Struct).
    assert info.layer_indices == (0, 1, 2, 3, 4, 5)


def test_hybrid_registration_pairs_attention_and_splits_state_planes():
    """Qwen3.5-style registration: full-attention K / V plus conv / SSM tensors of the recurrent state."""
    flat, keys, values = _wire_mha(num_layers=8, block_size=128)
    conv = [torch.zeros(332, 1, 1, 24576, dtype=torch.bfloat16) for _ in range(24)]
    ssm = [torch.zeros(332, 1, 1, 262144, dtype=torch.bfloat16) for _ in range(24)]
    flat += [*conv, *ssm]
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=tuple(range(16)), tokens_per_block=128
        ),
        _engine_group_info(
            engine_group_id=1,
            layer_indices=tuple(range(16, 40)),
            tokens_per_block=128,
            sw_size_tokens=128,
            recurrent_state=True,
        ),
        _engine_group_info(
            engine_group_id=1,
            layer_indices=tuple(range(40, 64)),
            tokens_per_block=128,
            sw_size_tokens=128,
            recurrent_state=True,
        ),
    ]

    layers, formats, relayed = _relay(flat, infos)

    assert len(layers) == 8 + 24 + 24
    assert formats[:8] == [_KV_TUPLE_FORMAT] * 8
    assert formats[8:] == [_PLANE_TUPLE_FORMAT] * 48
    # Each state slot is spread along the per-block token axis into 128 rows;
    # the byte count is unchanged.
    assert all(t[0].shape == (332, 128, 1, 192) for t in layers[8:32])
    assert all(t[0].shape == (332, 128, 1, 2048) for t in layers[32:])
    assert layers[8][0].dtype == torch.bfloat16
    assert layers[8][0].untyped_storage().data_ptr() == (
        conv[0].untyped_storage().data_ptr()
    )
    assert [(t[0] is k, t[1] is v) for t, k, v in zip(layers[:8], keys, values)] == [
        (True, True)
    ] * 8
    assert [info.layer_indices for info in relayed] == [
        tuple(range(8)),
        tuple(range(8, 32)),
        tuple(range(32, 56)),
    ]
    assert relayed[1].recurrent_state is True
    assert relayed[1].engine_group_id == 1
    assert relayed[1].sw_size_tokens == 128


def test_mla_planes_become_single_plane_tuples():
    """MLA latent and RoPE planes have different widths; each occupies one kernel group as an opaque plane."""
    latent = [torch.zeros(200, 1, 1, 128 * 512, dtype=torch.bfloat16)] * 3
    rope = [torch.zeros(200, 1, 1, 128 * 64, dtype=torch.bfloat16)] * 3
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=(0, 1, 2), tokens_per_block=128
        ),
        _engine_group_info(
            engine_group_id=0, layer_indices=(3, 4, 5), tokens_per_block=128
        ),
    ]

    layers, formats, relayed = _relay([*latent, *rope], infos)

    assert len(layers) == 6
    assert formats == [_PLANE_TUPLE_FORMAT] * 6
    assert [t[0].shape for t in layers[:3]] == [(200, 128, 1, 512)] * 3
    assert [t[0].shape for t in layers[3:]] == [(200, 128, 1, 64)] * 3
    assert [info.layer_indices for info in relayed] == [(0, 1, 2), (3, 4, 5)]


def test_page_native_2d_buffer_is_an_opaque_plane():
    """DeepSeek-V4-family page-resident 2-D uint8 buffers (one row is a whole page)."""
    page_bytes = 128 * 656
    pages = [torch.zeros(200, page_bytes, dtype=torch.uint8)] * 4
    infos = [
        _engine_group_info(
            engine_group_id=1,
            layer_indices=(0, 1, 2, 3),
            tokens_per_block=128,
            sw_size_tokens=2048,
        )
    ]

    layers, formats, relayed = _relay(pages, infos)

    assert [t[0].shape for t in layers] == [(200, 128, 1, 656)] * 4
    assert formats == [_PLANE_TUPLE_FORMAT] * 4
    assert relayed[0].layer_indices == (0, 1, 2, 3)
    assert relayed[0].sw_size_tokens == 2048


def test_kv_shaped_tensors_in_separate_infos_pair_within_each_info():
    """When K / V head dims differ, upstream splits them into two kernel groups: pair within each group, never across.

    The kernel only moves bytes between two planes of the same geometry and does
    not care which one is K and which is V, so such pairing is equally correct;
    this test pins that semantics down.
    """
    keys = [torch.zeros(NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)] * 2
    values = [torch.zeros(NUM_BLOCKS, BLOCK_SIZE, HEADS, 96)] * 2
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=(0, 1), tokens_per_block=BLOCK_SIZE
        ),
        _engine_group_info(
            engine_group_id=0, layer_indices=(2, 3), tokens_per_block=BLOCK_SIZE
        ),
    ]

    layers, formats, relayed = _relay([*keys, *values], infos)

    assert len(layers) == 2
    assert formats == [_KV_TUPLE_FORMAT] * 2
    assert [(t[0] is keys[0], t[1] is keys[1]) for t in layers[:1]] == [(True, True)]
    assert [(t[0] is values[0], t[1] is values[1]) for t in layers[1:]] == [(True, True)]
    assert [info.layer_indices for info in relayed] == [(0,), (1,)]


def test_kv_shaped_tensors_with_one_token_per_block_are_not_paired():
    # With tokens_per_block == 1 the K / V wire format is indistinguishable
    # from an opaque plane; treat everything as planes.
    flat, _, _ = _wire_mha(num_layers=2)
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=(0, 1, 2, 3), tokens_per_block=1
        )
    ]

    layers, formats, _ = _relay(flat, infos)

    assert len(layers) == 4
    assert formats == [_PLANE_TUPLE_FORMAT] * 4
    # Only one token per block: the whole block is a single row.
    assert all(
        t[0].shape == (NUM_BLOCKS, 1, 1, BLOCK_SIZE * HEADS * HEAD_DIM) for t in layers
    )


def test_state_plane_rows_shrink_when_tokens_per_block_does_not_divide():
    # 100 elements per page with tokens_per_block=128: pick 4, the largest
    # common divisor, so the row count divides the page evenly.
    state = [torch.zeros(10, 1, 1, 100)] * 2
    infos = [
        _engine_group_info(
            engine_group_id=1, layer_indices=(0, 1), tokens_per_block=128
        )
    ]

    layers, _, _ = _relay(state, infos)

    assert [t[0].shape for t in layers] == [(10, 4, 1, 25)] * 2


@pytest.mark.parametrize(
    "elements_per_block, tokens_per_block, expected",
    [(128 * 512, 128, 128), (100, 128, 4), (7, 128, 1), (1024, 1, 1)],
)
def test_rows_per_block_prefers_tokens_per_block(elements_per_block, tokens_per_block, expected):
    assert _rows_per_block(elements_per_block, tokens_per_block) == expected


def test_opaque_plane_is_a_zero_copy_view():
    tensor = torch.arange(4 * 6).reshape(4, 1, 1, 6)

    plane = opaque_plane(tensor, 3)

    assert plane.shape == (4, 3, 1, 2)
    assert plane.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    assert torch.equal(plane.reshape(-1), tensor.reshape(-1))


def test_declines_without_engine_group_infos():
    flat, _, _ = _wire_mha(num_layers=2)

    assert _relay(flat, ()) is None
    assert _relay(flat, None) is None


def test_declines_non_flat_format():
    flat, _, _ = _wire_mha(num_layers=2)
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=(0, 1, 2, 3), tokens_per_block=BLOCK_SIZE
        )
    ]

    assert (
        relay_sglang_registration(
            flat, [_FLAT_FORMAT, _KV_TUPLE_FORMAT, _FLAT_FORMAT, _FLAT_FORMAT], infos
        )
        is None
    )


def test_declines_non_contiguous_registration():
    infos = [
        _engine_group_info(
            engine_group_id=1, layer_indices=(0, 1), tokens_per_block=128
        )
    ]
    # The second tensor is a non-contiguous slice view.
    flat = [torch.zeros(4, 1, 1, 8), torch.zeros(8, 1, 1, 8)[:, :, :, :4]]

    assert _relay(flat, infos) is None


@pytest.mark.parametrize("indices", [(0, 1, 2), (0, 1, 2, 3, 4), (0, 1, 1, 3)])
def test_declines_infos_that_do_not_partition_registration(indices):
    flat, _, _ = _wire_mha(num_layers=2)
    infos = [
        _engine_group_info(engine_group_id=0, layer_indices=indices, tokens_per_block=BLOCK_SIZE)
    ]

    assert _relay(flat, infos) is None


def test_declines_zero_tokens_per_block():
    flat, _, _ = _wire_mha(num_layers=2)
    infos = [
        _engine_group_info(
            engine_group_id=0, layer_indices=(0, 1, 2, 3), tokens_per_block=0
        )
    ]

    assert _relay(flat, infos) is None
