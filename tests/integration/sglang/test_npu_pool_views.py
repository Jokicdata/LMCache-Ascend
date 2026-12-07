# SPDX-License-Identifier: Apache-2.0
"""Pure-logic unit tests for ``npu_pool_views`` (no NPU and no SGLang required)."""

# Standard
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache_ascend.integration.sglang.npu_pool_views import (
    install_npu_pool_views,
    stacked_pool_views,
)
import lmcache_ascend.integration.sglang.npu_pool_views as npu_pool_views

NUM_BLOCKS = 16
BLOCK_SIZE = 64
HEADS = 4
HEAD_DIM = 128


@pytest.fixture(autouse=True)
def _non_mla_pool(monkeypatch):
    """Treat the pool as non-MLA by default so the tests never import SGLang."""
    monkeypatch.setattr(npu_pool_views, "_is_mla_family", lambda kv_pool: False)


def _stacked_pool(num_layers, page_native=True):
    """Build a fake NPU MHA pool with stacked tensors, filling each layer with a distinguishable value."""
    if page_native:
        shape = (NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)
    else:
        shape = (NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)
    k_buffer = torch.zeros(num_layers, *shape)
    v_buffer = torch.zeros(num_layers, *shape)
    for layer in range(num_layers):
        k_buffer[layer] = layer + 1
        v_buffer[layer] = -(layer + 1)
    return SimpleNamespace(k_buffer=k_buffer, v_buffer=v_buffer)


@pytest.mark.parametrize("page_native", [True, False])
def test_stacked_pool_is_split_into_per_layer_slot_native_views(page_native):
    pool = _stacked_pool(num_layers=3, page_native=page_native)

    views = stacked_pool_views(pool, BLOCK_SIZE)

    assert len(views) == 6
    slot_native = (NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)
    assert all(view.shape == slot_native for view in views)
    # K layers first, V layers after, each preserving layer order; the values
    # come straight from the pool tensors (zero-copy).
    assert [view[0, 0, 0].item() for view in views] == [1, 2, 3, -1, -2, -3]
    assert views[0].untyped_storage().data_ptr() == (
        pool.k_buffer.untyped_storage().data_ptr()
    )
    assert views[3].untyped_storage().data_ptr() == (
        pool.v_buffer.untyped_storage().data_ptr()
    )
    # Folding each slot-native view back per block matches the engine-native
    # per-layer page layout element-wise.
    page_native = (NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)
    for layer in range(3):
        assert torch.equal(
            views[layer].view(page_native), pool.k_buffer[layer].view(page_native)
        )
        assert torch.equal(
            views[3 + layer].view(page_native), pool.v_buffer[layer].view(page_native)
        )


def test_declines_per_layer_list_pool():
    # The per-layer list shape is already understood upstream; decline and let
    # upstream keep its original handling.
    pool = SimpleNamespace(
        k_buffer=[torch.zeros(NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)],
        v_buffer=[torch.zeros(NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)],
    )

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


def test_declines_mla_family_even_when_stacked(monkeypatch):
    # MLA-family NPU pools are stacked tensors too, but the Ascend kernels do
    # not support the MLA format the unified path would detect.
    pool = _stacked_pool(num_layers=2)
    monkeypatch.setattr(npu_pool_views, "_is_mla_family", lambda kv_pool: True)

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


def test_declines_pool_with_kv_buffer():
    pool = _stacked_pool(num_layers=2)
    pool.kv_buffer = torch.zeros(2, NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM)

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


def test_declines_mismatched_layer_counts():
    pool = _stacked_pool(num_layers=2)
    pool.v_buffer = torch.zeros(3, NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


@pytest.mark.parametrize(
    "layer_shape",
    [
        (NUM_BLOCKS, HEAD_DIM),  # 2-D: neither slot-native 3-D nor page-native 4-D
        (NUM_BLOCKS, BLOCK_SIZE * 2, HEADS, HEAD_DIM),  # page-native but wrong page size
    ],
)
def test_declines_unrecognized_layer_shape(layer_shape):
    pool = SimpleNamespace(
        k_buffer=torch.zeros(2, *layer_shape),
        v_buffer=torch.zeros(2, *layer_shape),
    )

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


def test_installed_wrapper_routes_stacked_pool_and_is_idempotent():
    # Third Party
    unified_kv_adapter = pytest.importorskip(
        "lmcache.integration.sglang.unified_kv_adapter"
    )
    pool = _stacked_pool(num_layers=2)

    install_npu_pool_views()
    resolve = unified_kv_adapter.SGLangUnifiedKVAdapter._resolve_pool_tensors
    install_npu_pool_views()

    assert unified_kv_adapter.SGLangUnifiedKVAdapter._resolve_pool_tensors is resolve
    views = resolve(SimpleNamespace(page_size=BLOCK_SIZE), pool)
    assert len(views) == 4
    assert [view[0, 0, 0].item() for view in views] == [1, 2, -1, -2]
