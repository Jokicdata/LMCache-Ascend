# SPDX-License-Identifier: Apache-2.0
"""``npu_pool_views`` 的纯逻辑单元测试（不需要 NPU，也不依赖 SGLang）。"""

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
    """默认把池当作非 MLA 族，避免测试进程导入 SGLang。"""
    monkeypatch.setattr(npu_pool_views, "_is_mla_family", lambda kv_pool: False)


def _stacked_pool(num_layers, page_native=True):
    """构造一个带堆叠张量的伪 NPU MHA 池，逐层填入可区分的值。"""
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
    # K 层在前、V 层在后，各自保持层序；值直接来自池张量（零拷贝）。
    assert [view[0, 0, 0].item() for view in views] == [1, 2, 3, -1, -2, -3]
    assert views[0].untyped_storage().data_ptr() == (
        pool.k_buffer.untyped_storage().data_ptr()
    )
    assert views[3].untyped_storage().data_ptr() == (
        pool.v_buffer.untyped_storage().data_ptr()
    )
    # 折叠后的槽原生视图按块折回去，与引擎原生的逐层页布局逐元素一致。
    page_native = (NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)
    for layer in range(3):
        assert torch.equal(
            views[layer].view(page_native), pool.k_buffer[layer].view(page_native)
        )
        assert torch.equal(
            views[3 + layer].view(page_native), pool.v_buffer[layer].view(page_native)
        )


def test_declines_per_layer_list_pool():
    # 上游认识的逐层 list 形态，交回上游按原有逻辑处理。
    pool = SimpleNamespace(
        k_buffer=[torch.zeros(NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)],
        v_buffer=[torch.zeros(NUM_BLOCKS * BLOCK_SIZE, HEADS, HEAD_DIM)],
    )

    assert stacked_pool_views(pool, BLOCK_SIZE) is None


def test_declines_mla_family_even_when_stacked(monkeypatch):
    # MLA 族的 NPU 池同样是堆叠张量，但昇腾内核不支持统一路径判出的 MLA 格式。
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
        (NUM_BLOCKS, HEAD_DIM),  # 2 维：既不是槽原生 3 维，也不是页原生 4 维
        (NUM_BLOCKS, BLOCK_SIZE * 2, HEADS, HEAD_DIM),  # 页原生但页大小对不上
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
