# SPDX-License-Identifier: Apache-2.0
"""让 LMCache 的统一 KV 适配器认识 SGLang NPU 的堆叠式 KV 池。

SGLang 的 ``NPUMHATokenToKVPool`` 把全部层的 K（和 V）各放进一张连续张量
``[层数, 页数, 页大小, 头数, 头维]``（``_hicache_k_buffer``），并把
``pool.k_buffer`` / ``pool.v_buffer`` 直接指向它。上游
``SGLangUnifiedKVAdapter._resolve_pool_tensors`` 假设这两个属性是逐层的
``list[Tensor]``，其 ``if not k_buffer`` 对多维张量求布尔值时抛出::

    RuntimeError: Boolean value of Tensor with more than one value is ambiguous

本模块包装该方法：遇到堆叠式张量时按层切出零拷贝视图，并把页原生的
``[页数, 页大小, 头数, 头维]`` 折叠成槽原生的
``[页数 * 页大小, 头数, 头维]``。连接器要求注册张量的第 0 维是 token 槽且
能被 ``page_size`` 整除；它随后用 ``view(块数, page_size, 头数, 头维)`` 重新
折回块，字节布局与引擎原生视图完全一致。引擎自己的注意力内核继续读
``pool.k_buffer``，本模块不改写池对象上的任何属性。

MLA 族的 NPU 池同样是堆叠张量，但昇腾内核不支持 SGLang 统一路径判出的 MLA
格式（``NL_X_NB_BS_HS``）。本模块对这类池不介入，保持上游在构造连接器时的
原有报错，而不是让它变成"能启动但每次传输都失败"。

本补丁在 SGLang 引擎进程（scheduler）内生效，由插件激活逻辑在检测到
SGLang 运行时安装。
"""

# Standard
from typing import Any, Optional

# Third Party
import torch

# First Party
from lmcache_ascend._compat import import_init_logger

logger = import_init_logger()(__name__)

# 打在包装方法上的标记，保证安装幂等。
_PATCHED_FLAG = "_lmcache_ascend_npu_pool_views"


def _per_layer_slot_native(
    stacked: torch.Tensor, page_size: int
) -> Optional[list[torch.Tensor]]:
    """按层切出零拷贝视图，页原生的 4 维视图折叠为槽原生的 3 维。

    形状无法识别（既不是 3 维槽原生，也不是第 1 维等于 ``page_size`` 的 4 维
    页原生）时返回 ``None``。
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


def _is_mla_family(kv_pool: Any) -> bool:
    """池是否属于 MLA 族（``MLATokenToKVPool`` 及其 DSA / NPU 子类）。"""
    # Third Party
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    return isinstance(kv_pool, MLATokenToKVPool)


def stacked_pool_views(kv_pool: Any, page_size: int) -> Optional[tuple]:
    """返回堆叠式 NPU 池的逐层槽原生视图 ``(K_0..K_n, V_0..V_n)``。

    池不是堆叠张量形态（逐层列表、MLA 的 ``kv_buffer``、形状无法识别）时返回
    ``None``，交回上游按原有逻辑处理。

    Args:
        kv_pool: SGLang 的 KV 池对象（``token_to_kv_pool_allocator.get_kvcache()``）。
        page_size: 引擎的页大小（token 数）。
    """
    # MLA 池由上游通过 ``kv_buffer`` 识别；这里不介入。
    if getattr(kv_pool, "kv_buffer", None) is not None:
        return None
    # MLA 族的 NPU 池同样是堆叠张量，但昇腾内核不支持 SGLang 统一路径的 MLA
    # 格式（NL_X_NB_BS_HS）。不介入，保持上游构造连接器时的原有报错。
    if _is_mla_family(kv_pool):
        return None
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
    """包装 ``SGLangUnifiedKVAdapter._resolve_pool_tensors``（幂等）。"""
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


# 打在 DSV4 折叠包装上的标记，保证安装幂等。
_FOLD_PATCHED_FLAG = "_lmcache_ascend_dsv4_full_page_fold"


def install_dsv4_full_page_fold() -> None:
    """让 DSV4 的 FULL 页折叠器接受 NPU 的多维连续 buffer（幂等）。

    上游 ``_resolve_dsv4_full_page_rows``（DeepSeek-V4 的 FULL 侧车池，如 C4 压缩池、
    DSA indexer）要求输入是 2-D 连续张量，直接用 ``tensor[:rows].view(uint8)`` 按"页"
    展成 ``[full_block_count, 每页字节数]``。SGLang 在 NPU 上把这些池登记成多维布局
    （例如 C4 压缩池是 ``[full_block_count, 32, 1, 512]``），首维仍是页、每页内存连续，
    只是页内被拆成若干维，于是被 ``dim != 2`` 判定拒绝。

    该补丁在折叠前把"页内维度"压平：``tensor.reshape(tensor.shape[0], -1)``。因为首维
    是最外层且张量连续，这是零拷贝视图，每页字节布局与上游二维情形完全一致；后续
    ``_validate_page_native_tensors`` 也据此得到一致的二维页原生张量。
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
