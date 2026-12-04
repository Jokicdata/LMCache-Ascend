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
SGLang 运行时安装。它不导入 SGLang 的任何模块：对池的识别全部通过
属性探测（duck typing），对 ``sglang`` 命名空间零依赖、零修改。
"""

# Standard
from typing import Any, Optional

# Third Party
import torch

# Third Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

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


def _looks_like_mla_family(kv_pool: Any) -> bool:
    """池是否属于 MLA 族（潜变量或侧车结构，没有独立的 K / V buffer）。

    纯属性探测，不导入 SGLang 模块：MLA 族要么有潜变量 ``kv_buffer``，
    要么有压缩侧车字典 ``kv_pools``；MHA 族则有独立的 ``k_buffer`` /
    ``v_buffer``。三者全无的怪池也按"不认识"处理（返回 True 不介入，
    上游以原有错误暴露）。
    """
    if getattr(kv_pool, "kv_buffer", None) is not None:
        return True
    if getattr(kv_pool, "kv_pools", None) is not None:
        return True
    return getattr(kv_pool, "k_buffer", None) is None


def stacked_pool_views(kv_pool: Any, page_size: int) -> Optional[tuple]:
    """返回堆叠式 NPU 池的逐层槽原生视图 ``(K_0..K_n, V_0..V_n)``。

    池不是堆叠张量形态（逐层列表、MLA 的 ``kv_buffer``、形状无法识别）时返回
    ``None``，交回上游按原有逻辑处理。

    Args:
        kv_pool: SGLang 的 KV 池对象（``token_to_kv_pool_allocator.get_kvcache()``）。
        page_size: 引擎的页大小（token 数）。
    """
    # MLA 池由潜变量或侧车字典识别；这里不介入（duck typing，不 import sglang）。
    if _looks_like_mla_family(kv_pool):
        return None
    # MLA 族的 NPU 池同样是堆叠张量，但昇腾内核不支持 SGLang 统一路径的 MLA
    # 格式（NL_X_NB_BS_HS）。不介入，保持上游构造连接器时的原有报错。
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


# 打在“跳过 request-scoped 池”包装上的标记，保证安装幂等。
_REQ_SCOPED_FLAG = "_lmcache_ascend_dsv4_skip_request_scoped"


def install_dsv4_skip_request_scoped() -> None:
    """让 DSV4 的内容寻址注册只保留与 FULL 页空间对齐的侧车池（幂等）。

    上游 ``_resolve_dsv4_full_page_tensors`` 的前提是：每个压缩/索引侧车池的
    ``kv_buffer`` 都**按 FULL block-id 空间寻址**（行数 == ``full_block_count``）。
    这在 CUDA 的排布下成立，但在昇腾 NPU 上不成立：C128 压缩池是独立的小地址
    空间（本模型 ``c128_size=256``、每层 buffer 形如 ``(17,16,1,512)``，即 16 个
    逻辑页 + 1，行数 17），与 FULL 的 ``full_block_count=257`` 完全不对齐。上游把
    它按 257 折叠，就撞 ``rows=17 < required=257``。

    本补丁在调用上游前，只保留 ``kv_buffer[0].shape[0] == full_block_count`` 的池
    （C4 KV / C4 indexer / 与 FULL 对齐的比例 1·2 KV），剔除几何不匹配的池（如
    C128），注册完还原。剔除的压缩池由引擎在请求内按其自身地址空间重建（与纯
    SGLang 语义一致），不进入跨请求的内容寻址 KV 缓存。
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


# 打在“页原生张量校验压平”包装上的标记，保证安装幂等。
_VALIDATE_FLAT_FLAG = "_lmcache_ascend_dsv4_validate_flatten"


def install_dsv4_validate_flatten() -> None:
    """让 DSV4 的页原生校验接受 NPU 的多维连续 buffer（幂等）。

    上游 ``_validate_page_native_tensors`` 要求 SWA / state / FULL 侧车张量是
    **2-D 页原生**。SGLang 在 NPU 上把这些池登记成多维页布局（例如 SWA 每层
    ``(26,128,1,512)``，``26`` 是页数、其余是页内布局，内存连续），于是被
    ``dim != 2`` 拒绝。

    本补丁在调用上游校验前，把任意 ``dim>2`` 的连续张量按 ``reshape(shape[0], -1)``
    压平成 2-D 页原生视图（零拷贝，首维最外层且连续，每页字节布局不变），再交给
    上游做形状/连续性/页数一致性校验。FULL 侧车此前已由 fold 补丁压平，这里对其
    是 no-op。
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
