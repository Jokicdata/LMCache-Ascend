# SPDX-License-Identifier: Apache-2.0
"""把 SGLang 统一 MP 路径注册的扁平张量列表重排成昇腾块传输内核接受的布局。

SGLang 的 ``UnifiedLMCacheMPConnector`` 把每个 KV 分量的张量摊平成一个列表逐张
注册，服务端 ``SGLANG_Detector`` 对这种"一层一个 4 维张量"的结构一律判定为
``NL_X_NB_BS_NH_HS``（``kv_size == 1``）。LMCache-Ascend 的块传输内核只接受
格式 2 / 13 / 16 / 17（见 ``csrc/kernels/kernels/multi_layer/
block_transfer_contract.md``），于是每次 store / retrieve 都会在
``prepare_group`` 被拒绝。

每张注册张量还随注册消息带有 ``EngineGroupInfo``：它按（形状, dtype）分桶，
一个 info 恰好对应上游 ``KVLayerGroupsManager`` 的一个内核组，并声明了该组的
``tokens_per_block`` / ``recurrent_state`` / 滑动窗口。本模块据此逐内核组重排：

1. **K / V 分量**（``[NB, BS, NH, HS]``，``BS`` 等于 ``tokens_per_block``）：
   组内前半是 K、后半是 V，配成逐层 ``(K_i, V_i)`` 元组，格式
   ``NL_X_TWO_X_NB_BS_NH_HS``（16）。
2. **其余张量**（MLA 的潜变量 / RoPE 平面、DSA 索引器、循环状态、按页存放的
   2 维缓冲）：当作不透明的字节平面，重看成 ``[NB, T, 1, 每块元素数 / T]`` 的
   单平面元组，格式 ``NL_X_NP_X_NB_BS_ONE_HS``（17）。``T`` 取 info 声明的
   ``tokens_per_block``。

把一个大页沿"块内 token 维"摊成多行是必须的：内核要求每个平面的一行放得进
一个 UB 队列槽（``AlignUp32(payload_bytes) <= ub_segment``），而一个循环状态
槽或一个 MLA 潜变量页动辄 64KB 到 2MB。传输逻辑全部以块为单位（整块搬运、
按整块跳过），所以切行不改变任何块级语义。

重排只动 Python 嵌套和张量视图，不拷贝数据。``EngineGroupInfo.layer_indices``
同步改写成新的层下标：``KVLayerGroupsManager`` 要求每个内核组的层下标与引擎组
声明完全一致。

本模块运行在 ``lmcache server`` 进程，在 NPU cache context 构造期间完成。
拦截点选在 ``NpuDeviceSpec.create_cache_context``：``cache_context`` 模块在它
内部懒导入，而插件在 ``import lmcache`` 中途激活，此刻不能提前导入。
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

# First Party
from lmcache_ascend._compat import import_init_logger

logger = import_init_logger()(__name__)

# 上游对 SGLang 统一路径"一层一个 4 维张量"的判定结果（kv_size == 1）。
_FLAT_FORMAT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS
# 逐层 (K, V) 元组。
_KV_TUPLE_FORMAT = lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS
# 逐层 1..4 个单头平面组成的元组，各平面宽度可以不同。
_PLANE_TUPLE_FORMAT = lmcache_native.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS

# 打在包装函数 / 类上的标记属性，保证安装幂等。
_PATCHED_FLAG = "_lmcache_ascend_sglang_unified_layout_relay"

# 三个拦截点之间的逐次调用交接：注册在 server 主循环上同步完成，用
# ContextVar 隔离，避免多线程注册时串数据。
_PENDING_INFOS: contextvars.ContextVar = contextvars.ContextVar(
    "lmcache_ascend_pending_engine_group_infos", default=None
)
_RELAYED_INFOS: contextvars.ContextVar = contextvars.ContextVar(
    "lmcache_ascend_relayed_engine_group_infos", default=None
)


def _rows_per_block(elements_per_block: int, tokens_per_block: int) -> int:
    """返回一页切成几行：``tokens_per_block`` 的最大因子，且能整除页内元素数。

    上游要求 ``tokens_per_block`` 是 ``slots_per_block``（即行数）的整数倍，
    内核要求每行放得进一个 UB 队列槽。从 ``tokens_per_block`` 开始向下找，
    1 总是满足条件。
    """
    # 从 tokens_per_block 开始向下枚举可能的行数：优先切成尽量多的行（每行
    # 更小、更容易放进 UB 队列槽），同时必须同时整除 tokens_per_block（上游
    # 对 slots_per_block 的整除要求）和页内元素数（切分不产生余数）。
    for rows in range(tokens_per_block, 0, -1):
        if tokens_per_block % rows == 0 and elements_per_block % rows == 0:
            return rows
    return 1


def opaque_plane(tensor: torch.Tensor, tokens_per_block: int) -> torch.Tensor:
    """把一张按块存放的张量重看成 ``[NB, rows, 1, 每行元素数]`` 的单平面。

    入参是 SGLang 连接器注册的线格式（``[NB, 1, 1, W]`` 或 ``[NB, bytes]``），
    第 0 维是块。返回值零拷贝共享同一块存储。

    Args:
        tensor: 连续的注册张量，第 0 维是块。
        tokens_per_block: info 声明的每块 token 数，必须为正。

    Returns:
        形如 ``[NB, rows, 1, W]`` 的视图，``rows`` 是 ``tokens_per_block`` 的因子。
    """
    # 第 0 维是块，总元素数除以块数得到每个块内的元素个数。
    num_blocks = tensor.shape[0]
    elements_per_block = tensor.numel() // num_blocks
    # 决定一个块（页）切成几行，然后重看成 [块数, 行数, 1, 每行元素数]。
    # reshape 在连续张量上是零拷贝视图，返回值与入参共享同一块存储。
    rows = _rows_per_block(elements_per_block, tokens_per_block)
    return tensor.reshape(num_blocks, rows, 1, -1)


def _is_kv_component(tensors: Sequence[torch.Tensor], tokens_per_block: int) -> bool:
    """这组张量是否是 ``[NB, BS, NH, HS]`` 形态的 K / V 分量。

    ``BS`` 必须等于 info 声明的 ``tokens_per_block``：不透明平面在线格式里
    第 1 维恒为 1，而 ``tokens_per_block`` 为 1 时两者无法区分，这种情况不配对，
    按不透明平面处理（字节搬运同样正确）。
    """
    # 前置条件：tokens_per_block > 1（否则无法与不透明平面区分）、组内张量
    # 数量为偶数（K / V 必须成对）。
    if tokens_per_block <= 1 or len(tensors) < 2 or len(tensors) % 2:
        return False
    # 首张必须是 4 维且第 1 维恰好等于 tokens_per_block（[NB, BS, NH, HS]）。
    first = tensors[0]
    if first.dim() != 4 or first.shape[1] != tokens_per_block:
        return False
    # 组内所有张量的形状和 dtype 必须完全一致，才可能是同一内核组的 K / V。
    return all(
        tensor.shape == first.shape and tensor.dtype == first.dtype
        for tensor in tensors
    )


def relay_sglang_registration(
    discovered: Any,
    formats: Sequence[Any],
    engine_group_infos: Optional[Sequence[Any]],
) -> Optional[tuple[list, list, list]]:
    """把扁平的注册张量列表改写成昇腾内核接受的逐层结构。

    Args:
        discovered: 上游探测返回的逐注册项张量列表。
        formats: 与 ``discovered`` 等长的逐项 ``EngineKVFormat``。
        engine_group_infos: 引擎侧随注册消息传来的原始分组声明。

    Returns:
        ``(layers, formats, engine_group_infos)``：``layers`` 每项是一个内核组
        的一层（K / V 分量是 ``(K_i, V_i)`` 元组，其余是单平面元组），
        ``engine_group_infos`` 的 ``layer_indices`` 已按新下标改写。结构不是
        SGLang 统一路径的注册形态（没有分组声明、格式不符、张量不连续、声明
        没有恰好划分注册项）时返回 ``None``，上游结果原样保留。
    """
    # ---------- 第一段：入口校验，任何一条不满足都放弃桥接、原样保留上游结果 ----------
    # 必须拿到张量列表和引擎侧的分组声明，否则无从重排。
    if not isinstance(discovered, list) or not engine_group_infos:
        return None
    num_registered = len(discovered)
    # formats 必须与张量一一对应。
    if len(formats) != num_registered:
        return None
    # 只接管"上游把所有注册项都判成扁平格式"的情形（即 SGLang 统一路径）。
    if any(fmt is not _FLAT_FORMAT for fmt in formats):
        return None
    # 所有注册张量必须是内存连续的 torch.Tensor（reshape 零拷贝的前提）。
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.is_contiguous()
        for tensor in discovered
    ):
        return None
    # 每个分组声明都必须带正的 tokens_per_block。
    if any(info.tokens_per_block <= 0 for info in engine_group_infos):
        return None

    # ---------- 第二段：建立"注册项下标 -> 所属分组序号"的唯一映射 ----------
    # 每个注册项必须恰好属于一个 EngineGroupInfo：越界或被两个组重复声明都放弃。
    owner_of: dict[int, int] = {}
    for ordinal, info in enumerate(engine_group_infos):
        for flat_idx in info.layer_indices:
            if not 0 <= flat_idx < num_registered or flat_idx in owner_of:
                return None
            owner_of[flat_idx] = ordinal
    if len(owner_of) != num_registered:
        return None

    # ---------- 第三段：逐组重排成内核接受的逐层结构 ----------
    layers: list[tuple] = []
    layer_formats: list[Any] = []
    relayed_infos = []
    for info in engine_group_infos:
        # 取出本组声明覆盖的注册张量（仍按引擎给的原始下标顺序）。
        indices = list(info.layer_indices)
        tensors = [discovered[flat_idx] for flat_idx in indices]
        # 记录本组新层下标的起点，稍后回填 EngineGroupInfo.layer_indices。
        first_new_index = len(layers)
        if _is_kv_component(tensors, info.tokens_per_block):
            # K / V 分量：组内前半是 K、后半是 V，按下标配成逐层 (K_i, V_i)
            # 元组，格式 16（NL_X_TWO_X_NB_BS_NH_HS）。
            half = len(indices) // 2
            for key_idx, value_idx in zip(indices[:half], indices[half:], strict=True):
                layers.append((discovered[key_idx], discovered[value_idx]))
            layer_formats.extend([_KV_TUPLE_FORMAT] * half)
            new_indices = list(range(first_new_index, len(layers)))
        else:
            # 其余分量（MLA 平面 / DSA 索引器 / 循环状态等）：当作不透明字节
            # 平面，逐张重看成单平面元组，格式 17（NL_X_NP_X_NB_BS_ONE_HS）。
            for tensor in tensors:
                layers.append((opaque_plane(tensor, info.tokens_per_block),))
            layer_formats.extend([_PLANE_TUPLE_FORMAT] * len(tensors))
            new_indices = list(range(first_new_index, len(layers)))
        # 用 msgspec.structs.replace 生成改写了 layer_indices 的新声明对象
        # （EngineGroupInfo 是不可变 struct，不能原地修改）。
        relayed_infos.append(
            msgspec.structs.replace(info, layer_indices=tuple(new_indices))
        )

    # ---------- 第四段：打印桥接结果摘要，便于在 server 日志里核对 ----------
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
    """在已导入的 NPU cache context 模块上绑定桥接（幂等，不触发导入）。"""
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
        # 第一步：先让上游探测器正常完成发现，拿到逐注册项的张量和格式。
        discovered, formats = upstream_detect(
            kv_caches, layer_index_groups, serving_engine, layout_hints
        )
        # 只对 SGLang 引擎接管；其他引擎保持上游结果不变。
        if serving_engine != EngineType.SGLANG:
            return discovered, formats
        # 第二步：尝试桥接重排。_PENDING_INFOS 里存放的是外层包装
        # （create_cache_context_with_relay）在调用前塞进来的原始分组声明。
        relayed = relay_sglang_registration(discovered, formats, _PENDING_INFOS.get())
        if relayed is None:
            # 结构不符合预期：原样返回上游结果，让错误按原路径暴露。
            return discovered, formats
        # 第三步：把改写后的分组声明放进 _RELAYED_INFOS，供紧随其后构造的
        # KVLayerGroupsManager（_RelayAwareKVLayerGroupsManager）取用。
        layers, relayed_formats, relayed_infos = relayed
        _RELAYED_INFOS.set(relayed_infos)
        return layers, relayed_formats

    class _RelayAwareKVLayerGroupsManager(upstream_manager):
        """透传子类：若本次注册发生过桥接，就用改写后的分组声明构造。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            # 读取 detect_with_relay 留下的改写结果；没有则按上游原参数构造。
            relayed_infos = _RELAYED_INFOS.get()
            if relayed_infos is not None:
                # engine_group_infos 可能按位置参数（第 3 个）或关键字参数传入，
                # 两种形式都要替换成改写后的声明；替换完立刻清空 ContextVar，
                # 防止下一次注册误用上一次的数据。
                if len(args) > 2:
                    args = (*args[:2], relayed_infos, *args[3:])
                else:
                    kwargs["engine_group_infos"] = relayed_infos
                _RELAYED_INFOS.set(None)
            super().__init__(*args, **kwargs)

    # 把包装函数的 __name__ 改回原名，避免日志/反射里出现误导性的名字；
    # 给包装函数和透传子类都打上标记属性供幂等检查；最后把模块引用替换成
    # 包装版本。此后 cache_context 内部对这两个名字的访问都会走到新实现。
    detect_with_relay.__name__ = "normalize_and_discover_per_layer_formats"
    setattr(detect_with_relay, _PATCHED_FLAG, True)
    setattr(_RelayAwareKVLayerGroupsManager, _PATCHED_FLAG, True)
    npu_cache_context.normalize_and_discover_per_layer_formats = detect_with_relay
    npu_cache_context.KVLayerGroupsManager = _RelayAwareKVLayerGroupsManager
    logger.info(
        "Installed SGLang unified registration relay on the NPU cache context"
    )


def install_unified_layout_relay() -> None:
    """包装 ``NpuDeviceSpec.create_cache_context``，把绑定推迟到首次构造时。

    ``cache_context`` 模块在 ``create_cache_context`` 内部懒导入，而插件在
    ``import lmcache`` 中途激活，此时立即导入它会递归进入尚未初始化完成的
    子模块。包装已加载的 ``create_cache_context`` 即可把绑定推迟到 server
    第一次注册 KV cache 时。
    """
    # Third Party
    from lmcache.v1.platform.devices.npu import NpuDeviceSpec

    if getattr(NpuDeviceSpec.create_cache_context, _PATCHED_FLAG, False):
        return
    upstream_create = NpuDeviceSpec.create_cache_context

    def create_cache_context_with_relay(self: Any, *args: Any, **kwargs: Any) -> Any:
        # engine_group_infos 是 create_cache_context 的第 4 个位置参数，也可能
        # 按关键字传入；这里把它取出来，供稍后的探测器包装读取。
        infos = kwargs.get("engine_group_infos")
        if infos is None and len(args) > 3:
            infos = args[3]
        # 把原始分组声明放进 ContextVar（而不是全局变量），保证并发注册时
        # 每个线程/任务看到的是自己的数据；token 用于 finally 里恢复原值。
        pending_token = _PENDING_INFOS.set(infos)
        relayed_token = _RELAYED_INFOS.set(None)
        try:
            # 此时 cache_context 模块已由 upstream_create 即将导入完毕，
            # 在调用前完成实际绑定（幂等，首次调用才会真正替换）。
            _bind_relay_once()
            return upstream_create(self, *args, **kwargs)
        finally:
            # 无论构造成功与否都恢复 ContextVar，避免污染后续调用。
            _RELAYED_INFOS.reset(relayed_token)
            _PENDING_INFOS.reset(pending_token)

    create_cache_context_with_relay.__name__ = "create_cache_context"
    setattr(create_cache_context_with_relay, _PATCHED_FLAG, True)
    NpuDeviceSpec.create_cache_context = create_cache_context_with_relay
    logger.info(
        "SGLang unified registration relay armed for the NPU transfer kernel "
        "(binds on first cache-context construction)"
    )
