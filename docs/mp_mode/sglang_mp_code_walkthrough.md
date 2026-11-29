# SGLang × LMCache MP 模式在昇腾上的适配代码全解（手把手）

> 本文把「让 SGLang 的推理服务以 LMCache MP 模式跑在昇腾 NPU 上」所改/所加**全部代码**逐一讲清楚：
> 每处改动**为什么要改、原来怎么坏、改成什么、原理是什么**。配合《组会用文档》里的启动/测试命令一起看。
>
> 适配范围：**只改本仓 `LMCache-Ascend`**（`lmcache_ascend/` 包 + 对上游 SGLang / LMCache 源码的
> 按版本打补丁），不改镜像、不改 CANN、不动物理机。代码基线：SGLang 0.5.23 / LMCache dev / CANN 9.1.0。

---

## 0. 先建立全局图：谁在什么时候被调用

一次 `sglang.launch_server --enable-lmcache` 的启动，沿途会触发下面这条链（★ 是本仓的介入点）：

```
                              ┌─────────────────────────────────────────────┐
  python -m sglang.launch_server --enable-lmcache                             │
                              │                                             │
                              ▼                                             │
            SGLang ModelRunner.init_memory_pool()                            │
                              │  ★ sglang_patch.py 在 attention_backend=="ascend"
                              │    分支里注入：  if enable_lmcache: import lmcache_ascend
                              ▼                                             │
                    import lmcache  （LMCache 内部初始化）                     │
                              │                                             │
                              │  NpuDeviceOps.ensure_native() 里 import lmcache_ascend.c_ops
                              ▼                                             │
            ★ lmcache_ascend/__init__.py 执行激活逻辑：                        │
              - _seed_partial_lmcache_device_ops()      （时序补丁）           │
              - _patch_shape_desc_factory()             （描述符）            │
              - _patch_sglang_npu_pool_views()          （KV 池布局）          │
              - _patch_sglang_unified_layout_relay()    （注册格式重排）        │
                              │                                             │
                              ▼                                             │
        SGLang scheduler 构造 KV 池 (NPUMHATokenToKVPool ...)                  │
                              │  ★ npu_pool_views.py 把堆叠池切成逐层视图        │
                              ▼                                             │
        构造 UnifiedLMCacheMPConnector（客户端） ──gRPC──►  lmcache server 进程  │
                                                         ★ unified_layout_relay.py
                                                           把扁平注册重排成 16/17
                                                           格式，喂给昇腾传输内核
```

**一句话分工**：

| 模块 | 运行在哪个进程 | 解决什么 |
|---|---|---|
| `sglang_patch.py` | SGLang 引擎 | 让 `--enable-lmcache` 时把本仓插件 `import` 进来 |
| `__init__.py` | 任意被 `import lmcache` 的进程 | 激活总闸 + 时序补丁 + 装配各子补丁 |
| `npu_pool_views.py` | SGLang 引擎（scheduler） | SGLang 堆叠 KV 池 → 逐层槽原生视图；DSV4 多维池折叠 |
| `unified_layout_relay.py` | lmcache server | 扁平的逐层 4-D 张量 → 昇腾内核的 16/17 格式元组 |
| `shape_desc_factory.py` | 任意 MP 进程 | 让内核收到「插件版」`PageBufferShapeDesc`（多 4 个 int32） |
| `sglang_adapter.py` | SGLang 引擎 | 连接器初始化 rank 映射 + TP>1 的 HCCL 死锁修复 |
| `npu_model_compat.py` | SGLang 引擎 | DeepSeek-V4/GLM 的 7 处 SGLang 源码补丁（算子/kernel 兼容） |

---

## 1. `lmcache_ascend/__init__.py` —— 激活总闸与「时序补丁」

### 1.1 它被谁触发、什么时候触发

`SglangPatcher` 在 `init_memory_pool` 里插了一行 `import lmcache_ascend`（见 §2）。但更常见的入口是：
LMCache 自己在 `NpuDeviceOps.ensure_native()` 里 `import lmcache_ascend.c_ops`——**这发生在 `import lmcache` 还没执行完的“半初始化”窗口里**。所有 patch 都要在这个窗口内完成装配。

### 1.2 关键坑：`_seed_partial_lmcache_device_ops()` —— 不补就慢 8 倍

```python
def _seed_partial_lmcache_device_ops() -> None:
    import lmcache
    if hasattr(lmcache, "device_ops"):
        return
    class _LazyDeviceOpsProxy:
        def __getattr__(self, name):
            real = getattr(sys.modules.get("lmcache"), "device_ops", None)
            if real is not None and not isinstance(real, _LazyDeviceOpsProxy):
                return getattr(real, name)
            import lmcache_ascend.c_ops as ascend_c_ops
            sym = getattr(ascend_c_ops, name, None)
            if sym is not None:
                return sym
            from lmcache.v1.platform.base.device_ops import DeviceOps
            return getattr(DeviceOps(), name)
    lmcache.device_ops = _LazyDeviceOpsProxy()
```

**为什么需要它**：

```
时间线（没有这个补丁时）：
  import lmcache
    └─ 平台初始化 → import lmcache_ascend.c_ops
         └─ 插件激活逻辑 import lmcache.v1.kv_layer_groups
              └─ 该模块顶层写： from lmcache import device_ops   ← 此刻 device_ops 还不存在！
                   └─ ImportError → 整个插件激活失败 → LMCache 判定"插件没找到"
                        └─ 所有 MP 传输退化为 torch 基线，慢约 8×（无报错，极隐蔽）
```

`_LazyDeviceOpsProxy` 在那个窗口里先“占位”：任何 `lmcache.device_ops.xxx` 的访问，先查真单例，没有就转去
`lmcache_ascend.c_ops`（原生算子）或 `DeviceOps()` 兜底。等 `import lmcache` 收尾、真单例挂上去后，
代理自动把访问转发给它。**没有这层，MP 模式“能跑但极慢”，是这套适配里最阴的坑之一。**

### 1.3 激活逻辑（文件末尾的条件块）

```python
if not LMCACHE_ASCEND_PATCHED:
    _seed_partial_lmcache_device_ops()          # 必须先做

    if _is_vllm_runtime():
        _patch_logical_block_size()             # 本任务无关（vLLM 专用）

    try:
        _patch_shape_desc_factory()             # 描述符：所有 MP 进程都要，无条件
    except Exception as exc:
        init_logger(__name__).warning(...)      # 单独兜底：失败则内核按原错误暴露

    if _is_sglang_runtime():                    # 需要导入 sglang 自身模块，只在引擎进程装
        try:
            _patch_sglang_npu_pool_views()      # 含 install_npu_pool_views + install_dsv4_full_page_fold
        except Exception as exc:
            init_logger(__name__).warning(...)

    try:
        _patch_sglang_unified_layout_relay()    # 在 lmcache server 进程生效，无条件武装
    except Exception as exc:
        init_logger(__name__).warning(...)

    LMCACHE_ASCEND_PATCHED = True
```

**设计要点**：
- `_is_sglang_runtime()` = `"sglang" in sys.modules or any("sglang" in arg for arg in sys.argv)`，
  用来区分“引擎进程”（可导入 sglang）与“lmcache server 进程”（没有 sglang）。
- 每个 patch 用 `try/except` 单独兜底：**某个补丁失败不能中断整个激活**，否则 `device_ops` 原生算子绑定不上，
  影响比它本身更大。
- `_patch_shape_desc_factory` 与 `_patch_sglang_unified_layout_relay` **无条件**装（两类进程都要）。

---

## 2. `integration/patch/sglang/sglang_patch.py` —— 把插件塞进 SGLang 的入口

`SglangPatcher` 用 `VersionRange("0.5.2","0.5.8")` 限定版本，核心是往
`sglang/srt/model_executor/model_runner(_kv_cache_mixin).py` 的 `init_memory_pool` 里**注入一行 import**。

**改动前**（SGLang 源码）：

```python
# Initialize token_to_kv_pool
is_nsa_model = is_deepseek_nsa(self.model_config.hf_config)
if self.server_args.attention_backend == "ascend":
    if self.use_mla_backend:
        self.token_to_kv_pool = AscendMLAPagedTokenToKVPool(...)
```

**改动后**：

```python
if self.server_args.attention_backend == "ascend":
    if self.server_args.enable_lmcache:      # ★ 新增
        import lmcache_ascend                # ★ 新增：触发 §1 的整套激活
    if self.use_mla_backend:
        self.token_to_kv_pool = AscendMLAPagedTokenToKVPool(...)
```

**为什么放在这里**：KV 池一建好，紧接着就要构造 LMCache 连接器（`UnifiedLMCacheMPConnector`），
此刻插件必须已经激活、各种 monkeypatch 必须已就位。放在 `init_memory_pool` 的最前，时序刚好。
**幂等**：若下一行已有 `enable_lmcache` 则跳过；写入前 `_backup_file` 备份、`ast` 校验。

---

## 3. `integration/sglang/npu_pool_views.py` —— 让 KV 池“可被注册”

### 3.1 问题：SGLang 的 NPU KV 池是「堆叠张量」，LMCache 只认识「逐层列表」

SGLang 的 `NPUMHATokenToKVPool` 把**所有层**的 K（和 V）各放进一张连续大张量：

```
k_buffer.shape = [层数, 页数, 页大小, 头数, 头维]
v_buffer.shape = 同上
```

而上游 `SGLangUnifiedKVAdapter._resolve_pool_tensors` 假设 `k_buffer/v_buffer` 是
`list[Tensor]`（一层一个张量），它里面写：

```python
k_buffer = getattr(kv_pool, "k_buffer", None)
if not k_buffer or not v_buffer or ...:      # ← 对多维 Tensor 求 bool 直接抛异常
```

运行时报：

```
RuntimeError: Boolean value of Tensor with more than one value is ambiguous
```

### 3.2 改动：包装 `_resolve_pool_tensors`，按层切零拷贝视图

```python
def stacked_pool_views(kv_pool, page_size):
    if getattr(kv_pool, "kv_buffer", None) is not None:   # MLA 池交给上游
        return None
    if _is_mla_family(kv_pool):                            # MLA 族不介入
        return None
    k_buffer = getattr(kv_pool, "k_buffer", None)
    v_buffer = getattr(kv_pool, "v_buffer", None)
    ...
    k_layers = _per_layer_slot_native(k_buffer, page_size)
    v_layers = _per_layer_slot_native(v_buffer, page_size)
    return (*k_layers, *v_layers)

def _per_layer_slot_native(stacked, page_size):
    layers = []
    for layer in range(stacked.shape[0]):
        view = stacked[layer]                 # 取第 layer 层，零拷贝
        if view.dim() == 4 and view.shape[1] == page_size:
            view = view.reshape(-1, *view.shape[2:])   # 页原生 4-D → 槽原生 3-D
        layers.append(view)
    return layers
```

**图示**：把 `[层, 页, 页大小, 头, 头维]` 变成 `N` 个 `[页*页大小, 头, 头维]` 的视图

```
k_buffer  [L, P, BS, NH, HS]  ──按 layer 切──►  layer0 [P, BS, NH, HS]
                                                  │ reshape(-1, NH, HS)
                                                  ▼
                                                [P*BS, NH, HS]   （零拷贝，同一块显存）
                                               layer1 [P*BS, NH, HS]
                                               ...
```

**为什么这样对**：连接器要求注册张量第 0 维是“token 槽”且能被 `page_size` 整除；它随后会
`view(块数, page_size, 头, 头维)` 折回块。文档里明确：字节布局与引擎原生视图**完全一致**，
引擎自己的注意力内核继续读 `pool.k_buffer`，本补丁不改池对象任何属性（只加视图，不动数据）。

### 3.3 MLA 族为什么“不介入”

MLA（`MLATokenToKVPool`）在 NPU 上也是堆叠张量，但昇腾传输内核**不支持** SGLang 统一路径判出的
MLA 格式（`NL_X_NB_BS_HS`）。若强行介入，会“服务能起、但每次传输都失败”。所以这里显式返回 `None`，
让上游按原有逻辑报错，问题更早更清楚。

### 3.4 新增：`install_dsv4_full_page_fold()` —— DeepSeek-V4 多维池折叠（本任务新增）

DeepSeek-V4 的“压缩侧车池”（如 C4 压缩池）在 NPU 上是**多维连续张量**，而上游
`_fold_dsv4_full_page_rows` 只接受 2-D：

```python
# 上游（简化）
if tensor.dim() != 2 or not tensor.is_contiguous():
    raise NotImplementedError(f"requires a contiguous 2-D {pool_name} buffer, got "
                              f"shape={tuple(tensor.shape)} ...")
```

NPU 上 C4 池是 `(257, 32, 1, 512)`（首维=页数，其余是页内布局，内存连续），于是直接报
`got shape=(257, 32, 1, 512)`。我们的补丁：

```python
def _fold_dsv4_full_page_rows(self, pool_name, tensor, *, rows_per_full_block, full_block_count):
    if tensor.dim() > 2 and tensor.is_contiguous():
        flattened = tensor.reshape(tensor.shape[0], -1)   # 页内维度压平，零拷贝
        tensor = flattened
    return upstream_fold(self, pool_name, tensor,
                         rows_per_full_block=rows_per_full_block,
                         full_block_count=full_block_count)

```

**原理**：首维是最外层且张量连续，`reshape(shape[0], -1)` 是**零拷贝视图**，每页字节布局与上游
二维情形完全一致，后面的 `view(uint8).reshape(full_block_count, -1)` 照常工作。

> **进度说明**：该补丁让 DSV4 越过了 C4 卡点；但 C128 压缩池在 NPU 上是 `(17,16,1,512)`，
> 物理只有 17 个 block，而上游按 257 个 FULL page 要求行数，`17 < 257` 仍被拒。这不是 reshape 能
> 安全补齐的（凑到 257 行会读到错误地址、算错结果），需按 NPU 的 C128 块地址映射重写这段适配 —— **待续**。
> 该折叠补丁本身是正确的必要前置，已保留。

---

## 4. `integration/sglang/unified_layout_relay.py` —— 核心！把注册张量重排成内核认识的格式

### 4.1 问题：SGLang 统一路径“一层一个 4-D 张量”，昇腾内核不认

SGLang 的 `UnifiedLMCacheMPConnector` 把每个 KV 分量摊平成**一个大列表**逐个注册，
服务端探测器对“一层一个 4-D 张量”一律判成格式 `NL_X_NB_BS_NH_HS`（记作 FLAT，`kv_size==1`）。
但昇腾的块传输内核只接受 **格式 2 / 13 / 16 / 17**。于是每次 store/retrieve 都在 `prepare_group` 被拒。

### 4.2 三种格式是什么

LMCache 的 KV 张量按「层 / 平面 / 块 / 块内槽 / 头 / 头维」组织，用一串维度名描述：

| 格式 | 维度名 | 含义 | 本仓用途 |
|---|---|---|---|
| FLAT（上游判定） | `NL_X_NB_BS_NH_HS` | 逐层 `[块, 块大小, 头, 头维]` 平铺 | 升腾内核不支持 |
| **16** | `NL_X_TWO_X_NB_BS_NH_HS` | **逐层 `(K_i, V_i)` 二元组** | K/V 分量 |
| **17** | `NL_X_NP_X_NB_BS_ONE_HS` | **逐层 1..4 个单头平面组成的元组** | MLA 潜变量/索引器/循环状态等 |

```
FLAT:   [L0 ][L1 ][L2 ] ... [Ln ]           每个是一个 [NB, BS, NH, HS]
             │ relay 重排
             ▼
格式16:  (K0,V0)(K1,V1)(K2,V2) ...          逐层 (K, V) 二元组
格式17:  (P0)(P1) ...                       逐层一个“单平面元组”，元素是 [NB, rows, 1, W]
```

### 4.3 关键概念：`EngineGroupInfo`（内核组）

注册消息里每个张量都带一份 `EngineGroupInfo`，它按 (形状, dtype) 分桶，**恰好对应上游
`KVLayerGroupsManager` 的一个内核组**，并声明了该组的 `tokens_per_block`、是否 `recurrent_state`、
滑动窗口大小等。relay 就**逐内核组**重排：

```python
for info in engine_group_infos:
    tensors = [discovered[i] for i in info.layer_indices]
    if _is_kv_component(tensors, info.tokens_per_block):
        # K/V：组内前半是 K、后半是 V，配成逐层 (K_i, V_i)
        half = len(indices)//2
        for k_i, v_i in zip(indices[:half], indices[half:]):
            layers.append((discovered[k_i], discovered[v_i]))
        layer_formats.extend([_KV_TUPLE_FORMAT] * half)          # 16
    else:
        # 其余：当作不透明字节平面，重看成 [NB, rows, 1, 每行元素数]
        for t in tensors:
            layers.append((opaque_plane(t, info.tokens_per_block),))
        layer_formats.extend([_PLANE_TUPLE_FORMAT] * len(tensors))  # 17
    relayed_infos.append(msgspec.structs.replace(info, layer_indices=new_indices))
```

### 4.4 为什么要“按 token 维切行”（`opaque_plane` / `_rows_per_block`）

内核要求每个平面的一行放得进一个 UB 队列槽：`AlignUp32(payload_bytes) <= ub_segment`。
但一个循环状态槽、或一个 MLA 潜变量页动辄 64KB~2MB。做法是沿**块内 token 维**把一个页摊成多行：

```python
def _rows_per_block(elements_per_block, tokens_per_block):
    # 从 tokens_per_block 向下找最大因子，使能整除页内元素数
    for rows in range(tokens_per_block, 0, -1):
        if tokens_per_block % rows == 0 and elements_per_block % rows == 0:
            return rows
    return 1

def opaque_plane(tensor, tokens_per_block):
    num_blocks = tensor.shape[0]
    elements_per_block = tensor.numel() // num_blocks
    rows = _rows_per_block(elements_per_block, tokens_per_block)
    return tensor.reshape(num_blocks, rows, 1, -1)     # 零拷贝视图
```

**为什么不破坏语义**：传输逻辑全部以**块**为单位（整块搬运、按整块跳过），把一页切成多行不改变任何
块级语义，只是让每行落进 UB 槽。

### 4.5 拦截点为什么选 `NpuDeviceSpec.create_cache_context`

```python
def install_unified_layout_relay():
    from lmcache.v1.platform.devices.npu import NpuDeviceSpec
    upstream_create = NpuDeviceSpec.create_cache_context

    def create_cache_context_with_relay(self, *args, **kwargs):
        infos = kwargs.get("engine_group_infos") or (args[3] if len(args) > 3 else None)
        _PENDING_INFOS.set(infos)
        _RELAYED_INFOS.set(None)
        try:
            _bind_relay_once()              # 第一次构造时才真正绑定
            return upstream_create(self, *args, **kwargs)
        finally:
            _PENDING_INFOS.reset(...); _RELAYED_INFOS.reset(...)
    NpuDeviceSpec.create_cache_context = create_cache_context_with_relay
```

原因：`cache_context` 模块是在 `create_cache_context` **内部懒导入**的，而插件在 `import lmcache` 中途激活，
此刻直接导入会递归进入尚未初始化完的子模块。包装一层，把真正的绑定推迟到「第一次注册 KV cache」时。

`_bind_relay_once()` 里还做了一件事：把 `KVLayerGroupsManager` 换成透传子类
`_RelayAwareKVLayerGroupsManager`，这样重排后改写过的 `layer_indices` 能被真正用上：

```python
class _RelayAwareKVLayerGroupsManager(upstream_manager):
    def __init__(self, *args, **kwargs):
        relayed_infos = _RELAYED_INFOS.get()
        if relayed_infos is not None:
            # 用改写后的分组声明构造（否则层下标对不上）
            kwargs["engine_group_infos"] = relayed_infos
            _RELAYED_INFOS.set(None)
        super().__init__(*args, **kwargs)
```

> 用 `ContextVar` 而非全局变量交接 `_PENDING_INFOS / _RELAYED_INFOS`，是为了**多线程注册不串数据**。

---

## 5. `integration/shape_desc_factory.py` —— 描述符结构体对齐（32 字节的坑）

### 5.1 现象

传输被内核拒绝：

```
plane N engine base offset is only valid for format 2, got <一个随机大数>
```

### 5.2 原理：同名不同大小的两个结构体

- 上游 `lmcache_native.PageBufferShapeDesc`：**32 字节**。
- 本仓 `lmcache_ascend.c_ops.PageBufferShapeDesc`：字段一一对应，但**多一个昇腾专有字段**
  `plane_engine_base_offset_bytes[4]`（仅格式 2 用），所以更大。

两个 pybind 类各自注册、**C++ 类型名相同**。当上游工厂返回“上游结构体”实例、内核却按“插件结构体”
解读时，pybind 会按值“兼容”拷贝 —— **只拷了 32 字节，超出部分是未初始化内存**，于是 base offset 是随机数。

### 5.3 改动：把工厂模块里的 `PageBufferShapeDesc` 名字重绑到插件类

```python
def install_plugin_shape_desc_factory():
    import lmcache_ascend.c_ops as c_ops
    plugin_cls = c_ops.PageBufferShapeDesc
    for module_name in ("lmcache.v1.common.utils", "lmcache.v1.gpu_connector.utils"):
        module = importlib.import_module(module_name)      # 装不上就跳过
        if not hasattr(module, "make_page_buffer_shape_desc"): continue
        module.PageBufferShapeDesc = plugin_cls             # ★ 重绑
        setattr(module, _PATCHED_FLAG, True)
```

**为什么有效**：`make_page_buffer_shape_desc` 在**调用时**才解析模块级名字 `PageBufferShapeDesc`，
所以只要重新绑定模块属性，工厂后续构造的就是插件类，内核收到的就是完整结构体。与导入顺序无关。

---

## 6. `integration/sglang/sglang_adapter.py` —— 连接器初始化 + HCCL 死锁修复

### 6.1 rank 映射：local_rank vs global_rank

```python
def LMCacheConnector__init__(self, sgl_config, tp_size, rank, k_pool, v_pool):
    if k_pool is None or len(k_pool) == 0:
        raise ValueError("k_pool cannot be empty during initialization.")
    kv_dtype = k_pool[0].dtype
    if k_pool[0].is_cuda and k_pool[0].device.index is not None:
        local_rank = k_pool[0].device.index      # 本卡物理设备号，用于 torch.device("npu:{local_rank}")
    else:
        local_rank = rank
    # rank 是全局 tp_rank（用于元数据），local_rank 是本地设备号
    self.lmcache_engine = init_lmcache_engine(sgl_config, tp_size, local_rank, rank, kv_dtype)
    ...
    self.kvcaches = [k_pool, v_pool]             # NPU: [K_tensor, V_tensor]，各自 [层, 块, 块大小, 头, 头维]
    self.lmcache_engine.post_init(kvcaches=self.kvcaches)
```

**要点**：`self.rank` 后面用 `local_rank`（`torch.device()` 要本地号）；而给引擎做元数据用全局 `rank`。
两者混淆会在 TP>1、多卡编号时算错设备。

### 6.2 TP>1 的 HCCL 死锁修复（`_global_min_tokens`）

```python
def LMCacheLayerwiseConnector_global_min_tokens(self, local_tokens, tp_group, device):
    if self.tp_size == 1:
        return local_tokens
    t = torch.tensor([local_tokens], dtype=torch.int32, device=device)
    torch.cuda.synchronize()                 # ★ 必须：先同步，再做 all_reduce
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=tp_group)
    return int(t.item())
```

**为什么**：高负载下 NPU 的 task manager 可能出现「计算 kernel 与 HCCL all_reduce 竞争」的竞态，
不先同步会**永久死锁**。`torch.cuda.synchronize()`（在 NPU 上等价同步当前设备）把顺序钉死。
`tp_size==1` 时直接返回，省掉一次通信。

---

## 7. `integration/patch/sglang/npu_model_compat.py` —— DeepSeek-V4 / GLM 的 7 处源码补丁

这些是**模型层**（不是 MP 传输层）的兼容补丁：让 SGLang 的 DeepSeek-V4/GLM 在昇腾上能加载/推理。
全部特性：**env 网关（默认 inert）、幂等（marker 命中跳过）、`ast.parse` 校验、写前自动备份到
`tempfile/sglang_src_backup`**。运行 `python -m lmcache_ascend.integration.patch.sglang.npu_model_compat` 应用。

| # | 补丁 | 文件 | 开关 | 作用 | 原问题 |
|---|---|---|---|---|---|
| 1 | V4.1 indexer 池补参 | `dsv4/dsv4_memory_pool.py` | 始终 | 对齐基类签名 `force_fp4/index_k_page8` | `build_indexer_pool` 传参 `TypeError` |
| 2 | GLM 单平面 indexer | `models/deepseek_v2.py` | `LMCACHE_ASCEND_DSA_SINGLE_KPOOL` | 强制用 `Indexer`（带 NPU forward） | `IndexerKPool` 无 NPU forward，NotImplemented |
| 3 | DSV4 hc_pre 走 torch | `models/deepseek_v4.py` | `LMCACHE_ASCEND_FORCE_TORCH_HC_PRE` | 跳过 `npu_hc_pre` | 特定图捕获下 `aclnnHcPre` 依赖 |
| 4 | conv1d dtype 统一 | `mamba/causal_conv1d_triton.py` | 始终 | `tl.load(...).to(conv_states dtype)` | triton-ascend fp32/bf16 不一致 |
| 5 | **hc_split_sinkhorn torch** | `layernorm/mhc.py` | `LMCACHE_ASCEND_TORCH_HC_SINKHORN` | TileLang-only kernel 的纯 torch 实现 | TileLang 无 NPU 后端 |
| 6 | **mhc_combine torch** | `layernorm/mhc.py` | `LMCACHE_ASCEND_TORCH_MHC_COMBINE` | `y=Σ_k pre·x` 的 torch 归约 | Triton kernel 面向 GPU 调优 |
| 7 | **npu_hc_post→torch** | `models/deepseek_v4_mhc.py` | `LMCACHE_ASCEND_FORCE_TORCH_HC_POST` | 绕过 `aclnnHcPost` 依赖 | 部分场景无 HcPost |

### 7.1 示例：补丁 5 的纯 torch sinkhorn（数值对齐上游 kernel）

上游 `hc_split_sinkhorn_kernel` 是 TileLang 写的 Sinkhorn 归一，NPU 跑不了。torch 版：

```python
def _lmcache_hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    b, s, _ = mixes.size(); hc = hc_mult
    x = mixes.float(); scale = hc_scale.float(); base = hc_base.float()
    pre  = torch.sigmoid(x[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(x[..., hc:2*hc] * scale[1] + base[hc:2*hc])
    comb = x[..., 2*hc:].reshape(b, s, hc, hc) * scale[2] + base[2*hc:].reshape(hc, hc)
    comb = torch.exp(comb - comb.max(dim=-1, keepdim=True).values)
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):                 # 行列交替归一（Sinkhorn）
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre.to(mixes.dtype), post.to(mixes.dtype), comb.to(mixes.dtype)
```

逐位对齐上游 kernel：初始行 softmax 行归一 + `+eps`；Sinkhorn 做 `iters-1` 次行列交替归一；
`post*x + Σ_j comb·residual` 的归约顺序一致。

### 7.2 框架：`_apply` 的幂等与安全

```python
def _apply(path, old, new, marker):
    src = path.read_text(encoding="utf-8")
    if marker in src:               # 已打过 → 跳过
        return True
    if src.count(old) != 1:         # 必须唯一命中，否则不猜
        print(f"[warn] expected 1 match, got {src.count(old)}"); return False
    out = src.replace(old, new)
    ast.parse(out)                  # 语法校验，坏补丁绝不落盘
    shutil.copy2(path, _backup_dir() / f"{path.name}.{stamp}")  # 备份原文件
    path.write_text(out, encoding="utf-8")
    return True
```

---

## 8. 数据流全景：一次 retrieve 的字节走向

```
SGLang scheduler 侧
  KV 池 NPUMHATokenToKVPool
    └─ npu_pool_views: 把 [层,页,页大小,头,头维] 切成逐层 [页*页大小,头,头维] 视图
         └─ 连接器按层注册（扁平列表，FLAT 格式）
                │  gRPC 注册消息（含 EngineGroupInfo）
                ▼
lmcache server 侧
  unified_layout_relay:
    - K/V 分量  → 逐层 (K_i, V_i) 元组，格式 16
    - 其余平面  → 按 token 维切行，[NB,rows,1,W] 单平面元组，格式 17
    - 同步改写 layer_indices（KVLayerGroupsManager 要用）
         └─ shape_desc_factory: 传入插件的 PageBufferShapeDesc（含 plane_engine_base_offset_bytes[4]）
                ▼
        昇腾块传输内核（aclnn）整块搬运，按 UB 槽切行
                ▼
        命中 → 返回 token 数 → 引擎把这部分 KV 直接装回，跳过对应 prefill（TTFT↓）
```

---

## 9. 环境变量 / 开关速查

| 变量 | 作用 | 何时需要 |
|---|---|---|
| `LMCACHE_ASCEND_SGLANG_BACKUP_DIR` | 补丁备份目录 | 自定义备份位置时 |
| `LMCACHE_ASCEND_DSA_SINGLE_KPOOL` | GLM 单平面 indexer | GLM-5.3 |
| `LMCACHE_ASCEND_FORCE_TORCH_HC_PRE` | DSV4 hc_pre 走 torch | 需要绕过 npu_hc_pre 时 |
| `LMCACHE_ASCEND_TORCH_HC_SINKHORN` | sinkhorn 纯 torch | TileLang 不可用时 |
| `LMCACHE_ASCEND_TORCH_MHC_COMBINE` | mhc_combine 纯 torch | 同上 |
| `LMCACHE_ASCEND_FORCE_TORCH_HC_POST` | npu_hc_post→torch | 无 aclnnHcPost 时 |
| `SGLANG_OPT_FUSE_WQA_WKV=false` | **不融合 wq_a+wkv** | DSV4 W8A8 乱码时（★关键） |
| `SGLANG_OPT_USE_FUSED_HASH_TOPK=false` | HashTopK 走 torch | NPU 无 nvcc |
| `SGLANG_OPT_USE_TILELANG_MHC_PRE/POST=false` | 不用 TileLang mHC | NPU |
| `SGLANG_MAMBA_CONV_DTYPE=float32` | conv1d dtype | DSV4 |
| `ASCEND_CUSTOM_OPP_PATH=$V1:$V2` | 双 vendor 算子 | DSV4（custom_transformer + customize） |
| `ASCEND_GLOBAL_LOG_LEVEL=3` | 降日志级别 | 防止日志暴涨写满盘 |

---

## 10. 一图总结：四类问题

```
┌─────────────────── 适配的四类问题 ───────────────────┐
│                                                      │
│  ① 激活时序   import lmcache 半初始化窗口            │
│              → _seed_partial_lmcache_device_ops     │
│              （不补则 MP 退化 torch，慢 8×）          │
│                                                      │
│  ② KV 布局    堆叠池 / 扁平注册 / 16·17 格式         │
│              → npu_pool_views + unified_layout_relay │
│                                                      │
│  ③ 结构体     32B vs 插件结构体                      │
│              → shape_desc_factory 重绑工厂类          │
│                                                      │
│  ④ 模型算子   DeepSeek-V4 / GLM 的 NPU kernel 缺口    │
│              → npu_model_compat 7 处源码补丁          │
│                                                      │
└──────────────────────────────────────────────────────┘
```

**结论**：MP 模式在昇腾上能跑通（Qwen2.5-7B 已验证并测速），其本质是把“引擎侧的 KV 内存布局”
与“缓存服务侧传输内核的期望格式”做一次**零拷贝的翻译**，再补上激活时序、描述符结构体、以及
DeepSeek/GLM 专属的算子/源码兼容。所有改动都收在本仓内，镜像与 CANN 不动。
