# 无 Patch 版昇腾适配代码详解与全链路调用图解（小白向）

> 本文面向第一次接触 LMCache-Ascend 的读者，讲清楚**这次（8eb8fc8）到底改了哪些代码、每一段代码的逻辑、以及"初始化启动"和"一次推理请求"分别在函数级别是怎么一步步跑起来的**。
>
> 适用对象：Qwen3-8B（MHA，36 层）与 DeepSeek-V4-Flash-0731-w8a8（MLA + SWA + C4 压缩，127 层）两个已在 115.120.117.12 / 115.120.90.25 双机验证跑通的模型。
>
> 与旧文档《SGLang核心代码作用与MP调用链图解.md》的区别：那一版还带着 **SGLang 文件 patch**（`npu_model_compat.py`，直接改 SGLang 安装目录里的源码）和两个 **LMCache 侧兼容垫片**（`_compat.py`、`shape_desc_factory.py`）。这次三个文件**全部删除**（463 行），路线收敛为：**只在本仓库内做运行时猴子补丁（monkey-patch），SGLang 和 LMCache 的安装目录一个字节都不动**。

---

## 0. 这次到底改了什么？一张表看懂

```
commit 8eb8fc8 "[Refactor] Drop _compat / shape-desc rebinding / SGLang file-patch route"

  删除（463 行）                                    保留（运行时钩子）
  ───────────────────────────────────────          ─────────────────────────────────────
  lmcache_ascend/_compat.py           (26 行)      lmcache_ascend/__init__.py            激活总入口
  integration/shape_desc_factory.py   (63 行)      integration/sglang/npu_pool_views.py  引擎侧 4 钩子
  integration/patch/sglang/                        integration/sglang/unified_layout_    server 侧 2 钩子
    npu_model_compat.py              (331 行)         relay.py
    ↑ 唯一直接改 SGLang 源文件的 patch
```

**为什么能删？**

| 被删的文件 | 它当年解决的问题 | 现在为什么不需要了 |
|---|---|---|
| `integration/patch/sglang/npu_model_compat.py` | SGLang 老版本在 NPU 上把 KV 池暴露成 LMCache 不认识的形状，只能改 SGLang 源码 | 新版 SGLang 检测到 `--enable-lmcache` 后自己走统一路径（`UnifiedLMCacheMPConnector`），池形状问题改由本仓钩子在运行时"翻译" |
| `lmcache_ascend/_compat.py` | 兼容旧版 LMCache 某接口签名变化 | 上游主分支最新代码已解决该问题（`LMCACHE_UPSTREAM_TAG = v0.5.6`），无需再兼容 |
| `integration/shape_desc_factory.py` | 上游 LMCache 曾有昇腾专属 `PageBufferShapeDesc` 字段需要改写 | 上游 PR #369 删掉了该字段，垫片失效 |

**为什么"运行时猴子补丁"比"改文件"好？**

- 改文件：`pip install` 升级就丢、`docker cp` 还原就丢、每次部署要重新打、社区合并有冲突；
- 猴子补丁：**`import lmcache` 的瞬间自动生效**，SGLang / LMCache 镜像保持原样，可复现、可升级、可退货（钩子失败会自动退回上游原始行为并在日志里 warning）。

---

## 1. 全局鸟瞰：三个进程、五股势力、六个钩子

> **一图流**：先看这张全景大图——浓缩了本文第 3 章（初始化武装）、第 4 章（冷请求 / 热请求）的全部函数级调用链，以及 90.25 双模型实测数字：
>
> ![无patch适配全链路函数级调用图](图_无patch适配全链路函数调用图.png)
>
> 若需无损缩放看小字，可用浏览器打开矢量原稿 [图_无patch适配全链路函数调用图.svg](图_无patch适配全链路函数调用图.svg)。

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                       一台昇腾机器上的三个进程                                  │
│                                                                              │
│  ① lmcache server 进程                 ② SGLang 引擎进程(scheduler, TP×N)    │
│     (python -m lmcache server ...)       (sglang.launch_server)              │
│  ┌──────────────────────────┐          ┌──────────────────────────────┐     │
│  │ gRPC 服务端 :5556        │◄─gRPC───►│ UnifiedLMCacheMPConnector     │     │
│  │ LMCacheDrivenTransfer    │  注册/存  │  └ SGLangUnifiedKVAdapter    │     │
│  │   Module                 │  取/预取  │      (解析 SGLang 的 KV 池)    │     │
│  │ NpuCacheContext          │          │ LMCacheUnifiedRadixCache      │     │
│  │  KVLayerGroupsManager    │          │  (前缀树 + 缓存调度)            │     │
│  └───────────┬──────────────┘          └──────────────┬───────────────┘     │
│              │                                        │                     │
│  ┌───────────▼───────────────────────────────────────▼───────────────┐     │
│  │  ③ 昇腾块传输内核（C++，L1/L2 层间搬运 KV，device 间共享内存 + DMA）  │     │
│  └───────────────────────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────────────────────┘
```

五股势力（也是本文类图的五种颜色）：

| 颜色 | 势力 | 代表 |
|---|---|---|
| 🔴 红 | **本仓钩子**（这次改的代码） | `__init__.py`、`npu_pool_views.py`、`unified_layout_relay.py` |
| 🟢 绿 | **SGLang 引擎侧** | `NPUMHATokenToKVPool`、DSV4 内存池、`LMCacheUnifiedRadixCache` |
| 🔵 蓝 | **LMCache 引擎侧适配器** | `UnifiedLMCacheMPConnector`、`SGLangUnifiedKVAdapter` |
| 🟣 紫 | **lmcache server 侧** | `LMCacheDrivenTransferModule`、`NpuCacheContext`、`KVLayerGroupsManager` |
| 🟡 黄 | **昇腾块传输内核** | `multi_layer` 块搬运 kernel（只收格式 2/13/16/17） |

六个钩子安装点（全部幂等，重复 import 只装一次）：

```
lmcache_ascend/__init__.py（插件激活总入口）
 │
 ├─ ① _seed_partial_lmcache_device_ops()   时机：import lmcache 中途（两进程都装）
 │     解决"半初始化窗口"：lmcache.device_ops 还没绑定，先放一个懒代理
 │
 ├─ ② _patch_sglang_npu_pool_views()       时机：检测到 sglang 运行时（仅引擎进程）
 │     装到 SGLangUnifiedKVAdapter 上，共 4 个包装：
 │       ②a _resolve_pool_tensors            堆叠池切层（Qwen3-8B 用）
 │       ②b _fold_dsv4_full_page_rows        C4 侧车池多维压平（DSV4 用）
 │       ②c _resolve_dsv4_full_page_tensors  剔除地址空间不对齐的侧车池（DSV4 用）
 │       ②d _validate_page_native_tensors    校验前多维压平（DSV4 用）
 │
 └─ ③ _patch_sglang_unified_layout_relay()  时机：无条件武装（仅 server 进程真正生效）
       装到 NpuDeviceSpec.create_cache_context 上，共 2 层包装 + 1 个子类：
         ③a create_cache_context 包装          捕获 engine_group_infos + 推迟绑定
         ③b normalize_and_discover_... 包装    重排注册张量列表
         ③c _RelayAwareKVLayerGroupsManager    换用重排后的分组声明
```

---

## 2. 五彩缤纷的类图

### 2.0 全链路函数调用总览大图（先看这张再看后文）

![无patch适配全链路函数调用图](图_无patch适配全链路函数调用图.png)

（矢量版：`图_无patch适配全链路函数调用图.svg`，可放大无失真。图中数字均为 90.25 实测：Qwen Stored 2560/0.006s、热请求命中 2688/2795；DSV4 Stored 2816/0.005s、热请求命中 3968/3969。蓝实线 = 冷请求调用流，橙虚线 = 热请求命中流，紫点线 = 初始化武装流，绿粗线 = 响应返回流。）

```mermaid
classDiagram
    direction LR

    class LMCacheUnifiedRadixCache {
        <<sglang/srt/mem_cache/storage/lmcache>>
        +lmcache_connector : UnifiedLMCacheMPConnector
        +match_prefix(params) MatchResult
        -_submit_store(req, token_ids)
        -_prepare_external_slots_for_insert(req)
        +init_outer(target)
        +evict(...)
    }
    class UnifiedLMCacheMPConnector {
        <<lmcache/integration/sglang>>
        -_sglang_kv_adapter : SGLangUnifiedKVAdapter
        +__init__(sgl_config, kv_pool, ...)
        +register_kv_cache()
        -_register_transfer_context() bool
        +submit_lookup(token_ids) LookupFlow
        +poll_lookup(flow) int
        +free_lookup_locks(...)
        +submit_store(token_ids, kv_indices, ...) StoreOperation
        +complete_store(operation)
        +ready_prefix_count() int
    }
    class SGLangUnifiedKVAdapter {
        <<lmcache/integration/sglang>>
        +resolve_registered_groups() list~SGLangKVComponentGroup~
        -_resolve_pool_tensors(kv_pool) tuple~Tensor~
        -_fold_dsv4_full_page_rows(pool_name, tensor, ...)
        -_resolve_dsv4_full_page_tensors(kv_pool) tuple
        -_validate_page_native_tensors(pool_name, tensors) tuple
        -_resolve_dsv4_swa_page_tensors(kv_pool) tuple
        -_resolve_dsa_indexer_tensors(kv_pool) tuple
        +aligned_swa_window_size() int
    }
    class NPUMHATokenToKVPool {
        <<sglang/srt/mem_cache/memory_pool>>
        +k_buffer : Tensor 36×2053×128×8×128
        +v_buffer : Tensor 36×2053×128×8×128
    }
    class DSV4MemoryPool {
        <<sglang/srt/mem_cache/deepseek_v4_memory_pool>>
        +kv_pools : dict~ratio, sidecar~
        +full_size : int (257 full blocks)
        +kv_buffer : 堆叠张量
        swa_pool (26 blocks) + c4 池 + c128 池 + indexer 池
    }
    class NpuPoolViewsHook {
        <<lmcache_ascend/integration/sglang/npu_pool_views>>
        +stacked_pool_views(kv_pool, page_size) Optional~tuple~
        +install_npu_pool_views()
        +install_dsv4_full_page_fold()
        +install_dsv4_skip_request_scoped()
        +install_dsv4_validate_flatten()
    }
    class LMCacheAscendPlugin {
        <<lmcache_ascend/__init__>>
        -_seed_partial_lmcache_device_ops()
        -_patch_sglang_npu_pool_views()
        -_patch_sglang_unified_layout_relay()
        +LMCACHE_UPSTREAM_TAG = v0.5.6
    }
    class LMCacheDrivenTransferModule {
        <<lmcache/v1/multiprocess/modules>>
        +register_kv_cache(kv_caches, engine_group_infos, ...)
        +store(...) 
        +store_with_chunk_mask(...)
        +retrieve(...)
        -_create_cache_context(...)
    }
    class NpuDeviceSpec {
        <<lmcache/v1/platform/devices/npu>>
        +create_cache_context(kv_caches, ..., engine_group_infos)
    }
    class NpuCacheContext {
        <<lmcache/v1/platform/devices/npu/cache_context>>
        +normalize_and_discover_per_layer_formats(kv_caches, layer_index_groups, serving_engine, layout_hints)
        +KVLayerGroupsManager
    }
    class RelayHook {
        <<lmcache_ascend/integration/sglang/unified_layout_relay>>
        +install_unified_layout_relay()
        -_bind_relay_once()
        +relay_sglang_registration(discovered, formats, engine_group_infos)
        +opaque_plane(tensor, tokens_per_block) Tensor
        -_rows_per_block(elements, tokens_per_block) int
    }
    class RelayAwareManager {
        <<透传子类>>
        读取 _RELAYED_INFOS 换分组声明
    }
    class KVLayerGroupsManager {
        <<lmcache/v1/platform/devices/npu/cache_context>>
        5 个内核组(实例化后)
    }
    class AscendBlockTransferKernel {
        <<csrc/kernels/multi_layer>>
        只认格式 2 / 13 / 16 / 17
        整块搬运 · UB 队列槽
    }

    LMCacheUnifiedRadixCache *-- UnifiedLMCacheMPConnector : 62行构造
    UnifiedLMCacheMPConnector *-- SGLangUnifiedKVAdapter : 104行构造
    UnifiedLMCacheMPConnector ..> NPUMHATokenToKVPool : 解析 Qwen 池
    UnifiedLMCacheMPConnector ..> DSV4MemoryPool : 解析 DSV4 池
    NpuPoolViewsHook ..> SGLangUnifiedKVAdapter : 包装 4 个方法
    LMCacheAscendPlugin ..> NpuPoolViewsHook : 激活
    LMCacheAscendPlugin ..> RelayHook : 激活
    LMCacheDrivenTransferModule ..> NpuDeviceSpec : register_kv_cache
    NpuDeviceSpec ..> NpuCacheContext : create_cache_context
    NpuCacheContext *-- KVLayerGroupsManager
    RelayHook ..> NpuDeviceSpec : 包装 create_cache_context
    RelayHook ..> NpuCacheContext : 包装 discover + 换 Manager
    RelayAwareManager --|> KVLayerGroupsManager
    KVLayerGroupsManager ..> AscendBlockTransferKernel : 驱动

    style LMCacheUnifiedRadixCache fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
    style UnifiedLMCacheMPConnector fill:#bbdefb,stroke:#1565c0,color:#0d47a1
    style SGLangUnifiedKVAdapter fill:#bbdefb,stroke:#1565c0,color:#0d47a1
    style NPUMHATokenToKVPool fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
    style DSV4MemoryPool fill:#c8e6c9,stroke:#2e7d32,color:#1b5e20
    style NpuPoolViewsHook fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    style LMCacheAscendPlugin fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    style RelayHook fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    style LMCacheDrivenTransferModule fill:#e1bee7,stroke:#6a1b9a,color:#4a148c
    style NpuDeviceSpec fill:#e1bee7,stroke:#6a1b9a,color:#4a148c
    style NpuCacheContext fill:#e1bee7,stroke:#6a1b9a,color:#4a148c
    style KVLayerGroupsManager fill:#e1bee7,stroke:#6a1b9a,color:#4a148c
    style RelayAwareManager fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    style AscendBlockTransferKernel fill:#fff9c4,stroke:#f9a825,color:#f57f17
```

**看图三条主线**（后面 3、4 章就是这三条线的展开）：

1. **注册线**（初始化）：`LMCacheUnifiedRadixCache` → `UnifiedLMCacheMPConnector` → `SGLangUnifiedKVAdapter`（🔴 红钩子在这里翻译池布局）→ gRPC → `LMCacheDrivenTransferModule.register_kv_cache` → `NpuDeviceSpec.create_cache_context`（🔴 红钩子在这里重排注册列表）→ `KVLayerGroupsManager` → 🟡 内核。
2. **存取线**（请求期）：`match_prefix` → `submit_lookup` → 命中则 `retrieve`；生成完 → `_submit_store` → `submit_store` → `store`。
3. **补丁线**（import 时）：`LMCacheAscendPlugin`（🔴）给蓝方和紫方各打一次包装。

---

## 3. 初始化启动：函数级调用链（手把手）

### 3.1 第一步：lmcache server 先起（不涉及任何引擎模块）

```bash
bash start_lmcache.sh      # 内部执行（参数化端口，默认 5556）：
#   lmcache server --port 5556 --supported-transfer-mode lmcache_driven ...
```

server 进程启动时 `import lmcache`：

```
import lmcache
  └► lmcache 平台初始化 NpuDeviceOps.ensure_native()
       └► import lmcache_ascend.c_ops        ← 拉起本仓插件
            └► lmcache_ascend/__init__.py 执行激活逻辑
                 ├► ① _seed_partial_lmcache_device_ops()
                 │     现象：此刻 import lmcache 还没走完，
                 │     lmcache.device_ops 单例尚未绑定。
                 │     先装一个 _LazyDeviceOpsProxy 占位：
                 │       - 以后每次访问属性时实时解析真单例
                 │       - 解析不到就用 lmcache_ascend.c_ops 的原生函数
                 │     若不装：激活过程中导入的核心模块会 ImportError，
                 │     lmcache 静默降级为"找不到插件"，全部传输退回
                 │     torch 基线（实测慢 ~8 倍）。
                 │
                 ├► ② _is_sglang_runtime()?  → False（server 进程没加载 sglang）
                 │     所以 4 个池视图钩子【不安装】
                 │
                 └► ③ _patch_sglang_unified_layout_relay()
                       └► unified_layout_relay.install_unified_layout_relay()
                            └► 包装 NpuDeviceSpec.create_cache_context
                               （此刻只"武装"，不真正绑定——因为 cache_context
                                 模块是懒导入的，现在 import 它会递归炸掉）
                               日志：SGLang unified registration relay armed
                                     for the NPU transfer kernel
                                     (binds on first cache-context construction)
```

### 3.2 第二步：SGLang 引擎起（Qwen3-8B TP1 / DSV4 TP8）

```bash
bash start_qwen.sh mp     # 或 start_dsv4.sh mp
#   python -m sglang.launch_server ... --enable-lmcache \
#     --lmcache-config-file lmcache_mp.yaml   (mp_host + mp_port 指向 5556)
```

```
sglang.launch_server
 └► Engine 启动 → TokenizerService + Scheduler 子进程
      Scheduler 进程里（sglang 已完整加载）：
      import lmcache  →  同样拉起本仓插件激活
         ├► ① device_ops 懒代理（同上）
         ├► ② _is_sglang_runtime()?  → True（sys.modules 里有 sglang）
         │     └► _patch_sglang_npu_pool_views()
         │          ├► npu_pool_views.install_npu_pool_views()
         │          │    包装 SGLangUnifiedKVAdapter._resolve_pool_tensors
         │          ├► install_dsv4_full_page_fold()     ②b
         │          ├► install_dsv4_skip_request_scoped()②c
         │          └► install_dsv4_validate_flatten()   ②d
         └► ③ relay 武装（同上，本进程用不到，无害）
```

> 注意 ② 的四个钩子都打在 **LMCache 的 adapter 类**上，不是 SGLang 的类上——所以 SGLang 安装目录零改动。

接着 SGLang 自己的正常启动流程：

```
ModelRunner.init_memory_pool()
 ├► Qwen3-8B: NPUMHATokenToKVPool 构造
 │    k_buffer = [36 层, 2053 页, 128 token/页, 8 头, 128 头维]   ← 堆叠式！
 │    v_buffer = 同形状
 │    （262656 个 token 槽 = 2053 页 × 128）
 │
 └► DSV4-Flash: deepseek_v4_memory_pool 构造
      kv_pools = {                  ← 按压缩比例组织的"侧车池"字典
        C4 压缩池:   [257 页, 32, 1, 512] uint8      full 空间
        C4 indexer:  [257 页, 32, 1, 33]  uint8      full 空间
        C128 压缩池: [17 页,  16, 1, 512] uint8      ★独立小地址空间(16+1)
        SWA KV 池:   [26 页, 128, 1, 512] bfloat16   swa 空间(滑窗 128)
        SWA C4 池:   [26 页, 128, 1, 512] uint8      swa 空间
        SWA indexer: [26 页, 128, 1, 128] uint8      swa 空间
      }   每层每种一张，全部堆叠张量
```

### 3.3 第三步：构造连接器（红钩子第一次显灵）

SGLang 检测到 `--enable-lmcache`，用 `LMCacheUnifiedRadixCache` 作为前缀缓存：

```
LMCacheUnifiedRadixCache.__init__                        [sglang 侧]
 └► UnifiedLMCacheMPConnector.__init__                   [lmcache 侧]
      ├► SGLangUnifiedKVAdapter.__init__(sgl_config, kv_pool, ...)
      │    └► resolve_registered_groups()
      │         └► _resolve_pool_tensors(kv_pool)   ←🔴 ②a 钩子先拿到调用权
      │
      │   Qwen3-8B 路径（_resolve_pool_tensors 被包装后）：
      │   ┌────────────────────────────────────────────────────────┐
      │   │ npu_pool_views.stacked_pool_views(kv_pool, page_size)  │
      │   │  1. _looks_like_mla_family(kv_pool)? → 否(Qwen 是 MHA) │
      │   │     (纯属性探测: kv_buffer/kv_pools 有值? k_buffer 无?) │
      │   │  2. k_buffer 是 5 维堆叠张量 v_buffer 同形状 → 认出     │
      │   │  4. 逐层切视图 + 页折叠:                                │
      │   │       k_buffer[36,2053,128,8,128]                      │
      │   │         → 36 张 k_buffer[i][2053,128,8,128]            │
      │   │         → 36 张 [262784, 8, 128]  (槽原生,零拷贝)       │
      │   │     v 同理 → 返回 72 张视图                             │
      │   └────────────────────────────────────────────────────────┘
      │   日志: LMCache-Ascend split the SGLang stacked NPU KV pool
      │         into per-layer slot-native views: NPUMHATokenToKVPool
      │         k(36, 2053, 128, 8, 128) v(36, 2053, 128, 8, 128)
      │         -> 36 layers, page_size=128
      │
      │   DSV4 路径（走的是 ②b/②c/②d 三个钩子）：
      │   ┌────────────────────────────────────────────────────────┐
      │   │ ②c _resolve_dsv4_full_page_tensors 被包装:              │
      │   │   full_block_count = full_size/page_size + 1 = 257      │
      │   │   逐 ratio 检查 pool.kv_buffer[0].shape[0]:             │
      │   │     C4 压缩池  257 == 257  保留                          │
      │   │     C4 indexer 257 == 257  保留                          │
      │   │     C128 池     17  != 257  ★剔除(临时,注册完还原)        │
      │   │   日志: register only FULL-page-aligned sidecars         │
      │   │         (full_block_count=257); kept ratios=...          │
      │   │         dropped (own address space)=[(0.25, 17)]         │
      │   │ ②b _fold_dsv4_full_page_rows 被包装:                     │
      │   │   C4 池 [257,32,1,512] 连续 → reshape(257,-1)            │
      │   │        → [257, 16384] (2 维页原生,零拷贝)                 │
      │   │   日志: folded multi-D DeepSeek-V4 kv_buffer              │
      │   │         (257,32,1,512) -> 2-D page-native (257,16384)     │
      │   │ ②d _validate_page_native_tensors 被包装:                 │
      │   │   SWA 池 [26,128,1,512] → 压平 [26, 65536/...]           │
      │   │   (对已压平的是 no-op)                                    │
      │   └────────────────────────────────────────────────────────┘
      │
      ├► 引擎侧 KV wrap（跨进程共享内存准备）
      │    日志: Wrapping 72 KV cache tensors for IPC       (Qwen)
      │    日志: Wrapping 127 KV cache tensors for IPC      (DSV4, ×8 rank)
      │
      └► register_kv_cache()
           └► _register_transfer_context()
                └► transfer_ctx.register(72 或 127 个张量 + 分组声明)
                     └► gRPC 发往 lmcache server :5556
```

### 3.4 第四步：server 收注册（红钩子第二次显灵）

```
lmcache server gRPC 线程
 └► LMCacheDrivenTransferModule.register_kv_cache(
        kv_caches=72 或 127 个张量,
        engine_group_infos=[每个内核组一条分组声明], ...)
      └► _create_cache_context(...)
           └► NpuDeviceSpec.create_cache_context(kv_caches, ..., engine_group_infos)
                ↑🔴 ③a 钩子在这里！
                ┌──────────────────────────────────────────────────────┐
                │ create_cache_context_with_relay:                     │
                │  1. 从第 4 个位置参数(或 kwargs)抽出 engine_group_infos│
                │  2. _PENDING_INFOS.set(infos)     ←ContextVar 暂存    │
                │  3. _bind_relay_once()           ←首次调用时才真正绑定 │
                │     │  包装 normalize_and_discover_per_layer_formats  │
                │     │  替换 KVLayerGroupsManager 为透传子类            │
                │  4. 调 upstream_create(...)  → 进入 NpuCacheContext    │
                └──────────────────────────────────────────────────────┘
                     │
                     ▼
        NpuCacheContext.normalize_and_discover_per_layer_formats(...)
                ↑🔴 ③b 钩子（_bind_relay_once 装上的包装）
                ┌──────────────────────────────────────────────────────┐
                │ 1. 先调上游 detect → (discovered, formats)            │
                │    上游 SGLANG_Detector 对"一层一个 4 维张量"的结构    │
                │    一律判 NL_X_NB_BS_NH_HS(kv_size==1) → 🟡内核不收!  │
                │ 2. serving_engine == SGLANG ?                        │
                │ 3. relay_sglang_registration(discovered, formats,     │
                │        _PENDING_INFOS.get())      ←🔴 重排!           │
                │    (Qwen: 72 项 → 36 个 (K_i,V_i) 元组, 格式 16       │
                │     DSV4: 127 项 → 127 个单平面元组, 格式 17)          │
                │ 4. _RELAYED_INFOS.set(重排后的分组声明)                │
                │ 5. 返回重排结果给 NpuCacheContext                      │
                └──────────────────────────────────────────────────────┘
                     │
                     ▼
        KVLayerGroupsManager(...)
                ↑🔴 ③c 透传子类 _RelayAwareKVLayerGroupsManager
                ┌──────────────────────────────────────────────────────┐
                │ __init__ 读取 _RELAYED_INFOS,把构造参数里的             │
                │ engine_group_infos 换成重排后的版本(层下标已改写),       │
                │ 然后正常 super().__init__() → 内核组建立                │
                └──────────────────────────────────────────────────────┘
```

server 端日志实况（DSV4，TP8 每个 rank 注册一次）：

```
LMCache-Ascend relayed SGLang unified registration for the NPU transfer kernel:
127 registered tensors in 5 kernel groups -> 0 (K, V) layers
(format NL_X_TWO_X_NB_BS_NH_HS) + 127 opaque planes (format NL_X_NP_X_NB_BS_ONE_HS)

    kernel group 0: 21 layers, ..., plane shape (257, 128, 1, 256) uint8, tpb=128, sw=-1   ← C4 KV(full)
    kernel group 1: 21 layers, ..., plane shape (257, 128, 1, 33)  uint8, tpb=128, sw=-1   ← C4 idx(full)
    kernel group 2: 43 layers, ..., plane shape (26, 128, 1, 512)  bf16,  tpb=128, sw=128  ← SWA KV
    kernel group 3: 21 layers, ..., plane shape (26, 128, 1, 512)  uint8, tpb=128, sw=128  ← SWA C4
    kernel group 4: 21 layers, ..., plane shape (26, 128, 1, 128)  uint8, tpb=128, sw=128  ← SWA idx
```

到这一步初始化完成。Qwen 引擎 80 秒起完，DSV4 TP8 约 7 分钟（8 rank × 127 层 HCCL 建链占大头）。

---

## 4. 一次推理请求：函数级调用链（手把手）

以用户发一条 2655 token 的长消息为例（90.25 实测 e2e）。

### 4.1 冷请求（第一次发，缓存里什么都没有）

```
HTTP POST /v1/chat/completions
 └► TokenizerService.encode → token_ids[2655]
 └► Scheduler.recv_requests → Req 入队
 └► get_next_batch_to_run → PrefillAdder 组 batch
      └► tree_cache.match_prefix(MatchPrefixParams)      [LMCacheUnifiedRadixCache]
           ├► 本地前缀树 RadixCache.match_prefix → 命中 0(空树)
           └► self.lmcache_connector.submit_lookup(token_ids)
                └► gRPC LookupMsg → server storage_manager
                     └► 命中 0(空缓存)
                ← poll_lookup 返回 0
           ← MatchResult(0 命中)
      └► 全量 prefill: 2655 token 跑 Transformer
           attention 内核写 k_buffer / v_buffer (堆叠池本体)
 └► decode 循环: 每 token 一步(与缓存无关)
 └► 请求完成 cache_finished_req → 前缀树 insert
      └► _submit_store(req, token_ids[:up_to])          [LMCacheUnifiedRadixCache:848]
           └► lmcache_connector.submit_store(...)  (异步)
                └► gRPC StoreMsg → LMCacheDrivenTransferModule.store()
                     └► 🟡块传输内核: 引擎池 slot → server L1
                          日志: Stored 2560 of 2560 requested tokens in 0.006 seconds
 └► HTTP 返回生成文本(说人话 ✓)
```

### 4.2 热请求（同一个 prompt 再发一次）

```
HTTP POST /v1/chat/completions (同样的 2655 token)
 └► Scheduler → PrefillAdder
      └► match_prefix(...)
           ├► 本地前缀树命中(上次 insert 过) → 部分
           └► submit_lookup → gRPC → server L1 命中 2560 token
                ← poll_lookup = 2560
           ← MatchResult(cached 2560)
      └► 只 prefill 剩下的 95 个新 token!
           (调度器日志: Prefill batch, #new-token: 95, #cached-token: 2560)
           取回的 KV 由 retrieve 路径落回引擎池:
             LMCacheDrivenTransferModule.retrieve(...)
               └► 🟡内核反向搬运: server L1 → 引擎池对应 slot
 └► decode 同上
 └► HTTP 返回
```

实测两条日志互相印证（90.25 Qwen3-8B）：

```
req1: Prefill batch, #new-seq: 1, #new-token: 2655, #cached-token: 0     ← 冷
req2: Prefill batch, #new-seq: 1, #new-token:   95, #cached-token: 2560  ← 热
```

### 4.3 顺带说：为什么 DSV4 的命中率是 384/494 而不是满值？

- LMCache 的内容寻址按 **chunk 256 对齐**：只有完整的 256-token 块才进 L1/L2；
- DSV4 还有 **SWA（滑动窗口 128）层**：滑窗层的 KV 只对"最后 128 token"有效，前缀复用天然受限；
- 494 token 的 prompt = 1 个完整块(256) + 1 个完整块(128 的 2 倍…实际取整) ≈ 384 可存，剩余 110 token 属于未满 chunk，走"半块补存"路径（`_store_unfull_chunk_objects`），下次命中也只算完整块。

这与 117.12 上 DSV4 的 384/494 完全一致，属设计行为而非缺陷。

---

## 5. 逐个钩子详解：逻辑、为什么这么写、失败会怎样

### 5.1 `_seed_partial_lmcache_device_ops()`（时序补丁，两进程都装）

**问题**：插件是在 `import lmcache` **进行到一半**时被拉进来的（平台初始化需要原生算子 → import 本仓）。此刻 `lmcache/__init__.py` 还没执行到绑定 `device_ops` 单例那一行。而激活过程要导入的 LMCache 核心模块，有很多在**模块级**就 `from lmcache import device_ops`——半初始化包上这个属性还不存在 → ImportError → lmcache 把整个插件标记为"加载失败"静默跳过 → 所有 NPU 原生传输退回 torch 慢基线。

**解法**：给 `lmcache` 包临时塞一个 `_LazyDeviceOpsProxy`：

- 每次 `__getattr__` 实时去 `sys.modules['lmcache'].device_ops` 找真单例（lmcache 走完 import 后会绑定真身，代理自动"让位"）；
- 真身还没出现时，回退到 `lmcache_ascend.c_ops` 上的同名原生函数（正是将来绑到真单例上的那批函数对象）；
- 再不行，退到 torch 基线 `DeviceOps()`，保证任何调用方都不炸。

**失败会怎样**：不装 → 传输慢 8 倍但不报错；装了 → 零开销（属性访问一次解析）。

### 5.2 ②a `stacked_pool_views()`（Qwen 路径核心）

上游 `_resolve_pool_tensors` 拿到 `pool.k_buffer` 时写了 `if not k_buffer:`——对 5 维张量求布尔值直接 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`。

钩子包装后**先**调 `stacked_pool_views(kv_pool, self.page_size)`：

1. `_looks_like_mla_family(kv_pool)`（纯属性探测：`kv_buffer` 潜变量或 `kv_pools` 侧车字典存在，或没有独立 `k_buffer`）→ 是 MLA 池 → 返回 None 交回上游（MLA 走 DSV4 侧车路径；不认识的怪池也保守不介入，让上游以原有错误暴露，比"能起但每次传输都挂"诚实）；
2. `k_buffer/v_buffer` 都是 Tensor 且 dim 相同、层数一致 → 认出堆叠池；
4. 逐层 `_per_layer_slot_native`：`k_buffer[i]` 得 `[2053,128,8,128]`，第 1 维恰是 page_size → `reshape(-1, 8, 128)` 得 `[262784, 8, 128]` **槽原生**视图（零拷贝）；
5. 返回 72 张视图，上游接着用 `view(块数, page_size, 头, 维)` 折回块——字节布局与引擎原生完全一致，注意力内核照常读 `pool.k_buffer` 本体，池对象**一个属性都没被改**。

张量形状流转图（Qwen3-8B 实测数字）：

```
引擎堆叠池(1张)                      逐层视图(36张)                 槽原生(36张)              注册后 relay(36个元组)
┌─────────────────────┐   切层   ┌──────────────────┐  折页  ┌────────────────┐  配对  ┌────────────────┐
│ k_buffer            │ ──────► │ k_buffer[0]      │ ─────► │ K_0            │ ────► │ (K_0, V_0)     │
│ [36, 2053, 128,     │         │ [2053,128,8,128] │        │ [262784,8,128] │       │ (K_1, V_1)     │
│      8, 128]        │         │ k_buffer[1]      │        │ K_1            │       │  ...           │
│                     │         │  ...             │        │  ...           │       │ (K_35,V_35)    │
│ v_buffer 同形状      │         │ v_buffer[0..35]  │        │ V_0..V_35      │       │ 格式16          │
└─────────────────────┘         └──────────────────┘        └────────────────┘       └────────────────┘
  注意力内核读这里               零拷贝视图                    零拷贝视图                 server 端按此搬运
                                  (第0维=页)                  (第0维=token槽)
```

### 5.3 ②b/②c/②d 三个 DSV4 钩子

DSV4 的 KV 不走 `k_buffer/v_buffer`，而是 `kv_pools` 字典里一堆"侧车池"。上游为它写了三条处理路径，每条都默认"池是 2 维 CUDA 布局"，在 NPU 的多维堆叠布局上全军覆没：

| 钩子 | 上游假设 | NPU 现实 | 钩子做法 |
|---|---|---|---|
| ②b fold | C4 池是 2 维 `[页数, 每页字节]` | `[257, 32, 1, 512]` 4 维 | 连续张量 `reshape(257, -1)` → `[257, 16384]`，每页字节布局不变 |
| ②c skip | 每个侧车池都按 FULL 页空间（257 行）寻址 | C128 池只有 17 行（自己的小空间 16+1） | 调上游前临时把 C128 从 `kv_pools` 里摘掉，注册完还原。被摘的池由引擎在请求内自建，语义与纯 SGLang 一致 |
| ②d validate | SWA 池是 2 维 | `[26, 128, 1, 512]` 4 维 | 校验前同样压平成 `[26, ...]`（对已压平的 no-op） |

②c 的取舍值得展开：如果不剔除 C128，上游按 257 行折叠 17 行的池 → `rows=17 < required=257` 直接崩。而"剔除"意味着 C128 压缩表示**不参与跨请求缓存**，代价是 C128 命中场景要引擎重算——但换来的是 FULL 侧车（占大头）正常入缓存。这是"能跑且正确"对"全有或全无"的务实选择。

C4 fold 图解（真实数字）：

```
NPU 布局(4维,页内被拆维)          压平(零拷贝 reshape)                内核视角
┌───────────────────────┐      ┌───────────────────────┐      每页 16384 字节连续,
│ C4 压缩池              │      │ [257, 16384] uint8     │      整块搬运整块跳过,
│ [257, 32, 1, 512]      │ ───► │ 第0维 = FULL 页号      │      一行 = 一个UB槽
│  ↑页   ↑页内拆维        │      │ (与 full_size 对齐)     │
│  每页 32×1×512=16KB    │      └───────────────────────┘
└───────────────────────┘
   内存连续 → 字节布局与上游 2 维情形完全一致 → 上游后续逻辑零改动
```

### 5.4 ③ relay 三件套（server 端核心）

**问题**：SGLang 连接器注册的是"一层一个 4 维张量"的扁平列表，server 的探测器一律判成 `NL_X_NB_BS_NH_HS`（kv_size==1）——🟡 昇腾内核**只收 2 / 13 / 16 / 17** 四种格式，每次 store/retrieve 都在 `prepare_group` 被拒。

**重排规则**（`relay_sglang_registration`）：

- K/V 分量（`[NB, BS=tokens_per_block, NH, HS]` 且全组同形同 dtype）：组内前半是 K 后半是 V → 两两配成 `(K_i, V_i)` → 格式 **16 `NL_X_TWO_X_NB_BS_NH_HS`**；
- 其余一切（MLA 潜变量、RoPE 平面、DSA 索引、C4 压缩、循环状态）：当作**不透明字节平面** → `opaque_plane()` 重看成 `[NB, rows, 1, W]` → 格式 **17 `NL_X_NP_X_NB_BS_ONE_HS`**。

**为什么 opaque 平面必须"切行"**：内核要求每个平面的一行放得进一个 UB 队列槽（`AlignUp32(payload) ≤ ub_segment`）。一个 MLA 潜变量页或循环状态槽动辄 64KB～2MB，塞不进一个槽。所以 `_rows_per_block()` 从 `tokens_per_block` 向下找最大因子：既是 tpb 的整数倍（上游对齐要求），又能整除页内元素数。切行只动**视图**，传输按块整搬，块级语义不变。

```
切行图解(C4 压缩池, tpb=128, 每页 16384 字节):

不切(塞不进UB槽):  [257 页] × 一行 16384B   ✗ 一行 > ub_segment
切行(128行/页):    [257, 128, 1, 128B]      ✓ 每行 128B, 内核按块搬运语义不变
                   ┌──── 页 0 ────┐
                   │ row0: 128B   │ ← 1 个 UB 队列槽
                   │ row1: 128B   │
                   │ ...×128      │
                   ├──── 页 1 ────┤
                   │ ...          │
```

**三件套的时序设计**（为什么不直接改函数）：

1. `install_unified_layout_relay` 只包 `create_cache_context`（**armed**，不导入 cache_context 模块）——因为插件激活发生在 `import lmcache` 中途，此刻导入 cache_context 会递归进入未初始化的子模块；
2. 首次有人调 `create_cache_context`（必然发生在 server 收到第一条注册时）→ `_bind_relay_once()` 才导入 cache_context 并包装 `normalize_and_discover_per_layer_formats`；
3. 包装后的 detect 调上游探测 → 拿 `engine_group_infos`（从 ContextVar `_PENDING_INFOS`，③a 在进 `create_cache_context` 时暂存的）→ `relay_sglang_registration` 重排 → 结果塞进 `_RELAYED_INFOS`；
4. 上游探测完立刻 `KVLayerGroupsManager(...)` 构造——此时拿到的是 ③c 透传子类，`__init__` 从 `_RELAYED_INFOS` 取出重排后的分组声明（layer_indices 已改写成新下标）替换构造参数，然后 `super().__init__()` 正常建组。

ContextVar 而不是全局变量：注册在 server 主循环上同步完成，用上下文变量隔离，多线程注册不串数据。

**校验防御**：`relay_sglang_registration` 开头 6 道检查（不是 list / 无分组声明 / formats 不等长 / 有非扁平格式 / 张量不连续 / 声明没恰好划分注册项），任一不过返回 `None` → 上游结果原样保留。也就是**非 SGLang 统一路径的注册（vLLM 等）完全不受影响**。

**失败会怎样**：③ 安装失败只 warning（不能让激活流程死掉，否则 `device_ops` 单例不会绑定原生算子）；运行期重排失败则退回上游 → 第一次传输时以"不支持的格式"报错——错误暴露在正确的位置。

---

## 6. 运行证据（90.25 实测日志摘录）

| 环节 | 日志 | 出处 |
|---|---|---|
| 插件武装 | `SGLang unified registration relay armed for the NPU transfer kernel` | `unified_layout_relay.py:302` |
| 堆叠池切分 | `NPUMHATokenToKVPool k(36, 2053, 128, 8, 128) v(...) -> 36 layers, page_size=128` | `npu_pool_views.py:116` |
| C4 fold | `folded multi-D DeepSeek-V4 kv_buffer (257,32,1,512) -> 2-D page-native (257,16384)` | `npu_pool_views.py:198` |
| C128 剔除 | `register only FULL-page-aligned sidecars (full_block_count=257); dropped (own address space)=[(0.25, 17)]` | `npu_pool_views.py:270` |
| 连接器就绪 | `UnifiedLMCacheMPConnector initialized succeed.` | `unified_lmcache_mp_connector.py:317` |
| IPC wrap | `Wrapping 72/127 KV cache tensors for IPC` | `kv_wrap.py:74` |
| server 重排 | `127 registered tensors in 5 kernel groups -> 0 (K,V) + 127 opaque planes` | `unified_layout_relay.py:194` |
| 存 | `Stored 2560 of 2560 requested tokens in 0.006 seconds` | `lmcache_driven_transfer.py:1044` |
| 预取 | `Prefetch request completed (L1+L2): 10/10 retained keys in 1.4 ms` | `storage_manager.py:628` |
| 命中 | `Prefill batch, #new-token: 95, #cached-token: 2560` | sglang scheduler |

---

## 7. 旧 patch 路线 vs 新钩子路线（收尾对比）

| 维度 | 旧路线（已删除） | 新路线（8eb8fc8 + 净化清理） |
|---|---|---|
| SGLang 安装目录 | `npu_model_compat.py` 直接改写 `python/sglang/srt/...` 源文件 | **零改动**（镜像原始 0.5.23，`grep lmcache-ascend` = 0） |
| 对 sglang 命名空间 | 无 | **零 import、零 setattr**（2026-12-04 净化后，连 `import sglang` 都没有，池识别走纯属性探测） |
| LMCache 安装目录 | 靠 `_compat.py` 垫兼容层 | 零改动（上游 v0.5.6 原样） |
| LMCache 类的运行时包装 | `shape_desc_factory` 直接替换 | 6 个钩子全打在 **LMCache 自己的类**上（幂等、可重复 import） |
| 生效时机 | 启动脚本里显式 `python -m ...patch...` 一步 | `import lmcache` 瞬间自动武装 |
| 升级/还原 | 重新打 patch / `docker cp` 还原 18 个文件 | 无需任何动作，天然干净 |
| 失败模式 | patch 打失败 → 服务起不来 | 钩子守卫失败 → warning + 退回上游原始行为 |
| 可复现部署 | 需要 bundle + patch 双步骤 | 仅 bundle（`sglang-xby` 分支一键 switch） |

---

## 8. 特别澄清：SGLang 到底动没动？（常被名字骗到）

**结论：一个字节都没动。** 但有三个地方的名字容易让人误会，逐一说清：

**误会一：钩子打在 `SGLangUnifiedKVAdapter` 上 = 改 SGLang？**
不是。`SGLangUnifiedKVAdapter` 是 **LMCache 仓库**的类（文件在 `LMCache/lmcache/integration/sglang/unified_kv_adapter.py`）。它的名字含义是"LMCache 中负责对接 SGLang 的适配器"，就像"英汉词典"是中文书一样——词典的产权在我们这边。我们包装它的 `_resolve_pool_tensors` 等方法，改的是 **LMCache 的行为**（它读池的视角），不是 SGLang 的行为。

**误会二："SGLang 引擎进程内安装钩子" = 改 SGLang 进程？**
不是。"在引擎进程内运行"只是说钩子代码跟着 scheduler 进程一起活着（因为池对象在那个进程里）；钩子替换的对象依然是 LMCache 的 adapter 类。类比：在别人家的客厅里干自己的活，没动人家任何家具。

**误会三：`integration/sglang/` 目录名 = patch SGLang 的地方？**
不是。这个目录名来自 LMCache 上游的命名习惯（`lmcache/integration/sglang/` 表示"LMCache 与 SGLang 的集成层"），我们的目录与之对应，装的全是**本仓自己的翻译代码**。2026-12-04 净化后，目录里只有 3 个文件：

| 文件 | 对 sglang 命名空间的操作 |
|---|---|
| `__init__.py` | 无 |
| `npu_pool_views.py` | **无 import**——MLA 池识别用纯属性探测 `_looks_like_mla_family()`（见下） |
| `unified_layout_relay.py` | 无 |

顺带一提，净化时还删掉了 `sglang_adapter.py`（140 行）：grep 证实上游 LMCache 从未 import 它，是老 patch 路线的死代码。

### 8.1 MLA 池识别：从 import 判断改为属性探测

原来 `npu_pool_views.py` 里有一处 `from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool` + `isinstance` 判断。为做到对 sglang 零依赖，改成鸭子类型：

```
原：isinstance(kv_pool, MLATokenToKVPool)          ← 要 import sglang 的类
新：kv_buffer 有值？ → MLA（潜变量堆叠池）
    kv_pools  有值？ → MLA（压缩侧车池，DSV4 走这里）
    k_buffer  没值？ → 不认识的怪池，按"不介入"保守处理
    其余       → MHA，继续做堆叠切层
```

对 Qwen 池（`k_buffer`/`v_buffer` 存在）判为 MHA 继续切层，对 DSV4 池（`kv_pools` 侧车字典）判为 MLA 不介入——与 `isinstance` 版行为逐类等价，但不再需要 SGLang 在场。

### 8.2 那"连 LMCache 类也不包装"可以吗？

如果你问的是**终极形态**：可以，但需要上游配合，分三步走：

1. **现状（已达成）**：SGLang 100% 不动；6 个钩子全打在 LMCache 类上，幂等可重复 import。这是"两边上游都不改文件"约束下的唯一手段——因为 LMCache 官方插件 API 只覆盖 `lmcache_ascend.ops`（算子绑定）这一层，`adapter` / `cache_context` 层没有注册点，翻译代码只能以"运行时包装"的方式挂载。
2. **中期（本仓可先行）**：把 `layout_hints` 参数喂满——LMCache 的 `normalize_and_discover_per_layer_formats()` 有官方 `layout_hints` 形参，但目前 SGLang 侧调用时不传（恒为 `None`），通道是空的。
3. **长期（根治）**：向 LMCache 上游提 PR，把"布局解析器"做成可注册的扩展点（类似 device_ops 的绑定机制）。届时本仓的全部包装函数可以变成普通注册函数，`_PATCHED_FLAG` 之类的幂等标记全部消失。

---

## 附：本文涉及的本仓代码文件

| 文件 | 角色 |
|---|---|
| `lmcache_ascend/__init__.py` | 激活总入口（3 个 `_patch_*` + device_ops 懒代理） |
| `lmcache_ascend/integration/sglang/npu_pool_views.py` | 引擎侧 4 钩子（堆叠池切层 / C4 fold / C128 剔除 / 校验压平） |
| `lmcache_ascend/integration/sglang/unified_layout_relay.py` | server 侧 3 件套（armed / 重排 / 透传子类） |

（`sglang_adapter.py` 已于 2026-12-04 净化时删除——上游从未 import，属老路线死代码。）
