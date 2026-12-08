# 无 patch 版双链路对照：代码修改详解 + 函数级调用链 + 手动验证指南

> 适用版本：**`d8defde [Pure-hook] Adapt DeepSeek-V4-Flash & Qwen3-8B on Ascend with zero SGLang touch`**
> 适用机器：115.120.90.25（8×昇腾 910B4）
> 本文回答四件事：①最新代码改了哪些文件哪些逻辑；②单 SGLang 一次推理的函数级调用链；③SGLang + LMCache MP Mode 的函数级调用链；④手把手手动验证 + 高并发前缀复用 benchmark。

---

## 0. 最新代码是哪个，和之前的版本有什么区别

| 版本 | 思路 | 状态 |
|---|---|---|
| compat 版（117.12 机器） | 钩子 + 兼容层双轨，需同步 compat | 已淘汰 |
| 8eb8fc8 | 钩子版，但 `npu_pool_views.py` 里还残留 `sglang_adapter.py`（140 行，通过 duck-typing 调试期间写的辅助适配层） | 上一版 |
| **d8defde（本文）** | **删除 sglang_adapter.py；isinstance 判断全部改为纯 duck-typing；六钩子只打在 LMCache 自己的类上，零 `import sglang`，零 setattr SGLang 对象** | **当前最新** |

三条硬约束（均已用 grep 验证）：

1. `lmcache_ascend/` 目录下 **没有任何一行 `import sglang`**；
2. **没有任何代码 setattr 到 SGLang 的对象/函数上**（钩子全部包装 LMCache 自己的 `_resolve_pool_tensors`、`create_cache_context` 等）；
3. **不需要 compat 版本同步**——本仓装进 90.25 的 `site-packages` 即生效，SGLang/LMCache 安装目录零改动。

验证命令（在 90.25 上）：

```bash
cd /mnt/sdb/xby/LMCache-Ascend
git log --oneline -3          # 应看到 d8defde 在最上
grep -rn "import sglang" lmcache_ascend/        # 应为空
grep -rn "lmcache_ascend" /sgl-workspace/sglang/ # 应为空（零 patch 铁证）
```

本仓在机器上的部署位置：`/mnt/sdb/xby/LMCache-Ascend`（`pip install -e .` 装进环境后 `import lmcache_ascend` 自动被 LMCache 插件机制拉起）。

---

## 1. 代码修改详解：改了哪些部分，每一部分改了什么逻辑

整个仓库的运行时代码只有 3 个 Python 文件（其余是 C++ 内核、编译产物和文档）。修改全部集中在 `lmcache_ascend/`：

### 1.1 `lmcache_ascend/__init__.py`（219 行）——激活编排

**修改逻辑**：SGLang 进程 A / lmcache server 进程 B 各自第一次 `import lmcache` 时，平台初始化会去 `import lmcache_ascend.c_ops`，本文件的激活逻辑决定"钩子装不装、装哪些"。

| 函数（行号） | 干什么 | 为什么必须改 |
|---|---|---|
| `_seed_partial_lmcache_device_ops():36` | 在 `import lmcache` **尚未走完**的时刻，给 `platforms` 层的 device_ops 单例先放一个 `_LazyDeviceOpsProxy` 占位 | 激活逻辑本身是被 `import lmcache` 触发的——此刻 `lmcache.device_ops` 单例还没绑定。不占位就 ImportError，插件静默失效，传输全退 torch 基线（实测慢 ~8 倍）且**无任何报错**。代理懒转发到真正的 `c_ops`。 |
| `_patch_logical_block_size():101` | 对齐 LMCache `CHUNK_SIZE` 与 SGLang `page_size` | vLLM 专用路径，SGLang 场景幂等跳过（保留是为了同一份代码服务两个引擎） |
| `_patch_sglang_unified_layout_relay():114` | server 侧 relay 武装入口 | 详见 1.3。进程 B 装的就是它 |
| `_patch_sglang_npu_pool_views():137` | 引擎侧 4 钩子武装入口 | 详见 1.2。进程 A 装的是它 |
| `_patch_glm53_ascend_kda_backend():163` | GLM-5.3 KDA 后端修正 | GLM 系列专用，Qwen/DSV4 不触发 |
| 激活主流程 `activate()` | `LMCACHE_ASCEND_PATCHED` 幂等标记 → 先 seed device_ops → `_is_sglang_runtime()`（查 `sys.modules` 有没有 sglang，**不 import**）→ 引擎侧/relay 按检测结果武装 | 检测用 `sys.modules` 而非 `import sglang`，是"零 import"约束的实现方式 |

### 1.2 `lmcache_ascend/integration/sglang/npu_pool_views.py`（320 行）——引擎侧 4 钩子

**问题根源**：SGLang 在昇腾上的 KV 池是 5 维堆叠张量，上游 LMCache 的 `SGLangUnifiedKVAdapter._resolve_pool_tensors()` 只认"逐层 list[Tensor] / 2-D 连续平面"，两边的形状语言对不上：

- Qwen3-8B：`k_buffer[36, 2053, 128, 8, 128]`（36 层全堆在一个张量里，2053 页 × 128 token/页）
- DSV4-Flash：`kv_pools = {C4 KV (257,32,1,512)u8, C4 idx (257,32,1,33), C128 (17,16,1,512), SWA KV (26,128,1,512)bf16, …}`（不是标准 KV 池，是 MLA 吸收态侧车平面）

**修改逻辑**：包装（monkey-patch）**LMCache 自己的** `SGLangUnifiedKVAdapter._resolve_pool_tensors`，在它看到原始池之前先把池翻译成它能懂的形态。包装全部带 `_lmcache_ascend_*` 幂等标记，失败自动回落上游原始行为。

| 钩子（安装行号 → 实现行号） | 改了什么逻辑 |
|---|---|
| `install_npu_pool_views():108` → `_per_layer_slot_native():43`、`_looks_like_mla_family():62`、`stacked_pool_views():77`，包装 `_resolve_pool_tensors():118` | **入口总钩子**。duck-typing 判断池家族：`kv_buffer`/`kv_pools` 任一有值 → MLA 家族；`k_buffer` 有值 → MHA（Qwen）。MHA 路径：`[36,2053,128,8,128]` → `reshape(36, 262784*8*128 之外的中间视图)` → 36 张 `[262784, 8, 128]` 零拷贝视图（K、V 各 36，共 72 张）。日志打印 `split the SGLang stacked NPU KV pool` |
| `install_dsv4_full_page_fold():143` → `_fold_dsv4_full_page_rows():164` | 把 DSV4 侧车平面 `(257,32,1,512)` 压平成 2-D `(257, 16384)`——上游和块内核都按 2-D 连续平面收张量 |
| `install_dsv4_skip_request_scoped():200` → `_resolve_dsv4_full_page_tensors():225` | 满页块（`full_block_count=257`）的平面里临时剔除行数不一致的成员（C128 是 17 ≠ 257），`try/finally` 里替换 `kv_pools` → 调上游 → 还原。被剔除的请求级平面（17 行那批）靠 SGLang 请求内自重建，不走跨进程缓存 |
| `install_dsv4_validate_flatten():278` → `_validate_page_native_tensors():303` | SWA 平面 `(26,128,1,512)` 同法压平，并校验 dtype/行数与内核组声明一致，不一致就拒收并回落 |

**关键设计**：isinstance 判断在 `d8defde` 中全部换成 duck-typing（`getattr(pool, "k_buffer", None)`），这就是删除 `sglang_adapter.py` 的前提——不再需要 import 任何 SGLang 类型。

### 1.3 `lmcache_ascend/integration/sglang/unified_layout_relay.py`（305 行）——server 侧 relay

**问题根源**：lmcache server 进程 B 收到引擎注册的张量列表后，`NpuCacheContext.normalize_and_discover_per_layer_formats` 会用**维度猜格式**：看到 K/V 成对平面会误判成 `NL_X_NB_BS_NH_HS`（kv_size=1 的格式 1），而昇腾块内核只收格式 2/13/16/17——格式 1 直接被内核拒收，`register_kv_cache` 失败。

**修改逻辑**：包装 **LMCache 自己的** `NpuDeviceSpec.create_cache_context`，在格式推断前把"引擎侧真实的层语义"塞进去，纠正推断结果：

| 函数（行号） | 干什么 |
|---|---|
| `_rows_per_block():72`、`_is_kv_component():104`、`opaque_plane():85` | 工具：从平面命名判断块行数、是不是 K/V 成员、是不是不透明平面（MLA 吸收态/DSA/状态） |
| `relay_sglang_registration():122` | **重排核心**：把引擎传来的平面列表重组成内核能收的形态——K_i/V_i 配对成元组 → 格式 16（`NL_X_TWO_X_NB_BS_NH_HS`）；MLA 平面/DSA/状态等不透明平面单独成组 → 格式 17（`NL_X_NP_X_NB_BS_ONE_HS`） |
| `_bind_relay_once():217` | 首次绑定时给 `_PENDING_INFOS`/`_RELAYED_INFOS` 装 ContextVar 交接器（gRPC 线程和构造线程上下文隔离，靠 ContextVar 传递引擎分组信息） |
| `_RelayAwareKVLayerGroupsManager:252` | `KVLayerGroupsManager` 的透传子类：构造时改用 relay 重排过的 `layer_indices` 分组声明 |
| `detect_with_relay():229` | 替换格式推断入口：优先用 relay 结果，无 relay 信息时回落上游推断 |
| `create_cache_context_with_relay():285` | 被包装后的 `create_cache_context`：① 抽出第 4 位置参数 `engine_group_infos`；② `_PENDING_INFOS.set()`；③ `_bind_relay_once()`；④ 调上游；⑤ `_RELAYED_INFOS` 交接 |
| `install_unified_layout_relay():270` | server 进程 import 时武装以上一切（幂等） |

### 1.4 修改前后行为对照（一句话版）

| 场景 | 上游原生（不装本仓） | 装上 d8defde 后 |
|---|---|---|
| Qwen 池解析 | `if not k_buffer:` 对 5 维张量求布尔 → 布尔歧义/形状错 | 72 张逐层零拷贝视图，正常注册 |
| DSV4 侧车解析 | 塞进 `k_buffer` 通道 → dtype/形状连环炸 | 满页平面压平成 2-D，127 张平面按 5 个内核组注册 |
| server 格式推断 | 误判格式 1 → 内核拒收 → 注册失败 | relay 重排成 16/17 → 注册成功 |
| 传输内核 | —（前面就挂了） | `multi_layer_block_kv_transfer` 整块搬运，Stored 0.005~0.006s |
| 失败模式 | 任何一环挂 → 服务起不来 | 钩子内部 try/except → 回落上游行为 + warning 日志（可观测） |

---

## 2. 链路一：单 SGLang（无 LMCache）一次推理的函数级调用链

![单 SGLang 函数级调用图](图_纯SGLang单引擎函数级调用图.png)

上图 ①~㉑ 个函数框覆盖了一次请求的完整生命周期。下面按框号串讲（对照图从上往下读）：

**启动初始化**（三个进程）：
- ① `sglang.launch_server` → `launch_engine()` fork 出 **Tokenizer 进程**（`TokenizerManager` + ZMQ）、**Detokenizer 进程**（`DetokenizerManager`）、**Scheduler 进程**（真正干活的核心，含 ModelRunner）
- ④ Scheduler 内 `ModelRunner.__init__` → 加载权重到 NPU、`init_memory_pool()` 建 KV 池（Qwen：`k_buffer[36,2053,128,8,128]`，262656 个 token 槽）、`init_cuda_graphs()`（昇腾上为静态图优化）、起 `FlashAttentionBackend`
- ⑦ `TokenizerService` 起好，`/health` 开始应答

**一次请求**（①→㉑，蓝实线主流程）：
1. ① `curl POST /v1/chat/completions`（流式）
2. ② FastAPI 收 → `v1_chat_completions()` → `handle_request()`：套 chat 模板 → `tokenizer.encode()` 得 2795 个 token id → `_send_one_request()` 经 ZMQ 发进 Scheduler 进程
3. ⑧ Scheduler `recv_requests()` 收到 `TokenizedGenerateReqInput` → `process_input_requests()` 建 `Req` 对象
4. ⑨ `get_new_batch_prefill()`：`PrefillAdder` 按预算凑批 → **`tree_cache.match_prefix()`**（这就是单 SGLang 唯一的缓存层：进程内 `RadixCache` 前缀树）→ 命中的 token 数直接从池里复用 KV，剩余部分进 prefill 批
5. ⑩ 若 `#cached-token: 0`（冷请求）→ 全量 2795 token 进 prefill
6. ⑫ `ModelRunner.forward_batch_generation()` → `forward_extend()`：构建 attn 后端批元数据（custom_mask 等）
7. ⑬ 36 层 `Qwen3DecoderLayer.forward()`：rms_norm → qkv_proj → attention → o_proj
8. ⑭ `FlashAttentionBackend.forward_extend()` → 昇腾 `torch_npu.npu_fusion_attention(q,k,v)`；attention 层的 `save_kv_cache_layer()` 把本批 K/V 写进池（`pool.set_kv_buffer(layer, loc, k, v)`）——**KV 一旦算出就永久躺在池里，等着被未来的前缀命中**
9. ⑮ `Sampler.forward()`（temp=0 走 greedy argmax）→ next_token_id 返给 Scheduler
10. ⑯⑰ decode 循环（灰点线）：`check_finished` → `run_batch`（下一步走 `forward_decode()`，每步 1 token）→ 直到 128 个输出 token
11. ⑲ FINISHED → `cache_finished_req()`：`radix_cache.insert(prefix, last_node, kv_indices)` 把这条请求的前缀**插进树**；被树保护的槽位不立刻还 `free_slots`
12. ⑳ Detokenizer 进程 `recv_msgs()` → `IncrementalDetokenizer.decode_streams()` 增量反解码
13. ㉑ Tokenizer 进程 `handle_loop()` 收流 → `_handle_batch_output()` → SSE chunk 逐 token 推给 curl

**热请求捷径**（橙虚线）：第 2 次同 prompt → ②同 encode → ⑨ `match_prefix` 这次树命中 2795 → `#new-token: 0`（或对齐后少量新 token）→ 直接进 decode 循环，**跳过整个 prefill**。

**三个天花板**（红框，这是引入 LMCache 的理由）：
- 树映射的前缀 KV **只在进程池里**：池满逐出 = 命中率归零；262656 槽对高并发长前缀场景很快不够
- **进程重启 = 树+池双清零**，一切从头算
- **多实例/多机没有共享通道**：实例 B 完全不知道实例 A 算过什么

---

## 3. 链路二：SGLang + LMCache MP Mode 的函数级调用链

![MP 模式函数级调用图](图_MP模式全链路函数级调用图.png)

上图是 8 泳道 × 4 阶段的矩阵：泳道=势力（①客户端 ②HTTP/Tokenizer ③Scheduler ④ModelRunner ⑤Connector ⑥钩子 ⑦server ⑧内核），列=阶段（0 初始化 / A 冷 / B 热 / C bench）。**与图 1 相同的函数只标注一次**，重点讲新增的 ⑤⑥⑦⑧ 四条泳道。

### 3.1 阶段 0：初始化武装（两条泳道各自走一遍）

1. **起 server**：执行 §4.2 的启动命令 → 进程 B 监听 gRPC `:5556`。B 的 `import lmcache` 同样触发 `import lmcache_ascend.c_ops` → 激活逻辑：`_seed_partial_lmcache_device_ops()` 占位 device_ops → `_is_sglang_runtime()` = False → **只装 relay**（`_patch_sglang_unified_layout_relay()` → `install_unified_layout_relay():270`）
2. **起引擎**：执行 §4.3 的启动命令（`:31001`）→ SGLang 加载 `LMCacheUnifiedRadixCache` 时 `import lmcache` → 激活逻辑：`_seed_partial_lmcache_device_ops()` → `_is_sglang_runtime()` = True（sys.modules 里有 sglang）→ `_patch_sglang_npu_pool_views():137` 装**引擎侧 4 钩子**
3. Scheduler 构造 `LMCacheUnifiedRadixCache`（代替原生 RadixCache）→ `UnifiedLMCacheMPConnector.__init__` → `SGLangUnifiedKVAdapter.__init__` → `resolve_registered_groups()` → 调 `_resolve_pool_tensors(kv_pool)`——**这个函数已经被钩子换掉**：
   - Qwen：`_looks_like_mla_family():62` 判定 MHA → `stacked_pool_views():77` 把 `[36,2053,128,8,128]` 切成 36+36 张 `[262784,8,128]` 零拷贝视图
   - DSV4：`_resolve_dsv4_full_page_tensors():225` 剔除 C128 → `_fold_dsv4_full_page_rows():164` 压平 → `_validate_page_native_tensors():303` 校验
4. `register_kv_cache()` → `_register_transfer_context()` → **gRPC 把 72/127 张张量 + 分组声明发给 server**（DSV4 TP8 时每个 rank 注册一次）
5. server gRPC 线程 `LMCacheDrivenTransferModule.register_kv_cache()` → `_create_cache_context()` → **`NpuDeviceSpec.create_cache_context` 也已被换掉** → `create_cache_context_with_relay():285`：抽位置参数 → `_PENDING_INFOS.set()` → `_bind_relay_once():217` → 调上游 `normalize_and_discover_per_layer_formats`，其中 `detect_with_relay():229` → `relay_sglang_registration():122` 把平面重排成**格式 16（K/V 元组）/ 17（不透明单平面）** → `KVLayerGroupsManager`（实为 `_RelayAwareKVLayerGroupsManager:252`）建内核组
6. ⑧ CANN 建链完成。**武装到此为止——此后所有请求，钩子一行代码都不再执行。**

### 3.2 阶段 A：冷请求（蓝实线）

1. ①② 与单 SGLang **逐函数相同**（HTTP 层不知道 LMCache 存在）
2. ③ `match_prefix` 是分岔点：`LMCacheUnifiedRadixCache.match_prefix` = 本地树（0）+ `connector.submit_lookup(ids)` → gRPC `LookupMsg` → server 查 L1 → 空 → `poll_lookup = 0`
3. ④ 全量 prefill 2795（同图 1 ⑫⑬⑭⑮）——**LMCache 永远不省第一发的计算**
4. 请求 FINISHED → `cache_finished_req` → `_submit_store`（radix:848）→ ⑤ `UnifiedLMCacheMPConnector.submit_store(req, token_ids)` → gRPC `StoreMsg`（**异步**，不挡 decode）→ 256 对齐后 2795 → 2560 进缓存
5. ⑦ server `LMCacheDrivenTransferModule.store()` → `token_database` 内容寻址查重 → L1 HBM 池写入。日志：`Stored 2560 of 2560 requested tokens in 0.006 seconds`
6. ⑧ `multi_layer_block_kv_transfer` 按 5/36 个内核组**整块搬运**

### 3.3 阶段 B：热请求（橙虚线）——LMCache 兑现价值的一发

1. ② 同 encode
2. ③ `submit_lookup` → server L1 内容寻址 → **命中 2560** → `poll_lookup = 2560` → `MatchResult(cached=2560)` → 引擎日志 `#new-token: 95, #cached-token: 2560`
3. ⑤ `retrieve()`：分配引擎池槽位 → gRPC `RetrieveMsg` → ⑧ 反向 `multi_layer_block_kv_transfer` 把 2560 token 的 KV **从 server L1 搬回引擎池**（算力 0，只花带宽）
4. ④ `forward_extend` 只 prefill 新 95 token；attention 把回填 KV 当历史（`full_kv_indices` 拼两段）
5. decode 照常 → TTFT 大幅下降

**和单 SGLang 的本质差异**：树命中只能用"本进程池里还活着的"KV；MP 模式下前缀 KV 变成**跨进程可搬运的数据资产**——重启进程 A、换实例、池逐出都不影响 L1 里的存量。

### 3.4 阶段 C：高并发 bench（绿粗线）——第 5 章的图形化预告

- 32 组 × 4 条 = 128 请求，`--request-rate inf` 瞬时全并发
- 每组共享 2048-token 系统前缀：组内第 1 条全量 prefill + store；第 2~4 条 lookup 命中 2048 只算尾巴
- 理想 prefill 总量 295,168 → 有 LMCache 98,304（**÷3**）
- 具体命令和判读标准见第 5 章

---

## 4. 手动验证手把手教程（90.25 机器）

### 4.0 全新环境准备 + 开工自检（全程零脚本，纯命令）

> 本章**不执行任何脚本**——没有 `start_*.sh`、没有 `env_common.sh`，所有环境变量都用 `export` 显式给出。唯一前提：有一个装好 CANN + SGLang + torch_npu 的容器（90.25 上就是 `sglang-test-xby`；全新环境用同类 Ascend SGLang 镜像 `docker run` 起一个即可）。
>
> **新环境按 A → B → C → D 顺序走一遍；老环境（代码已装好）直接跳到 D。**

#### A. 进容器 + 拷贝代码（新环境才做）

```bash
ssh root@115.120.90.25                       # ① 登录宿主机（其他机器换 IP）
docker exec -it sglang-test-xby bash         # ② 进容器（下文所有命令都在容器里执行）

# ③ 把插件代码弄进容器，二选一：
#   方式 1（容器网络通）：容器内直接 clone
git clone https://github.com/LMCache/LMCache-Ascend.git /workspace/src/LMCache-Ascend
#   方式 2（网络不通）：在宿主机另开终端，从本机拷贝（容器名按实际改）
#     docker cp /你的本机路径/LMCache-Ascend sglang-test-xby:/workspace/src/LMCache-Ascend

cd /workspace/src/LMCache-Ascend               # 90.25 老环境代码在 /mnt/sdb/xby/LMCache-Ascend
git log --oneline -1                           # ④ → 3b03287（或你的目标 commit）
git submodule update --init --recursive        # ⑤ 拉齐子模块（hcomm 等内核依赖）
```

#### B. pip 安装（新环境才做一次）

```bash
# ① 安装 LMCache 本体（容器里已装则跳过——下面第一条命令不报错就是已装）
python -c "import lmcache" 2>/dev/null || {
  git clone https://github.com/LMCache/LMCache.git /workspace/src/LMCache
  cd /workspace/src/LMCache && git checkout v0.5.6 && git submodule update --init --recursive
  python -m pip install --no-build-isolation -e .
}

# ② 安装 LMCache-Ascend 插件（要编译 C++ 内核，CPATH 必须指向 CANN 的 profiling 头文件）
cd /workspace/src/LMCache-Ascend
export CPATH=/usr/local/Ascend/cann-9.1.0/aarch64-linux/pkg_inc/profiling${CPATH:+:$CPATH}
# ↑ CANN 版本不同就改路径：ls /usr/local/Ascend/ 看实际版本号（如 cann-9.0.0）

python -m pip install -v --no-build-isolation -e .
# ↑ 容器 pip 不通时：改用 --no-index --no-deps，包从宿主机 pip download 好再 docker cp 进来
# ↑ 编译被 Killed：先 export MAX_JOBS=2 再重试
```

安装成功验证（一条命令看全）：

```bash
python -c "import lmcache, lmcache_ascend, lmcache_ascend.c_ops; print('OK:', lmcache_ascend.__file__)"
# → OK: /workspace/src/LMCache-Ascend/lmcache_ascend/__init__.py
# → 若出现 CLI-only mode / lightweight 字样 = 没装好，回查 CPATH 和编译日志
```

#### C. 环境变量（纯 export；每个新开的终端、每次启动服务前执行）

```bash
# ① 先验证：torch 能否看到 NPU（成功 → 容器已自动注入 CANN 环境，跳过 ②）
python -c "import torch, torch_npu; print('npu count:', torch_npu.npu.device_count())"
# → npu count: 8

# ② 仅当 ① 报错（找不到 libascendcl.so 等）时执行——手动补齐 CANN 环境变量
#    （路径按容器实际 CANN 版本调整，用 ls /usr/local/Ascend/ 确认）
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_AICPU_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/nnal/atb/latest/atb/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/nnal/atb/latest/python:$PYTHONPATH
export PATH=/usr/local/Ascend/ascend-toolkit/latest/bin:$PATH

# ③ 模型权重就位检查（新环境需自行下载/放置模型）
ls /mnt/sdb/models/Qwen3-8B/config.json       # 路径换成你的模型位置
```

#### D. 开工自检（每次启动前逐条执行）

```bash
cd /workspace/src/LMCache-Ascend               # 90.25 老环境：/mnt/sdb/xby/LMCache-Ascend
git log --oneline -1                           # ① → 3b03287
grep -rn "import sglang" lmcache_ascend/       # ② → 无输出 = 零 import 达标
grep -rn "lmcache_ascend" /sgl-workspace/sglang/ /usr/local/lib/python3*/site-packages/lmcache/ | grep -v ".pyc"
# ③ → 无输出 = SGLang/LMCache 安装目录零改动（零 patch 铁证）
python -c "import lmcache_ascend; print(lmcache_ascend.__file__)"
# ④ → 指向你刚装的代码目录 = 装的就是当前代码
python -c "import lmcache; print(lmcache.__version__)"
# ⑤ → 打印出 lmcache 版本号（确认环境里有 lmcache 本体）
```

### 4.1 终端窗口规划（开 4 个）

| 窗口 | 干什么 | 关键内容 |
|---|---|---|
| **T1** | lmcache server 前台跑（**仅 MP 模式需要**，跑基线跳过此窗口） | 看 `Stored … in 0.00x seconds` / Retrieval hit |
| **T2** | SGLang 引擎前台跑 | 看 `split the SGLang stacked NPU KV pool`、`#cached-token` |
| **T3** | 发请求 / 跑 bench | curl、benchmark |
| **T4** | 验证 / 排查 | grep 日志、git、健康检查循环 |

> 本章**零脚本**：所有启动命令都是可直接复制执行的完整命令（`lmcache server ...` / `python -m sglang.launch_server ...`），环境变量全部用 `export` 内联给出。**每个新开的终端，先按 §4.0-C 确认一次 CANN 环境**（一条 python 命令验证，通过就不用做任何事），再执行下面的启动命令。

### 4.2 第一步：起 lmcache server（T1）

下面两步就是 `start_lmcache.sh` 脚本里的全部内容，手动执行：

```bash
cd /mnt/sdb/xby                                  # 90.25 工作目录（新环境换成你的目录）

# ① 写"对暗号"配置文件：引擎侧和 server 靠它找到彼此
cat > /mnt/sdb/xby/scripts/lmcache_mp.yaml <<EOF
mp_host: 127.0.0.1
mp_port: 5556
EOF

# ② 前台启动缓存服务（窗口持续刷日志 = 正常在服务，Ctrl+C 才退出）
lmcache server \
  --host 127.0.0.1 --port 5556 \
  --supported-transfer-mode lmcache_driven \
  --chunk-size 256 \
  --l1-size-gb 8 \
  --eviction-policy LRU
```

参数速记：`--port 5556` gRPC 端口（必须和 yaml 里的 `mp_port` 一致）；`--l1-size-gb 8` server 侧缓存容量 8GB；`--chunk-size 256` KV 按 256 token 一块搬运；`--eviction-policy LRU` 满了先淘汰最久没用的。

等日志出现端口监听（gRPC `:5556`）即就绪。验证：

```bash
# T4：
ss -lntp | grep 5556      # 有 LISTEN 即可
```

### 4.3 第二步：起推理服务（四组命令，按实验选一组）（T2）

| 组 | 小节 | 端口 | 要先起 lmcache server（§4.2）吗 | 用途 |
|---|---|---|---|---|
| ① Qwen3-8B 基线 | §4.3.1 | 31000 | **不需要** | 对照基线 |
| ② Qwen3-8B MP 模式 | §4.3.2 | 31001 | **必须先起** | 实验组 |
| ③ DSV4 基线 | §4.3.3 | 31002 | **不需要** | 对照基线 |
| ④ DSV4 MP 模式 | §4.3.4 | 31003 | **必须先起** | 实验组 |

> 四组**任选其一**跑：Qwen 两组都占 8 号卡、DSV4 两组都占 8~15 号卡，同一张卡上不能同时跑两组。做基线 vs MP 对比就分先后跑（先基线后 MP，或反之），中间按 §4.4 末尾的杀招清干净。

#### 4.3.1 ① Qwen3-8B 基线（端口 31000，不连 LMCache）

```bash
cd /mnt/sdb/xby                                  # 90.25 工作目录（新环境换成你的目录）
export ASCEND_RT_VISIBLE_DEVICES=8               # 用 8 号 NPU 卡
export HCCL_HOST_SOCKET_PORT_RANGE="61200-61300"
export HCCL_NPU_SOCKET_PORT_RANGE="61200-61300"

python -m sglang.launch_server \
  --model-path /mnt/sdb/models/Qwen3-8B \
  --host 127.0.0.1 --port 31000 --tp-size 1 \
  --context-length 8192 --mem-fraction-static 0.85 \
  --attention-backend ascend \
  --cuda-graph-backend-decode=disabled --skip-server-warmup

# 健康检查（另开 T4 窗口，循环到 200 为止）
for i in $(seq 1 200); do
  curl -s http://127.0.0.1:31000/health && echo " OK ($i)" && break
  sleep 5
done
```

和 MP 版的唯一区别：**没有** `--enable-lmcache` / `--lmcache-config-file` 两行，端口用 31000。

#### 4.3.2 ② Qwen3-8B MP 模式（端口 31001，连 LMCache）

下面就是 `start_qwen.sh mp` 脚本的完整内容，手动执行（约 80 秒就绪）：

```bash
cd /mnt/sdb/xby                                  # 90.25 工作目录（新环境换成你的目录）
export ASCEND_RT_VISIBLE_DEVICES=8               # 用 8 号 NPU 卡
export HCCL_HOST_SOCKET_PORT_RANGE="61200-61300"
export HCCL_NPU_SOCKET_PORT_RANGE="61200-61300"

python -m sglang.launch_server \
  --model-path /mnt/sdb/models/Qwen3-8B \
  --host 127.0.0.1 --port 31001 --tp-size 1 \
  --context-length 8192 --mem-fraction-static 0.85 \
  --attention-backend ascend \
  --cuda-graph-backend-decode=disabled --skip-server-warmup \
  --enable-lmcache \
  --lmcache-config-file /mnt/sdb/xby/scripts/lmcache_mp.yaml
```

两个关键参数：`--enable-lmcache` 让 SGLang 接上 LMCache；`--lmcache-config-file` 指向 4.2 写的 yaml（两边端口对上暗号）。其余是常规推理参数（模型路径、端口、上下文长度、显存占比、昇腾注意力后端）。

健康检查（T4，循环到 200 为止）：

```bash
for i in $(seq 1 200); do
  curl -s http://127.0.0.1:31001/health && echo " OK ($i)" && break
  sleep 5
done
```

**启动成功的 3 个日志证据**（T2 里 grep）：

```bash
# 证据 1：钩子翻译生效（引擎侧）
# T2 日志应出现：
#   split the SGLang stacked NPU KV pool
# 证据 2：张量注册成功
#   Wrapping 72 KV cache tensors for IPC        （Qwen）
#   Wrapping 127 KV cache tensors for IPC       （DSV4）
# 证据 3：没有 traceback / CRITICAL
```

> 起引擎别用 `&` 丢后台——你要实时看日志。一定要后台，就在上面那段完整命令的**最后一行末尾**接上 `> /tmp/qwen.log 2>&1 &`（即 `... --lmcache-config-file /mnt/sdb/xby/scripts/lmcache_mp.yaml > /tmp/qwen.log 2>&1 &`），然后 `tail -f /tmp/qwen.log` 看日志。

#### 4.3.3 ③ DSV4 基线（端口 31002，不连 LMCache）

和 MP 版环境完全一样（自定义算子、TP8、那 5 个 `SGLANG_*` 开关都是模型本身需要的），只是去掉 LMCache 两行：

```bash
cd /mnt/sdb/xby                                                # 90.25 工作目录（新环境换成你的目录）

# DSV4 专属：挂载两个自定义算子包（缺一个首请求就报"找不到算子"）
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer   # DSA 稀疏注意力算子
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize            # HcPre/HcPost 等算子
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:$V1/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$V2/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$LD_LIBRARY_PATH"

export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15     # TP8 用满 8 张卡
export HCCL_HOST_SOCKET_PORT_RANGE="61400-61500"
export HCCL_NPU_SOCKET_PORT_RANGE="61400-61500"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=false
export SGLANG_OPT_USE_TILELANG_MHC_POST=false
export SGLANG_MAMBA_CONV_DTYPE=float32
export SGLANG_OPT_USE_FUSED_HASH_TOPK=false
export SGLANG_OPT_FUSE_WQA_WKV=false    # 关 wqkv 融合：融合后 W8A8 scale 加载有坑，会输出乱码

python -m sglang.launch_server \
  --model-path /mnt/sdb/models/DeepSeek-V4-Flash-0731-w8a8 \
  --host 127.0.0.1 --port 31002 --tp-size 8 \
  --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 --attention-backend ascend \
  --page-size 256 --max-running-requests 4 --max-total-tokens 32768 \
  --cuda-graph-backend-decode=disabled --skip-server-warmup

for i in $(seq 1 200); do curl -s http://127.0.0.1:31002/health && break; sleep 10; done
```

#### 4.3.4 ④ DSV4 MP 模式（端口 31003，连 LMCache）

下面就是 `start_dsv4.sh mp` 的完整内容（约 7 分钟就绪）：

```bash
cd /mnt/sdb/xby                                                # 90.25 工作目录（新环境换成你的目录）

# DSV4 专属：挂载两个自定义算子包（缺一个首请求就报"找不到算子"）
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer   # DSA 稀疏注意力算子
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize            # HcPre/HcPost 等算子
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:$V1/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$V2/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$LD_LIBRARY_PATH"

export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15     # TP8 用满 8 张卡
export HCCL_HOST_SOCKET_PORT_RANGE="61400-61500"
export HCCL_NPU_SOCKET_PORT_RANGE="61400-61500"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=false
export SGLANG_OPT_USE_TILELANG_MHC_POST=false
export SGLANG_MAMBA_CONV_DTYPE=float32
export SGLANG_OPT_USE_FUSED_HASH_TOPK=false
export SGLANG_OPT_FUSE_WQA_WKV=false    # 关 wqkv 融合：融合后 W8A8 scale 加载有坑，会输出乱码

python -m sglang.launch_server \
  --model-path /mnt/sdb/models/DeepSeek-V4-Flash-0731-w8a8 \
  --host 127.0.0.1 --port 31003 --tp-size 8 \
  --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 --attention-backend ascend \
  --page-size 256 --max-running-requests 4 --max-total-tokens 32768 \
  --cuda-graph-backend-decode=disabled --skip-server-warmup \
  --enable-lmcache \
  --lmcache-config-file /mnt/sdb/xby/scripts/lmcache_mp.yaml

for i in $(seq 1 200); do curl -s http://127.0.0.1:31003/health && break; sleep 10; done
```

> d8defde 纯钩子版**不需要**先跑 `npu_model_compat` 补丁（旧版 `start_dsv4.sh` 里有这一步，是历史残留，删掉不影响）。

### 4.4 第三步：功能验证（T3，冷→热→重启三连）

**① 冷请求**（第一次，缓存空）：

```bash
curl -s http://127.0.0.1:31001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/path/to/Qwen3-8B","messages":[{"role":"user","content":"用500字介绍一下昇腾910B4的架构特点，要求覆盖达芬奇架构、HBM、Cascade各代际对比。"}],"temperature":0,"max_tokens":128,"stream":false}' | head -c 600
```

看两处：
- **T2**（引擎）：`#new-token: ~2795, #cached-token: 0`（全量 prefill）
- **T1**（server）：`Stored 2560 of 2560 requested tokens in 0.006 seconds`
  - `0.00x 秒` = CANN 块内核生效（通过）
  - `0.05~0.4 秒` = 钩子没装上，退了 torch 基线（失败，查 4.6）

**② 热请求**（同 prompt 再发一次，命令一模一样）：

- **T2**：`#new-token: 95, #cached-token: 2560`（prefill 缩水 = lookup 命中）
- **T1**：Retrieval hit 日志出现

**③ 重启杀招**（单 SGLang 绝对做不到）：

```bash
# T2: Ctrl+C 杀掉引擎 → 重新执行 4.3 的完整启动命令 → health OK
# T3: 再发一次同 prompt
# 预期：T2 依然 #cached-token: 2560（本地树清零了，但 server L1 还在）
# 证明：前缀 KV 是跨进程资产，不是进程内缓存
```

### 4.5 快速核对表（全过 = 功能验证完成）

| # | 检查点 | 在哪看 | 通过标准 |
|---|---|---|---|
| 1 | 零 patch | T4 grep 安装目录 | 无输出 |
| 2 | 钩子翻译 | T2 | `split the SGLang stacked NPU KV pool` |
| 3 | 张量注册 | T2 | `Wrapping 72/127 KV cache tensors for IPC` |
| 4 | 冷 store 速度 | T1 | `in 0.006 seconds`（秒级 = 失败） |
| 5 | 热命中 | T2 | `#cached-token: 2560` |
| 6 | 重启仍命中 | T2 | 重启后仍 `#cached-token: 2560` |

### 4.6 常见故障速查

| 症状 | 根因 | 处置 |
|---|---|---|
| server `Stored` 是秒级 | device_ops 懒代理没生效（旧版残留/装错包） | T4：`pip show lmcache-ascend` 确认路径是 `/mnt/sdb/xby/LMCache-Ascend`；`python -c "import lmcache_ascend; print(lmcache_ascend.__file__)"` |
| 引擎起不来，日志有 `k_buffer` 相关 ValueError | 池视图钩子没装（激活逻辑没跑到） | T4：`python -c "import sys; import lmcache; import lmcache_ascend; print('patched', lmcache_ascend._PATCHED)"`；看激活 warning |
| server 注册报 format/kernel group 错误 | relay 没装（server 用了别的环境） | T1 启动行确认 python 路径与 T2 同一环境 |
| 热请求 `#cached-token: 0` | lookup 超时/配置未开 | 检查 lmcache_mp.yaml `mp_host/mp_port`；T1 是否收到 LookupMsg |
| DSV4 起不来 | C128 剔除钩子冲突 | 确认 d8defde（旧版没有 skip_request_scoped 钩子） |

---

## 5. Benchmark：高并发 × 前缀复用（体现 LMCache 优势的跑法）

### 5.1 为什么这个跑法才能测出优势

LMCache 的收益 = **"第二个及以后的请求不再重算前缀 prefill"**。所以测试集必须同时满足：

1. **高并发**（`--request-rate inf`）：128 条请求瞬时压上去，prefill 队列成为瓶颈，省下来的 prefill 直接变成吞吐；
2. **前缀复用**（`--dataset-name generated-shared-prefix`）：构造 32 组，每组 4 条共享同一段 2048-token 系统前缀——组内第 1 条算+存，第 2~4 条命中回省。

单 SGLang 的进程内树在这个场景的三个短板都会暴露：池容量逐出、无 L2、重启清零。

### 5.2 主测命令（T3，引擎健康后执行）

```bash
cd /mnt/sdb/xby
python -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:31001 \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 32 \
  --gsp-prompts-per-group 4 \
  --gsp-system-prompt-len 2048 \
  --gsp-question-len 256 \
  --gsp-output-len 128 \
  --gsp-fast-prepare \
  --num-prompts 128 \
  --request-rate inf \
  2>&1 | tee /tmp/bench_qwen_mp.log
```

参数逐个解释：

| 参数 | 值 | 作用 |
|---|---|---|
| `--dataset-name` | `generated-shared-prefix` | **前缀复用测试集**（gsp），本地生成不读外部数据 |
| `--gsp-num-groups` | 32 | 32 组共享前缀 |
| `--gsp-prompts-per-group` | 4 | 每组 4 条 → 组内 3 条吃命中 |
| `--gsp-system-prompt-len` | 2048 | 共享前缀长度（生产场景 = 长系统提示词/文档/RAG 上下文） |
| `--gsp-question-len` | 256 | 每条各自的尾巴（保证不是 100% 相同请求） |
| `--gsp-output-len` | 128 | 固定输出长度，消除采样差异 |
| `--gsp-fast-prepare` | 开 | 数据集预生成，不占引擎 |
| `--num-prompts` | 128 | 总请求数（= 32×4） |
| `--request-rate` | `inf` | **高并发**：瞬时全量发出 |

DSV4 版（端口换 31003，其余同）：

```bash
python -m sglang.benchmark.serving \
  --backend sglang --base-url http://127.0.0.1:31003 \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 32 --gsp-prompts-per-group 4 \
  --gsp-system-prompt-len 2048 --gsp-question-len 256 \
  --gsp-output-len 128 --gsp-fast-prepare \
  --num-prompts 128 --request-rate inf \
  2>&1 | tee /tmp/bench_dsv4_mp.log
```

### 5.3 输出判读（三行数字 + 两处日志）

bench 结束打印的表格里重点看三行：

| 指标 | 含义 | LMCache 生效时 |
|---|---|---|
| **Mean TTFT (ms)** | 首 token 时延（含 prefill） | **大幅下降**（96 条请求 prefill 被砍掉 2048） |
| **Output token throughput (tok/s)** | 输出吞吐 | 上升 |
| **Mean TPOT (ms)** | 每 token 间隔 | 基本不变（LMCache 不动 decode） |

跑的过程中同时在 T1/T2 盯：

```bash
# T1 应刷出大量（组首 store + 组员 retrieve）：
#   Stored 2048 of 2048 requested tokens in 0.00x seconds
#   Retrieval hit ... 
# T2 应看到组员请求：
#   #new-token: 256, #cached-token: 2048
```

### 5.4 对照实验（可选但强烈建议）

同参数跑一个**不带 LMCache 的 baseline**（不同端口，普通 RadixCache 启动），diff 两份结果：

```bash
# 假设 baseline 在 31000（按你的实际 baseline 端口改）
python -m sglang.benchmark.serving \
  --backend sglang --base-url http://127.0.0.1:31000 \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 32 --gsp-prompts-per-group 4 \
  --gsp-system-prompt-len 2048 --gsp-question-len 256 \
  --gsp-output-len 128 --gsp-fast-prepare \
  --num-prompts 128 --request-rate inf \
  2>&1 | tee /tmp/bench_qwen_baseline.log

diff /tmp/bench_qwen_baseline.log /tmp/bench_qwen_mp.log
```

判读要点：**TTFT(MP) 明显小于 TTFT(baseline)**、吞吐(MP) > 吞吐(baseline)。`--num-prompts` / `--gsp-prompts-per-group` / `--gsp-system-prompt-len` 加大，差距进一步拉大（组员更多、前缀更长、池更容易逐出）。

### 5.5 压力档位（想把机器压满时）

```bash
# 更高并发（256 条、64 组、前缀 4096）：
--gsp-num-groups 64 --gsp-prompts-per-group 4 \
--gsp-system-prompt-len 4096 --num-prompts 256 --request-rate inf
```

注意：Qwen 单实例池 262656 token，64×4096 = 262144 已贴满——**这正是 LMCache（server 独立 L1/L2）与单 SGLang 树拉开差距的区域**。

### 5.6 参考基线（90.25 实测，d8defde）

| 配置 | 冷 store | 热命中 | gsp bench |
|---|---|---|---|
| Qwen3-8B MP（:31001） | Stored 2560/2560 in 0.006s | 2688/2795（96.2%） | 675 tok/s · TPOT 288ms |
| DSV4-Flash TP8 MP（:31003） | Stored 2816/2816 in 0.005s | 3968/3969（99.97%） | 127 平面 5 内核组全走 CANN |

> 数字会随具体 prompt/调度浮动，**判"通过/失败"以定性证据为准**（TTFT 显著下降 + `in 0.00x seconds` + `#cached-token` 高命中），不要逐字对齐参考值。

---

## 6. 一页总结

- **最新代码**：`d8defde`，3 个文件 6 组钩子，零 `import sglang`、零 SGLang 目录改动、零 compat 同步；
- **钩子只活在初始化路径**（连接器构造 + server 注册），请求期一行不执行——性能零税；
- **两条链的分岔点只有一个**：`tree_cache.match_prefix()` 背后的树是原生 RadixCache 还是 `LMCacheUnifiedRadixCache`（后者多出 lookup→retrieve/store 的 gRPC 通道与内核搬运）；
- **手动验证三板斧**：冷看 `Stored 0.00x s`、热看 `#cached-token`、重启看仍命中；
- **benchmark 记住一个词**：`generated-shared-prefix` + `--request-rate inf`。
