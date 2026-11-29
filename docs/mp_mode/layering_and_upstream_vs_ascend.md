# 三层责任划分：为什么「上游能、本仓不能」——图表版

> 面向组会 / 新人：讲清推理系统里「算 / 认 / 搬」三层分别由谁负责，
> 以及**上游 LMCache(GPU)** 和 **本仓 LMCache-Ascend(昇腾)** 在各层的差异，
> 从而解释为什么 GLM-5.3 / DeepSeek-V4.1 在昇腾上「本仓改不动」。
>
> 结论先行：**本仓只负责 ②KV 缓存逻辑 的适配 + ③KV 搬运/传输算子 的昇腾实现；
> ①模型前向算子完全不在本仓。** GLM/DSV4.1 卡的是 ①，所以不是本仓的锅。

---

## 0. 一句话
推理系统跑一个模型，要干三种「活」：**① 模型前向算子（算）→ ② KV 缓存逻辑（认）→ ③ KV 搬运/传输算子（搬）**。
上游 LMCache 跑在 GPU 上，①②③ 齐全所以能跑；本仓是 LMCache 的**昇腾插件**，补的是 ②③ 的昇腾版，
**① 只能靠 SGLang-NPU / CANN，而它没把 GLM/DSV4.1 的前向做全 → 于是「跑不起来」**。

---

## 1. 三层责任划分（图）

```
                      一次推理请求要干的三种“活”
┌──────────────────────────────────────────────────────────────────────────────┐
│ ① 模型前向算子层（“算”）                                                          │
│    Attention / KDA线性注意力 / 稀疏注意力 / 压缩注意力 / MatMul / RMSNorm / MoE …    │
│    谁实现： 推理引擎(SGLang/vLLM) + 硬件算子库(CUDA / CANN-ACLNN) + triton 编译器     │
│    本仓： ❌ 不负责（不该、也不可能在这里造“模型前向”算子）                            │
├──────────────────────────────────────────────────────────────────────────────┤
│ ② KV 缓存逻辑层（“认”）                                                           │
│    KV 长什么样、怎么分块、chunk 哈希、命中判断；DSV4 压缩侧车池、GLM 的 KDA state 布局 │
│    谁实现： LMCache 核心（上游）+ 各引擎 connector                                    │
│    本仓： ✅ 负责（integration/sglang、v1/、unified_layout_relay、npu_pool_views）    │
├──────────────────────────────────────────────────────────────────────────────┤
│ ③ KV 搬运/内存/传输算子层（“搬”）                                                  │
│    把 KV 字节在 显存 ↔ 内存 ↔ 远端 之间拷贝、压缩(PAC)、多卡 HCCL/HIXL 传输           │
│    谁实现： 上游= CUDA 算子； 本仓= Ascend c_ops（csrc/kernels, hccl, hixl）          │
│    本仓： ✅ 负责（这正是本仓“主战场”，block 传输内核是 pure byte mover）              │
└──────────────────────────────────────────────────────────────────────────────┘

数据流：  请求 ──①算──► 产出 KV ──②认(分块/命中)──► ③搬(存/取) ──► 缓存/远端
```

---

## 2. 对照表：上游 LMCache(GPU) vs 本仓 LMCache-Ascend(昇腾)

| 层 | 职责（“干什么”） | 上游 LMCache（GPU） | 本仓 LMCache-Ascend（昇腾） | 本仓证据 |
|---|---|---|---|---|
| **① 模型前向算子** | 真正“算”出 attention/KDA/压缩的输出 | **由 GPU 引擎提供**（SGLang/vLLM 的 CUDA kernel；KDA 的 Triton 在 CUDA 能编译） | **不由本仓提供** | `csrc/kernels/*` 全是 KV 搬运/压缩，**无前向 kernel** |
| **② KV 缓存逻辑** | 认模型 KV 布局、分块、命中 | ✅ 有（含 `_resolve_dsv4_*`、GLM-5.3 KDA state） | ✅ **有**（fork 上游 + NPU 适配） | `integration/sglang/unified_layout_relay.py`、`npu_pool_views.py`、`v1/kv_format.py` |
| **③ KV 搬运算子** | 字节搬运/压缩/传输 | ✅ CUDA 算子（`lmcache.cuda_ops`） | ✅ **Ascend c_ops**（aclnn）+ HCCL/HIXL | `csrc/kernels/*`、`csrc/hccl`、`csrc/hixl`、`ops.py` |

> **一句话**：① 是引擎/硬件的事；②③ 是 LMCache 的事。上游 GPU 版 ①②③ 都齐 → 能跑；
> 本仓补的是 ②③ 的昇腾版；① 若在 SGLang-NPU 上缺，本仓无能为力。

---

## 3. 为什么「上游能、本仓（在 SGLang 上）不能」——三件套对比

| 条件 | 上游（GPU） | 本仓 + SGLang（昇腾） |
|---|---|---|
| **① 模型前向算子** | ✅ CUDA 引擎已实现（GLM KDA / DSV4 压缩 / 稀疏注意力） | ❌ SGLang-NPU 未实现 / 不完整 |
| **② KV 布局逻辑** | ✅ | ✅（已有） |
| **③ 搬运算子** | ✅ CUDA | ✅ Ascend（已有） |
| **端到端结论** | **能跑** | **卡在 ①，跑不动** |

**关键因果（务必讲清）**：
> 模型自己**算不出 KV**，LMCache 就**无货可存**。②③ 做得再完整，只要 ① 不产出 KV，
> 「缓存」这件事就无从发生 —— 所以「本仓支持不了」的实质是「①不产货」，而不是「②③不会搬」。

---

## 4. 各模型在三层的覆盖现状（昇腾）

| 模型 | ① 前向算子（昇腾） | ② KV 逻辑 | ③ 搬运（昇腾） | 端到端（昇腾） |
|---|---|---|---|---|
| **Qwen2.5-7B** | ✅ 通用算子成熟（CANN/torch_npu 全覆盖） | ✅ | ✅ | ✅ **跑通（MP 已测速）** |
| **DeepSeek-V4-Flash** | ✅（打补丁 + 双 vendor + 关 WQA/WKV 融合后可跑） | ✅ | ✅ | ✅ **跑通（MP）** |
| **DeepSeek-V4.1-Flash** | ❌ 压缩档 1/2 后端未实现 | ✅ | ✅ | ⛔ 卡 ① |
| **GLM-5.3-Flash** | ❌ KDA 在 triton-ascend 编译失败 / NPU KDA 算子秩不兼容 | ✅ | ✅ | ⛔ 卡 ① |

> 读法：②③ 一律是 ✅（本仓已做）；差别只在 ①。Qwen/DSV4-Flash 的 ① 能跑 → 通；
> V4.1/GLM 的 ① 缺实现 → 不通。

---

## 5. 为什么「同款本仓，配 vLLM-Ascend 更可能通」

| 引擎 | ① 前向算子（昇腾） | 与 LMCache-Ascend 的配合 |
|---|---|---|
| **vLLM-Ascend** | 较完整（官方主推组合） | **`README` 官方部署路径**：`vllm serve ... --kv-transfer-config LMCacheMPConnector` |
| **SGLang-NPU** | 对 GLM/DSV4 支持较新 / 不全 | 本次就是在补 SGLang，暴露了 ① 的缺口 |

> 同一套 LMCache-Ascend（②③ 不变），**换引擎就换了 ①**：vLLM-Ascend 的 ① 更齐 → 更可能通；
> SGLang-NPU 的 ① 对 GLM/DSV4 还不全 → 跑不动。**卡的不是本仓，是 SGLang 的昇腾后端。**

---

## 6. 责任归属与落地建议

| 层 | 该谁补 | 本仓是否已做 |
|---|---|---|
| ① 模型前向算子 | SGLang-NPU / vLLM-Ascend / CANN 团队 | 不归本仓 |
| ② KV 缓存逻辑（昇腾适配） | 本仓（LMCache-Ascend） | ✅ 已做 |
| ③ KV 搬运算子（昇腾） | 本仓（LMCache-Ascend） | ✅ 已做 |

**落地选型建议**：
1. 昇腾上要跑 GLM-5.3 / V4.1，**优先走 vLLM-Ascend 路径**（① 更完整）。
2. 若必须用 SGLang：需 SGLang-NPU 先补齐这两个模型的 ① 前向算子（KDA、压缩档 1/2）。
3. 能立刻上线的：**Qwen2.5-7B、DeepSeek-V4-Flash**（LMCache MP 已验证）。

---

## 7. 证据索引（本仓文件，可逐一复核）

| 结论 | 证据 |
|---|---|
| 本仓是「LMCache 的昇腾插件」 | `README.md`（"a community maintained plugin for running LMCache on the Ascend NPU"） |
| ③ 搬运内核只是「字节搬运工」，无前向 | `csrc/kernels/kernels/multi_layer/block_transfer_contract.md`（"The kernel is a pure byte mover"） |
| ③ 设备算子门面（对应上游 cuda_ops） | `lmcache_ascend/ops.py` |
| ③ 传输通道 | `csrc/hccl/`、`csrc/hixl/`、`lmcache_ascend/v1/transfer_channel/` |
| ② KV 布局 / 引擎适配 | `lmcache_ascend/integration/sglang/unified_layout_relay.py`、`npu_pool_views.py`、`lmcache_ascend/v1/kv_format.py` |
| 只“改接线”的引擎源码补丁 | `lmcache_ascend/integration/patch/sglang/npu_model_compat.py`（文本补丁，不改前向算子） |
