# GLM-5.3-Flash 在昇腾上的适配进展与难点（写给小白）

> 目标读者：没接触过本仓、不熟悉昇腾算子。读完你应该明白：
> 1) GLM-5.3 卡在什么机制上？
> 2) 本轮我们**修好了什么**、又**卡在哪一步**？
> 3) 为什么剩下的部分不适合「本仓盲改」？
> 4) 接下来有哪几条路。
>
> 结论先行：**从「Triton 编译失败」推进到「真正用上 NPU 原生 KDA 后端」**，但最终卡在
> **NPU KDA 算子的张量秩/布局不匹配**——这是 SGLang-NPU 后端对 GLM 支持不完整的缺陷。

---

## 1. 背景：GLM-5.3 用什么注意力

GLM-5.3 是**混合线性注意力**模型：一部分层用**全注意力（DSA 稀疏）**，一部分层用 **KDA
（Kimi Delta Attention，线性注意力）**。KDA 在昇腾上有**两条实现路径**：

```
             ┌───────────── GLM-5.3 的 KDA 层 ─────────────┐
             │                                             │
  路径① Triton │  TritonKDAKernel → kernels/.../kda_triton.py
             │     → kda_gate_chunk_cumsum (Triton JIT)      ← 在 triton-ascend 上编译失败
             │                                             │
  路径② 原生NPU │  AscendKDAAttnBackend → ascend_kda_backend.py
             │     → torch.ops.npu.chunk_kda_fwd            ← 镜像自带，走 sgl-kernel-npu
             └─────────────────────────────────────────────┘
```

`attention_registry.py` 决定用哪条。问题就在这行选择逻辑：

```python
elif kimi_linear_config(runner.model_config) is not None:
    if _is_npu:
        linear_attn_backend = AscendKDAAttnBackend(runner)     # Kimi：NPU 走路径② ✅
    else:
        linear_attn_backend = KDAAttnBackend(runner)
elif glm5_next_config(runner.model_config) is not None:
    linear_attn_backend = KDAAttnBackend(runner)               # GLM：即使在 NPU 也走路径① ❌
```

> 一句话：**上游给 Kimi 接了「原生 NPU KDA」，却漏给了 GLM**。于是 GLM 走 Triton，
> 而 Triton 的 `kda_gate_chunk_cumsum` 在 triton-ascend 上编译不过 → 首个请求就崩。

---

## 2. 本轮我们做了什么（逐步，每步都真跑）

| 步骤 | 动作 | 结果 |
|---|---|---|
| ① | 写本仓补丁 `_patch_glm_kda_npu_backend`：GLM 在 NPU 也用 `AscendKDAAttnBackend`（env `LMCACHE_ASCEND_GLM_ASCEND_KDA=1` 开启） | 越过 Triton 编译失败，真正进入路径② ✅ |
| ② | 开启后报 `RuntimeError: conv_states dtype must match x dtype` | 因为我照搬了 DSV4 的 `SGLANG_MAMBA_CONV_DTYPE=float32`；GLM 的 NPU causal_conv1d 要求 conv_state 与输入同为 bf16 → 去掉该 env，越过 ✅ |
| ③ | 再报 `RuntimeError: chunk_kda_fwd: q/k/v/g and beta ranks must match layout: rank3/rank2 for TND/NTD, rank4/rank3 for BSND/BNSD` | 尝试把 `layout="BSND"` 改成 `"TND"`，**仍然同样报错** ❌ |

（日志：`/mnt/sdb/xby/logs/adapt/glm53_tp8.log`；补丁：`lmcache_ascend/integration/patch/sglang/npu_model_compat.py`）

---

## 3. 现在卡在哪：NPU KDA 算子的「秩/布局」不匹配

NPU 的 `chunk_kda_fwd` 算子要求 `q/k/v/g/beta` 的几个张量**秩必须一致**：

- TND 布局：`q/k/v/g` 是 3 维、`beta` 是 2 维；
- BSND 布局：`q/k/v/g` 是 4 维、`beta` 是 3 维。

而我们实测：**无论声明 BSND 还是 TND，都报同样的「秩不匹配」**。这说明 SGLang 传给这个算子的
`q/k/v/g/beta` **本身就是混秩的**（有的 3 维、有的 4 维），换个标签救不了——需要**把每个张量 reshape
到同一套布局**。

```
  SGLang KDA.extend 传进来：     q[?]  k[?]  v[?]  g[?]  beta[?]   ← 秩不一致
                                        │
                                        ▼
  torch.ops.npu.chunk_kda_fwd(layout=?) ← 无论 BSND/TND 都校验失败
```

这属于 **SGLang-NPU 的 KDA 后端没有为 GLM 这一路做形状归一化**，是「算子集成缺陷」，不是「一个数写错了」。

---

## 4. 为什么不在本仓「盲改」

要正确修复，必须**确切知道** `q/k/v/g/beta` 各自的真实秩与语义（哪个是 head 维、哪个是 token 维），
再统一 reshape 成算子要的布局。盲目 `unsqueeze/squeeze/transpose` 很可能：
- 要么换个地方继续报错；
- 要么**形状凑上了但数据搬错 → 静默算错**（能出字、但答案错，比直接崩更危险）。

所以到这一步，**继续在本仓用 monkeypatch 猜布局是不负责任的**。这属于「需要上游按模型补齐 KDA
算子适配」的范畴。

---

## 5. 接下来的几种方案

| 方案 | 做法 | 可行性 | 正确性 | 工作量 | 推荐 |
|---|---|---|---|---|---|
| **A. 上游补 GLM 的 KDA extend** | 在 `ascend_kda_backend.py` 的 extend 里把 q/k/v/g/beta 归一化到统一 layout 再调 `chunk_kda_fwd`（对齐 sgl-kernel-npu 契约） | 中高 | 高 | 中 | **正解** |
| **B. vLLM-Ascend 部署 GLM-5.3** | 走 vLLM-Ascend 的 KDA 实现 + LMCache | 看版本 | 高 | 中 | 优先验证 |
| **C. 等镜像 triton-ascend 支持 FLA** | 若新镜像的 triton-ascend 能编译 `kda_gate_chunk_cumsum`，回到路径①即可 | 低（要等） | 高 | 小 | 兜底 |
| **D. 用已跑通的模型** | 昇腾上先用 Qwen2.5-7B / DeepSeek-V4-Flash（LMCache MP 均已验证） | 高 | 高 | 小 | 组会首选 |

---

## 6. 本轮「本仓补丁」的最终形态（安全、不回归）

- `_patch_glm_kda_npu_backend`：**默认关闭**，用 `LMCACHE_ASCEND_GLM_ASCEND_KDA=1` 显式开启。
  - 不开启：GLM 行为与之前一致（走 Triton，`fired up` 但首个请求崩）。
  - 开启：进入 NPU 原生 KDA（越过 triton/conv dtype），但卡在第 3 步的秩不匹配。
- 之所以默认关闭：避免把「GLM 能 fired up」退化成「init 阶段就崩」。实验性路径用开关隔离，不影响默认。

---

## 7. 证据清单（可复核）

| 证据 | 位置 |
|---|---|
| GLM 未接 NPU KDA（只给 Kimi 接） | `srt/layers/attention/attention_registry.py`（`glm5_next_config` 分支） |
| 原生 NPU KDA 后端存在 | `srt/hardware_backend/npu/attention/ascend_kda_backend.py`（`_AscendKDAExtendKernel`、`AscendKDAAttnBackend`） |
| Triton 编译失败 | 日志 `glm53_tp8.log`：`kda_gate_chunk_cumsum ... CompilationError at 108:31` |
| conv dtype 报错 | 日志：`RuntimeError: conv_states dtype must match x dtype`（`ascend_kda_backend.py:262`） |
| 秩不匹配报错 | 日志：`chunk_kda_fwd: q/k/v/g and beta ranks must match layout ...`（`ascend_kda_backend.py:61`） |
| sgl-kernel-npu KDA 可用 | `python -c "import sgl_kernel_npu.fla.kda_gate; print(hasattr(...,'fused_kda_gate_npu'))" → True` |

---

## 8. 给组会的一句话总结

> GLM-5.3 的难点不在 LMCache，而在 **SGLang-NPU 的 KDA 线性注意力后端**：
> 默认路径（Triton）在昇腾上编译不过；原生 NPU 路径存在但**上游没给 GLM 接上**、且**接了之后
> 算子对 GLM 的张量秩还不兼容**。我们已在**本仓**把「接上原生 NPU KDA」这一步做成开关补丁
> （并越过 conv dtype），剩下的「秩归一化」需要上游按模型补齐，不适合在仓库里盲改。
