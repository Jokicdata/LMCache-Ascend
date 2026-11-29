# GLM-5.3 与 DeepSeek-V4.1 在昇腾上的后续方案（组会用）

> 一句话前提：这两个模型卡的不是 **LMCache-Ascend（本仓）**，而是 **SGLang 的昇腾后端缺"模型前向算子"**
> （GLM 的 KDA 线性注意力、V4.1 的压缩档 1/2）。本仓 = KV 缓存/搬运层，**补不了前向算子**。
> 所以后续方案的核心是：**要么换/补引擎侧的算子，要么推动上游，要么换部署栈。**

---

## 0. 先把"卡点归属"钉死（组会开场用）

| 模型 | 卡在哪 | 缺的是什么 | 本仓能不能补 |
|---|---|---|---|
| **GLM-5.3-Flash** | SGLang-NPU 的 KDA 走 **Python Triton**（`kda_gate_chunk_cumsum`），triton-ascend 编译不过；走原生 NPU KDA 又秩/布局不兼容 | **KDA 的 Ascend 原生算子**（gate-cumsum / layout-swap） | ❌ 本仓没有、也造不出这些算子 |
| **DeepSeek-V4.1-Flash** | SGLang-NPU 的 DSV4 后端把压缩档写死 **0/4/128**，V4.1 用 **1/2** | **1/2 档的注意力/压缩 kernel** | ❌ 同上 |

**关键事实（已核实，可复用为证据）**：
- vLLM-Ascend 镜像里自带一整套 Ascend 预编译算子：`aclnn_kda_gate_cumsum_vllm`、`aclnn_kda_layout_swap12`、`chunk_gated_delta_rule_fwd_h`、`aclnn_sparse_attn_sharedkv / sparse_flash_mla / msa_index_score` …（`vllm_ascend/_cann_ops_custom/vendors/custom_transformer`）。
- 而 **SGLang 容器**的 CANN vendor `custom_transformer` **只有 `aclnnSparseAttnSharedkv` 一族**，**没有 KDA 相关算子**。
- 实测：**DeepSeek-V4-Flash 在 vLLM 上一条 `vllm serve` 即通（health=200，中文人话）**，全程靠 vLLM 内建补丁 + DSA 稀疏算子 + torch 回退。

> 结论：**同一个模型，vLLM 有原生算子就能跑；SGLang 没有算子就卡死。差别在"引擎侧的算子实现"。**

---

## 1. 方案总览（一图 + 一张表）

```
                 业务必须用哪个引擎？
                 ┌───────────────┴───────────────┐
            能用 vLLM                      必须用 SGLang
                 │                               │
        ┌────────┴────────┐          ┌───────────┴────────────┐
   方案A：vLLM-Ascend      │      有工程资源自研？          只能等上游？
   + LMCache-Ascend        │      ┌────┴────┐           ┌────┴────┐
   （最快落地，已验证）      │   方案B：借 vLLM 算子    方案C：提 MR/Issue
                           │   到 SGLang（中-高成本）   给 SGLang-NPU（长期）
                           │
              （所有路径都建议并行）方案D：推动算子进标准 CANN；方案E：跟踪镜像；方案F：GPU 兜底
```

| 方案 | 一句话 | 给谁 / 谁做 | 成本 | 风险 | 建议时机 |
|---|---|---|---|---|---|
| **A. 走 vLLM-Ascend** | 这两个模型在昇腾用 vLLM + LMCache-Ascend 跑（vLLM 有原生算子） | 本团队（vLLM 适配同学）+ 我们 KV 层 | 低 | 技术栈分裂（SGLang/vLLM 两套） | **短期首选** |
| **B. 借算子到 SGLang** | 把 vLLM 的 `_cann_ops_custom` aclnn 算子移植/注册进 SGLang 的 Ascend backend，替换 KDA Triton / 补 1/2 档 | 本团队（需算子/引擎功底） | 中-高 | 接口 `_vllm` 定制、ABI/布局需逐个校对 | 中期（若必须统一 SGLang） |
| **C. 提 MR / Issue 给上游** | 推动 SGLang-NPU 补 KDA 原生算子、补 DSV4 1/2 档 | SGLang-NPU 维护方 | 取决于排期 | 排期不可控；需附最小复现+参考实现 | 长期 / 并行 |
| **D. 推动算子进标准 CANN** | 让 KDA/1-2档算子进 CANN 标准 ops，任何引擎可 `torch.ops` 调用 | 算子/CANN 团队 | 跨团队 | 周期长 | 长期根治 |
| **E. 跟踪镜像更新** | 等新 SGLang 镜像补算子/档位 | 无（被动） | 低 | 不确定（我们查过 cann9.2 反而缺 vendor） | 兜底 |
| **F. GPU 跑这两个模型** | 业务允许混合部署时，GPU 上跑 + LMCache | 有 GPU 资源时 | 中 | 需 GPU | 兜底 |
| **G. 模型侧替代** | 用 DSV4-Flash 替 V4.1、其他线性注意力模型替 GLM-5.3 | 业务决策 | 低 | 损失能力 | 不推荐（除非可接受） |

---

## 2. 逐方案说明（讲清楚"做什么/怎么做/值不值"）

### 方案 A：换引擎 —— 走 vLLM-Ascend（推荐短期落地）
- **做什么**：这两个模型在昇腾上用 **vLLM-Ascend** 部署，KV 缓存用 **LMCache-Ascend 的 vLLM 连接器**（`LMCacheMPConnector`，这也是本仓 README 官方主推的 vLLM 路径）。
- **为什么可行**：vLLM-Ascend 已把 KDA / DSV4 压缩 / 稀疏注意力做成了 **aclnn 原生算子 + 专门 `ops/kda.py,dsa.py` 适配**；我们已经实测 **DSV4-Flash 一条命令跑通**，组里也有 GLM 在 vLLM 的容器（`kvroof_glm`）。
- **成本/风险**：低；代价是"同一集群 SGLang 与 vLLM 两套栈并存"，运维略复杂。
- **适合**：**业务要尽快上线**这两个模型。

### 方案 B：把 vLLM 的算子"借"给 SGLang（本团队可自研的中间件）
- **做什么**：
  1. 把 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer`（含 `aclnn_kda_gate_cumsum`、`aclnn_kda_layout_swap12`、`chunk_gated_delta_rule_fwd_h`、`sparse_*`）作为一个**独立算子包**。
  2. 在 SGLang 的 `ascend_kda_backend` 里，把 Triton / 错误布局的调用**替换成这些 aclnn 算子**（正好解决我们遇到的"Triton 编译失败 + 张量秩不匹配"）。
  3. V4.1：参照 vLLM 的 `ops/dsa.py` + 稀疏算子，给 SGLang DSV4 后端补 **1/2 档**的池/压缩/注意力。
- **成本/风险**：中-高；算子接口带 `_vllm` 定制、ABI/张量布局要逐个校对、必须做数值比对（防止"能跑但算错"）；维护两套引擎的算子对齐。
- **适合**：**公司要求统一用 SGLang**，且愿意投入引擎/算子工程资源。

### 方案 C：向上游提 Issue / MR（长期、回馈社区）
- **提给谁**：**SGLang 上游的 NPU/ascend 后端维护方**（不是 LMCache！这两个是引擎问题）。
- **GLM-5.3 的 MR 方向**：把 KDA 从"Python Triton"改为"调用 CANN aclnn（参考 vLLM-Ascend 的实现）"；或（更难）让 triton-ascend 编译器支持那段语法（属编译器团队）。
- **V4.1 的 MR 方向**：给 DSV4 后端补 `compress_ratio ∈ {1,2}` 的内存池/压缩/注意力实现。
- **提高通过率的打法**（很重要）：
  - 附 **最小复现脚本** + 完整报错栈 + 环境版本；
  - 附 **根因分析**（如"triton-ascend 不支持 `float+None`"、"后端写死 0/4/128"）；
  - 附 **参考实现**（直接指出 vLLM-Ascend 已有 `aclnn_kda_gate_cumsum_vllm` 等，给出路径）；
  - 给出**建议补丁草案**而非只报 bug。
- **成本/风险**：排期不可控；但一劳永逸、且提升团队影响力。
- **适合**：长期投入、开源共建。

### 方案 D：推动算子进"标准 CANN"（根治"换引擎就没算子"）
- **现状痛点**：KDA/1-2档 算子只存在于 **vllm_ascend 的 bundle** 里，SGLang 镜像的 CANN 没有 → 换个引擎就用不了。
- **做什么**：与算子/CANN 团队沟通，把 `kda_gate_cumsum`、`kda_layout_swap`、1/2 档压缩等纳入 **CANN 标准 ops**（或做成"可被多引擎加载的独立 op 包"）。这样 SGLang / vLLM / 未来任何引擎都能 `torch.ops` 直接调。
- **成本/收益**：跨团队、周期长；但**一劳永逸**，是昇腾生态该有的样子。

### 方案 E：跟踪镜像 / SGLang 版本更新（兜底）
- 之前排查过：`main-cann9.2.0` 新镜像**反而缺** vendor 算子（少了 `custom_transformer`），所以不能盲目升级；需持续跟踪 SGLang 官方是否补 KDA / 1-2 档。
- **成本低、被动**；作为兜底。

### 方案 F：GPU 跑这两个模型（有 GPU 时的兜底）
- GPU 的 SGLang/vLLM 对 KDA、V4 压缩都有成熟实现，LMCache 社区版也支持其 KV 布局。适合"有 GPU、又要这两个模型"的场景。

### 方案 G：模型侧替代（不推荐）
- 用 **DSV4-Flash 替代 V4.1**（同为 V4 家族、已在昇腾跑通 MP）、用其他线性注意力模型替代 GLM-5.3。损失能力，但成本最低。

---

## 3. 推荐路线（组会讲这三条时间线）

| 时间 | 动作 | 负责人 | 里程碑 |
|---|---|---|---|
| **短期（本周）** | **方案 A**：在 `vllm-test-xby` 用 vLLM-Ascend + LMCache-Ascend 把 DSV4-Flash 跑通（已验证），GLM/V4.1 按组里 vLLM 脚本复现 | 我 + vLLM 适配同学 | 两个模型在昇腾"能出人话" |
| **中期（1–2 月）** | **方案 C 提 Issue/MR** 给 SGLang-NPU（附复现+参考实现）；并行**评估方案 B 工作量**（借算子到 SGLang） | 我 + 引擎同学 | Issue 提交 / B 的 PoC 结论 |
| **长期** | **方案 D** 推动算子进标准 CANN；**方案 E** 跟踪镜像 | 团队 + 算子团队 | 标准化算子落地 |

**兜底**：方案 F（GPU）/ 方案 G（模型替代）视资源启用。

---

## 4. 组会一句话总结
> **这两个模型不是 LMCache-Ascend 的锅，是 SGLang 昇腾后端缺"模型前向算子"。**
> **短期用 vLLM-Ascend 落地（已验证）；中期向 SGLang 上游提 MR（附 vLLM 的现成算子作参考）并评估把算子借到 SGLang；长期推动算子进标准 CANN。**
> 我们已经在 KV 层（本仓）把能做的都做了（Qwen、DSV4-Flash 的 MP 均已跑通）。

---

## 5. 附：提 MR/Issue 素材清单（直接可用）
1. **复现环境**：镜像 `sglang:v0.5.23-cann9.1.0-a3`、`torch_npu 2.10`、`triton_ascend 3.2.2`、模型路径、启动命令。
2. **GLM-5.3 报错**：`kernels/ops/attention/fla/kda.py:1125 kda_gate_chunk_cumsum ... triton CompilationError at 108:31 (beta_offsets = i_b*... )`。
3. **V4.1 报错**：`ascend_dsv4_backend.py:2078 expects compress_ratio in (0,4,128)` / `dsv4_allocator.py:139 c128_kv_pool=None`。
4. **参考实现**：`vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/include/aclnnop/aclnn_kda_gate_cumsum_vllm.h`、`aclnn_kda_layout_swap12.h`、`vllm_ascend/ops/kda.py`、`ops/dsa.py`。
5. **本仓已做**：KV 布局适配/搬运（`docs/mp_mode/layering_and_upstream_vs_ascend.md` 有分工说明，可作为"问题不在 LMCache 层"的证据）。
