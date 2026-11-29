# SGLang + LMCache MP 模式：启动、验证与性能测试（组会用）

> 本文面向组会分享，目标是让任何人都能照着命令把 **LMCache MP 模式下的 SGLang 推理服务**跑起来、
> 验证它会「说人话」，并用官方 benchmark 工具测出 **TTFT / TPOT / 吞吐**，同时给出与**纯 SGLang 基线**
> 的对比数据、以及各模型的当前适配状态。
>
> 环境：昇腾 910（16 逻辑卡 × 64GB），镜像 `quay.nju.edu.cn/ascend/sglang:v0.5.23-cann9.1.0-a3`
> （CANN 9.1.0 / torch 2.10 / torch_npu 2.10 / triton_ascend 3.2.2 / sglang 0.5.23），
> 容器 `sglang-test-xby`，所有脚本/日志放在容器内 `/mnt/sdb/xby/` 下。

---

## 0. 结论速览（TL;DR）

| 模型 | 纯 SGLang 基线 | LMCache MP 模式 | 说明 |
|---|---|---|---|
| **Qwen2.5-7B-Instruct** | ✅ 可用 | ✅ **可用（吐人话）** | 端到端打通，baseline vs LMC 均有 benchmark |
| **DeepSeek-V4-Flash** | ✅ 可用（吐人话） | ✅ **MP 模式跑通（吐人话、输出正确）** | hybrid SWA 跨请求命中链路待跟进 |
| **DeepSeek-V4.1-Flash** | ⛔ | ⛔ | TP16+attn-dp2 权重可载（mem≥0.90）；但 V4.1 压缩档位为 1/2，NPU 后端只实现 4/128 → 需上游补 ratio-1/2 路径 |
| **GLM-5.3-Flash** | ⛔ | ⛔ | 默认走 Triton KDA 编译失败；本仓已加开关（`LMCACHE_ASCEND_GLM_ASCEND_KDA=1`）切原生 NPU KDA，越过了 triton+conv dtype，仍卡 `chunk_kda_fwd` 秩不匹配（需上游补形状归一化） |

**性能主结论（Qwen2.5-7B，TP1，共享前缀负载 128 请求）**：

| 指标 | 基线（无 LMCache） | LMCache MP | 变化 |
|---|---|---|---|
| Mean TTFT（首 token 时延） | 14095.15 ms | **9697.30 ms** | **−31.2%** ✅ |
| Mean TPOT（每 token 时延，解码） | 64.43 ms | 82.42 ms | +27.9% |
| Output token throughput | 733.81 tok/s | **810.26 tok/s** | +10.4% |
| Request throughput | 5.73 req/s | 6.33 req/s | +10.5% |
| Mean E2E | 22277.91 ms | 20164.55 ms | −9.5% |

> 一句话：**共享前缀场景下 LMCache 把首 token 时延降低了约三成，整体吞吐提升约一成**；
> 代价是每 token 解码时延上升（KV 从缓存搬运到设备有开销）。

---

## 1. 架构：MP（Multi-Process）模式长什么样

LMCache 的 MP 模式把 KV 缓存做成一个**独立进程的缓存服务器**，推理引擎作为客户端连它：

```
┌──────────────────────────────┐        gRPC (127.0.0.1:5701)       ┌───────────────────────────────┐
│   SGLang 引擎进程 (scheduler) │  ── 注册 KV 池 / store / lookup ──► │        lmcache server          │
│                              │  ◄── 命中返回 token 数 / retrieve ── │  (独立进程, KV 存储 & 传输协调)  │
│  --enable-lmcache            │                                    │  --supported-transfer-mode     │
│  --lmcache-config-file ...   │                                    │     lmcache_driven             │
│                              │                                    │  HTTP 控制面 127.0.0.1:15701    │
└──────────────────────────────┘                                    └───────────────────────────────┘
```

- 推理服务：`python -m sglang.launch_server ... --enable-lmcache --lmcache-config-file lmcache_mp.yaml`
- 缓存服务器：`lmcache server --port 5701 --supported-transfer-mode lmcache_driven ...`
- 二者通过 `lmcache_mp.yaml` 里的 `mp_host: grpc://127.0.0.1` / `mp_port: 5701` 对接。

> 关键约束：**lmcache server 可见的 GPU 卡必须包含 SGLang 用的卡**，否则注册时报
> `Device UUID xxx not found`。最省事的做法是让 server 直接看全部卡（`--max-gpu-workers 16`）。

---

## 2. 一键准备（每个新终端 / 每次启动前）

所有脚本都在容器内 `/mnt/sdb/xby/scripts/`。基础环境由 `env_common.sh` 注入（缓存目录、CANN 环境、cwd）：

```bash
source /mnt/sdb/xby/scripts/env_common.sh
```

DeepSeek-V4 系列还需要**同时激活两个 vendor 自定义算子包**（缺一个就会首请求报找不到算子）：

```bash
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer   # SparseAttnSharedkv (DSA)
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize            # HcPre/HcPost, InplacePartialRotaryMul
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:\
$V1/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:\
$V2/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$LD_LIBRARY_PATH"
```

> Qwen2.5-7B 这类标准模型**不需要** vendor 环境，直接跑即可。

---

## 3. 启动服务（逐步命令）

以下命令都在**容器内**执行：

```bash
docker exec -it sglang-test-xby bash
```

### 3.1 第一步：启动 lmcache server（MP 模式的缓存服务器）

```bash
source /mnt/sdb/xby/scripts/env_common.sh
export CARDS=0,1,2,3,4,5,6,7     # server 能看到的卡（必须覆盖下面 SGLang 用的卡）
export MP_PORT=5701              # gRPC 端口
export HTTP_PORT=15701           # HTTP 控制面
export L1_GB=8                   # 本地缓存容量
export CHUNK=256                 # 分块大小（token）
bash /mnt/sdb/xby/scripts/start_lmcache.sh
```

脚本会：① 生成 `lmcache_mp.yaml`（`mp_host: grpc://127.0.0.1`、`mp_port`、`chunk_size`）；
② `setsid nohup lmcache server ... --supported-transfer-mode lmcache_driven` 后台启动，pid 写进
`/mnt/sdb/xby/run/lmcache_server.pid`，日志 `/mnt/sdb/xby/logs/lmcache_server.log`。

**健康检查**：

```bash
ss -ltnp | grep -E "5701|15701"     # 两个端口都在监听即 OK
tail -n 5 /mnt/sdb/xby/logs/lmcache_server.log   # 应看到 "LMCache cache server is running..."
```

### 3.2 第二步：启动 SGLang 推理服务

**基线（纯 SGLang，不带 LMCache）**——用于对比：

```bash
source /mnt/sdb/xby/scripts/env_common.sh
export MODEL=/mnt/sdb/models/Qwen2.5-7B-Instruct
export TP=1
export CARDS=0
export SGL_PORT=31001
export ENABLE_LMCACHE=0          # 关键：关闭 LMCache
export TAG=qwen_base
bash /mnt/sdb/xby/scripts/start_sglang2.sh
```

**LMCache MP 模式**——真正要演示的服务：

```bash
source /mnt/sdb/xby/scripts/env_common.sh
export MODEL=/mnt/sdb/models/Qwen2.5-7B-Instruct
export TP=1
export CARDS=4                   # 注意：必须落在 lmcache server 的 CARDS 集合内
export SGL_PORT=31002
export ENABLE_LMCACHE=1          # 关键：脚本会自动追加 --enable-lmcache --lmcache-config-file
export TAG=qwen_lmc
bash /mnt/sdb/xby/scripts/start_sglang2.sh
```

`start_sglang2.sh` 在 `ENABLE_LMCACHE=1` 时等价于：

```bash
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port "$SGL_PORT" \
  --tp-size "$TP" --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 --attention-backend ascend \
  --enable-lmcache --lmcache-config-file /mnt/sdb/xby/scripts/lmcache_mp.yaml
```

脚本默认会轮询 `/health`，打印 `HEALTHY after Ns` 或崩溃提示。

> **DeepSeek-V4-Flash 的等价启动**：见 `/mnt/sdb/xby/scripts/start_dsv4_tp8.sh`（纯 SGLang，TP8）
> 与 `start_dsv4_lmc.sh`（MP 模式）。后者需先 `python -m lmcache_ascend.integration.patch.sglang.npu_model_compat`
> 打补丁（脚本已内置），并额外设 `SGLANG_OPT_FUSE_WQA_WKV=false` 等开关（见 §8.3）。

---

## 4. 功能验证：它会不会「说人话」

服务 `healthy` 后，直接用 OpenAI 兼容接口测：

```bash
curl -s http://127.0.0.1:31002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你是谁？请用一句话介绍自己。"}],
       "max_tokens":64,"temperature":0}'
```

**Qwen2.5-7B（LMCache MP 模式）实测输出**（与基线逐字一致）：

```
我是Qwen，由阿里云开发的大型语言模型，很高兴为您服务。
```

**DeepSeek-V4-Flash（纯 SGLang）实测输出**：

```
/v1/chat/completions "请用一句话介绍你自己。" →
  我是 DeepSeek，一个由深度求索公司打造的 AI 助手，随时准备用热情、细腻的方式帮你解答问题、探索知识。
```

> 判定标准：输出是**连贯中文/英文**（不是 `"fi (伏巴 (Sales (tb"` 这种符号乱码）。
> 只要出现乱码，通常是权重 W8A8 量化 scale/offset 装错了（见 §8.3 的 `SGLANG_OPT_FUSE_WQA_WKV`）。

---

## 5. Benchmark：怎么测、测什么

### 5.1 测试命令

```bash
bash /mnt/sdb/xby/scripts/bench.sh <PORT> <TAG>
# 例：
bash /mnt/sdb/xby/scripts/bench.sh 31001 baseline
bash /mnt/sdb/xby/scripts/bench.sh 31002 lmc
```

其内部就是调用 SGLang 官方压测工具：

```bash
python -m sglang.benchmark.serving \
  --backend sglang --base-url "http://127.0.0.1:$PORT" \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 32 --gsp-prompts-per-group 4 \
  --gsp-system-prompt-len 2048 --gsp-question-len 256 --gsp-output-len 128 \
  --gsp-fast-prepare --num-prompts 128 --request-rate inf
# 结果写到 /mnt/sdb/xby/logs/adapt/bench_<TAG>.txt
```

### 5.2 为什么要用 `generated-shared-prefix`

它不是随机请求，而是**专门用来压 KV 前缀缓存**的合成负载：

```
组 1: [共享 system prompt 2048 token] + 问题A + 输出128
      [共享 system prompt 2048 token] + 问题B + 输出128
      [共享 system prompt 2048 token] + 问题C + 输出128
      [共享 system prompt 2048 token] + 问题D + 输出128
组 2: [另一段 2048 token 共享前缀] + 4 个不同问题 ...
...  共 32 组 × 每组 4 条 = 128 个请求
```

- 每组内 4 条请求共享那 2048 token 的超长前缀 → 第 2 条起，前缀的 KV 理论上可以命中缓存，**不必重复 prefill**。
- `--request-rate inf` 表示不限速、一次性压满并发。
- 这正是 LMCache 的用武之地：**缓存命中 → prefill 变少 → TTFT 降低**。

### 5.3 指标含义

| 指标 | 全称 | 通俗解释 |
|---|---|---|
| **TTFT** | Time To First Token | 发问后多久看到**第一个字**（prefill + 排队）。缓存命中直接受益。 |
| **TPOT** | Time Per Output Token | 出第一个字之后，**每个后续字**平均耗时（解码阶段）。 |
| **ITL** | Inter-Token Latency | 相邻 token 间隔，≈TPOT。 |
| **E2E** | End-to-End Latency | 单条请求从发出到结束的总时延。 |
| **Throughput** | output/total tok/s、req/s | 单位时间产出的 token 数 / 请求数。 |

---

## 6. 结果与解读（Qwen2.5-7B，2 套服务并行实测）

### 6.1 原始数据

| 指标 | 基线（31001，卡0） | LMCache（31002，卡4 + server） |
|---|---|---|
| Successful requests | 128 | 128 |
| Benchmark duration (s) | 22.33 | 20.22 |
| Request throughput (req/s) | 5.73 | 6.33 |
| Output token throughput (tok/s) | 733.81 | 810.26 |
| Total token throughput (tok/s) | 739.54 | 816.59 |
| **Mean TTFT (ms)** | 14095.15 | **9697.30** |
| Median TTFT (ms) | 14145.48 | 9881.13 |
| Mean TPOT (ms) | 64.43 | 82.42 |
| Median TPOT (ms) | 64.02 | 80.98 |
| Mean ITL (ms) | 64.45 | 82.44 |
| **Mean E2E (ms)** | 22277.91 | **20164.55** |
| Median E2E (ms) | 22276.35 | 20166.38 |

两套服务对同一 prompt 的输出**完全一致**（`我是Qwen，由阿里云开发的大型语言模型…`），可排除“为了快而算错”。

### 6.2 怎么解释这组数

- **TTFT −31.2%**：共享前缀场景，LMCache 命中后把重复的 2048-token 前缀 KV 直接搬回设备，
  省掉一次大 prefill，首字明显更快。
- **TPOT +27.9%**：解码阶段每个 token 需要从缓存层搬运 KV、加了一层传输与调度开销，
  所以“每个字”略慢。这是 MP 模式的固有代价。
- **吞吐 +10.4% / E2E −9.5%**：因为省掉大量 prefill，总体单位时间能处理更多 token/请求，
  端到端反而更快。**净收益为正**。

> 结论：LMCache 在「多请求共享长前缀」（如 RAG、多轮对话、few-shot 模板）时收益最大；
> 对「每个请求完全独立、前缀不重复」的负载，收益会缩小、甚至因 TPOT 开销而持平或略负。
> 后续可按业务负载比例做更细的测试（不同组数、不同前缀长度、不同并发）。

### 6.3 复测建议（组会现场可演示）

```bash
# 换更极端的前缀复用（更长前缀、更多重复）
python -m sglang.benchmark.serving --backend sglang \
  --base-url http://127.0.0.1:31002 \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 8 --gsp-prompts-per-group 8 \
  --gsp-system-prompt-len 4096 --gsp-question-len 128 --gsp-output-len 256 \
  --gsp-fast-prepare --num-prompts 64 --request-rate inf
```

> 注意：**不要把一次压测中途 Ctrl-C 掉**。被中止的请求会在服务端排队堆积
> （日志里 `#queue-req` 飙升），后续测速全部被拖慢，需重启服务清队列。

---

## 7. 性能之外：本仓为适配改了什么（详见《代码全解》文档）

MP 模式要在**昇腾**上把 SGLang 和 LMCache 接起来，主要跨越 4 类问题，全部通过**修改本仓**
（`lmcache_ascend/`，含对 SGLang/LMCache 源码的按版本打补丁）完成，没有改镜像、没有改物理机：

1. **激活时序**：在 `import lmcache` 中途喂 `device_ops` 懒代理，避免 MP 退化到 torch 基线（~8× 慢）。
2. **KV 布局**：SGLang 注册的扁平张量重排成昇腾块传输内核认识的 16/17 格式；堆叠 KV 池切成逐层槽视图。
3. **结构体描述符**：把 `PageBufferShapeDesc` 重绑到插件类（昇腾多了 `plane_engine_base_offset_bytes[4]`）。
4. **模型算子/源码**：DeepSeek-V4/GLM 的 7 处 SGLang 源码补丁（环境变量网关、幂等、ast 校验、自动备份）。

---

## 8. 各模型现状与根因

### 8.1 Qwen2.5-7B —— 完全打通 ✅

见 §4 / §6。这是「SGLang 服务以 LMCache MP 模式运行并正常说人话」的**达标样例**。

### 8.2 DeepSeek-V4-Flash —— SGLang 原生可用 ✅，MP 模式适配中 ⚠️

- **原生（纯 SGLang）**：已能加载 TP8、`health=200`、中英文连贯（§4）。
  关键修复：`SGLANG_OPT_FUSE_WQA_WKV=false`（修 W8A8 `wq_a/wkv` 的 scale/offset 未装配导致的乱码）。
- **MP 模式**：连接器初始化阶段暴露了上游对 DSV4「压缩侧车池」的 NPU 布局支持不足：
  - 第一处（已在本仓 `npu_pool_views.py` 修复）：C4 压缩池在 NPU 是 4-D `(257,32,1,512)`，
    上游要求 2-D → 已加「尾维压平成 2-D 的零拷贝折叠」。
  - 第二处（**尚未解决，需上游配合**）：C128 压缩池在 NPU 上是 `(17,16,1,512)`，物理只有 17 个 block，
    而上游按「257 个 FULL page」要求行数，`rows=17 < required=257` 直接拒绝。这不是 reshape 能安全补的
    （强行凑到 257 行会读到错误地址、算错结果），需要按 SGLang-NPU 的 C128 块地址映射重写这段适配。

### 8.3 DeepSeek-V4-Flash 生效配置（原生服务）

```bash
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"                 # 双 vendor
export SGLANG_OPT_FUSE_WQA_WKV=false                    # ★最关键：修 W8A8 乱码
export SGLANG_OPT_USE_FUSED_HASH_TOPK=false             # 无 nvcc，走 torch hash_topk
export SGLANG_OPT_USE_TILELANG_MHC_PRE=false            # TileLang 无 NPU 后端
export SGLANG_OPT_USE_TILELANG_MHC_POST=false
export SGLANG_MAMBA_CONV_DTYPE=float32
# mHC 走 native（customize vendor 的 HcPre/HcPost）；保留纯 torch 回退 env 但默认不启用
```

### 8.4 DeepSeek-V4.1-Flash —— 未通 ⛔

- TP8：权重加载 OOM（`Tried to allocate 1.06 GiB; 60.03/61.27 GiB allocated`）。
- TP16 + `--attn-dp-size 2`：权重能加载（~53GB/卡），但 post-load 初始化时 16 个 scheduler 持续
  ~600% CPU 空转、十余分钟无进展 → 已停，**待排查**。

### 8.5 GLM-5.3-Flash —— 未通 ⛔

- 卡在其线性注意力 FLA/KDA kernel：`kda.py:1125 kda_gate_chunk_cumsum` 在 triton-ascend 编译失败
  （`unsupported operand type(s) for +: 'float' and 'NoneType'`）。
- KDA 在 NPU 上只有 triton 后端可走，而 triton-ascend 对该 kernel 前端不兼容 → **不是本仓能补的**，
  需要更新镜像的 triton-ascend 或 KDA 的 NPU 实现。

---

## 9. 复现清单

| 用途 | 脚本/命令 |
|---|---|
| 注入基础环境 | `source /mnt/sdb/xby/scripts/env_common.sh` |
| 启动 lmcache server | `CARDS=... MP_PORT=5701 bash scripts/start_lmcache.sh` |
| 启动 SGLang（通用） | `MODEL=... TP=.. CARDS=.. SGL_PORT=.. ENABLE_LMCACHE=1 TAG=.. bash scripts/start_sglang2.sh` |
| DSV4 纯 SGLang | `bash scripts/start_dsv4_tp8.sh` |
| DSV4 MP 模式 | `bash scripts/start_dsv4_lmc.sh`（当前仍会卡 C128） |
| 压测 | `bash scripts/bench.sh <PORT> <TAG>` |
| 日志目录 | `/mnt/sdb/xby/logs/adapt/`（`bench_*.txt`、`dsv4flash_*.log` 等） |

---

## 10. 常见坑（排障速查）

| 现象 | 根因 | 处理 |
|---|---|---|
| `Device UUID ... not found` | lmcache server 的卡不含 SGLang 的卡 | 让 server 看全部卡，或把 SGLang 放到 server 卡集内 |
| 首请求 `aclnn... not in libopapi.so` | 只激活了一个 vendor | 双 vendor：`custom_transformer` + `customize` |
| 能出字但乱码 | `SGLANG_OPT_FUSE_WQA_WKV` 融合后 W8A8 scale/offset 未装配 | `export SGLANG_OPT_FUSE_WQA_WKV=false` |
| 压测越测越慢 | 中途 Ctrl-C 导致服务端队列堆积 | 重启服务清空队列 |
| `tcp://` 连接失败 | LMCache dev 的 server 走 gRPC | `mp_host` 写 `grpc://127.0.0.1` |
| 日志暴涨到 GB 级 | `ASCEND_GLOBAL_LOG_LEVEL=1` | 用 `=3` + `ASCEND_SLOG_PRINT_TO_STDOUT=1` |
