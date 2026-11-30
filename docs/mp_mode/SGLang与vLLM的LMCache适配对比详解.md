# SGLang 与 vLLM 的 LMCache MP 模式适配对比详解

> 面向小白。本文带你从「一条命令把推理服务跑起来」到「一次提问背后代码是怎么跑的」，
> 把 **SGLang** 和 **vLLM** 两个框架在「不带 LMCache」和「带 LMCache MP 模式」两种形态下的
> 完整流程讲清楚。
>
> **范围说明（重要）**：本文只覆盖**已经能在昇腾上跑通的两个模型**：
> - `DeepSeek-V4-Flash`（DeepSeek-V4 系列）
> - `Qwen2.5-7B-Instruct`（Qwen2.5 系列）
>
> GLM-5.3、DeepSeek-V4.1 等**尚未成功**的部分，本文**一律不写**。
> 文中出现的所有「本仓修改」都只写到「刚好能跑通上面两个模型」为止。

---

## 0. 一分钟建立概念：什么是 LMCache MP 模式

先说清楚几个词，后面所有命令都围绕它们。

| 词 | 大白话解释 |
|---|---|
| **KV cache** | 大模型算 attention 时，每个 token 会算出一份「键值（Key/Value）」。同样的前缀（比如多轮对话的历史），每来一个新问题都重算一遍很浪费。KV cache 就是把这份中间结果缓存起来复用。 |
| **LMCache** | 一个专门做 KV cache 缓存与传输的开源项目（`LMCache/LMCache` 上游 + 本仓 `LMCache-Ascend` 昇腾适配）。 |
| **MP mode** | LMCache 的一种部署形态：把「缓存」独立成一个**单独的进程** `lmcache server`，推理引擎（SGLang 或 vLLM）通过 gRPC 跟它通信，把 KV 搬进/搬出。好处是缓存进程和推理进程解耦，坏了不互相拖累。 |
| **lmcache_driven** | MP 模式下的一种传输模式：由 `lmcache server` 这一侧主导 KV 的搬运。昇腾上默认用这种。 |
| **推理引擎** | 真正跑模型、吐 token 的进程。本文对比的两种是 SGLang 和 vLLM。 |

一张图看清 MP 模式的拓扑：

```
┌─────────────────────────┐        gRPC (注册/存/取)        ┌──────────────────────────┐
│   推理引擎进程            │ ──────────────────────────────► │      lmcache server      │
│  SGLang 或 vLLM          │                                  │  独立进程，管 KV 缓存     │
│  --enable-lmcache /      │ ◄────────────────────────────── │  --supported-transfer-   │
│  --kv-transfer-config    │       (命中 token 数 / 数据块)    │    mode lmcache_driven    │
└─────────────────────────┘                                  └──────────────────────────┘
         │  真正做 prefill/decode，产出 token                         ▲ 持有 KV 池，负责块搬运
         └────────────────────────────────────────────────────────────┘
```

---

## 1. 四路流程全景对照表

本文要讲四种情况，先给一张总表，后面逐节展开：

| 场景 | 框架 | 是否带 LMCache | 启动命令关键词 | 本仓是否介入 |
|---|---|---|---|---|
| 3 | SGLang | 否（原生） | `python -m sglang.launch_server --attention-backend ascend` | 否 |
| 4 | SGLang | 是（MP） | 先 `lmcache server`，再 `launch_server --enable-lmcache --lmcache-config-file` | **是**（`lmcache_ascend` 插件 + 补丁） |
| 5 | vLLM | 否（原生） | `vllm serve` | 否 |
| 6 | vLLM | 是（MP） | 先 `lmcache server`，再 `vllm serve --kv-transfer-config ...` | **是**（`CacheBlendPatcher` + 连接器） |

---

## 2. 环境与模型约定（下文命令统一用这些）

- 容器：`sglang-test-xby`（SGLang）、`vllm-test-xby`（vLLM），均在昇腾 910 集群上。
- 模型路径：
  - Qwen2.5-7B：`/mnt/sdb/models/Qwen2.5-7B-Instruct`
  - DeepSeek-V4-Flash：`/mnt/sdb/xby/models_compat/DeepSeek-V4-Flash-0731-w8a8`
- 请求都走 OpenAI 兼容的 `POST /v1/chat/completions`。

---

## 3. 场景一：原生 SGLang（不带 LMCache）

### 3.1 启动命令

**Qwen2.5-7B（单卡，最简单）**：

```bash
python -m sglang.launch_server \
  --model-path /mnt/sdb/models/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 31001 \
  --tp-size 1 \
  --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 \
  --attention-backend ascend
```

**DeepSeek-V4-Flash（TP8，需额外 env）**：

```bash
# DeepSeek-V4 专属环境变量（详见 §7 本仓改动清单）
export SGLANG_OPT_FUSE_WQA_WKV=false          # 修 W8A8 量化 scale/offset（关键）
export SGLANG_OPT_USE_FUSED_HASH_TOPK=false   # MoE hash_topk 走 torch（NPU 无 nvcc）
export SGLANG_OPT_USE_TILELANG_MHC_PRE=false
export SGLANG_OPT_USE_TILELANG_MHC_POST=false
export SGLANG_MAMBA_CONV_DTYPE=float32

python -m sglang.launch_server \
  --model-path /mnt/sdb/xby/models_compat/DeepSeek-V4-Flash-0731-w8a8 \
  --host 127.0.0.1 --port 31007 --tp-size 8 \
  --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 --attention-backend ascend \
  --page-size 256 --max-running-requests 4 --max-total-tokens 32768 \
  --cuda-graph-backend-decode=disabled --skip-server-warmup
```

看到 `The server is fired up and ready to roll!` 即启动成功；`curl http://127.0.0.1:31001/health` 应返回 `200`。

### 3.2 一次推理请求（问模型一个问题）

```bash
curl -s http://127.0.0.1:31001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen",
       "messages":[{"role":"user","content":"你是谁？请用一句话介绍自己。"}],
       "max_tokens":64,"temperature":0}'
```

正常输出（Qwen2.5-7B 实测）：

```
我是Qwen，由阿里云开发的大型语言模型，很高兴为您服务。
```

### 3.3 代码调用链：谁先执行、然后调谁

一次「启动 + 提问」在**没有 LMCache**时，SGLang 内部大致这样走（自上而下）：

```
① python -m sglang.launch_server
        │  入口模块 sglang.srt.entrypoints.http_server
        ▼
② 解析参数 → 构建 ModelRunner（model_runner.py）
        │  init_memory_pool()：在 NPU 上申请 KV 池内存（NPUMHATokenToKVPool）
        ▼
③ 起 FastAPI HTTP 服务，注册路由：
        /health、/generate、/v1/chat/completions ...
        ▼
④ 用户 curl 请求到达 → tokenizer_manager 把文本切成 token ids
        ▼
⑤ Scheduler（调度器）把请求排队，分配 KV 页（page/slot）
        ▼
⑥ ModelRunner.forward() 真正跑模型：
        └─ 逐层 forward：attention / mamba / MoE → logits
        ▼
⑦ Sampler 按 logits 采样出下一个 token
        ▼
⑧ 新 token 送回 Scheduler → 判断是否结束；未结束则回到 ⑥ 继续 decode
        ▼
⑨ 结束 → tokenizer 把 token ids 还原成文本 → HTTP 返回
```

**要点**：这一路上**没有任何 LMCache 的代码参与**，就是 SGLang 原生推理。

---

## 4. 场景二：SGLang + LMCache MP 模式

### 4.1 第一步：启动 `lmcache server`（缓存服务器）

```bash
# 看 16 张卡；缓存分块 256 token；L1 缓存 20 GB；昇腾用 lmcache_driven
CARDS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
MP_PORT=5701

lmcache server \
  --host 127.0.0.1 --port 5701 \
  --chunk-size 256 \
  --l1-size-gb 20 \
  --eviction-policy LRU \
  --supported-transfer-mode lmcache_driven
```

看到 `LMCache cache server is running...` 即成功。`ss -ltnp | grep 5701` 确认端口在监听。

> 关键约束：**lmcache server 能看到的卡，必须覆盖下面 SGLang 用到的卡**，否则注册 KV 池时会报 `Device UUID ... not found`。

### 4.2 第二步：启动 SGLang（带 LMCache MP）

```bash
python -m sglang.launch_server \
  --model-path /mnt/sdb/models/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 31002 \
  --tp-size 1 \
  --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 \
  --attention-backend ascend \
  --enable-lmcache \
  --lmcache-config-file /mnt/sdb/xby/scripts/lmcache_mp.yaml
```

`lmcache_mp.yaml` 里写的是 `lmcache server` 的地址（`mp_host: grpc://127.0.0.1`、`mp_port: 5701`、`chunk_size: 256`）。

DeepSeek-V4 的 MP 启动同理，只是额外带上 §3.1 的 DSV4 env，并先执行一次本仓的模型补丁：

```bash
python -m lmcache_ascend.integration.patch.sglang.npu_model_compat   # 打 DSV4 源码补丁（幂等）
```

### 4.3 一次推理请求

和原生完全一样：

```bash
curl -s http://127.0.0.1:31002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen",
       "messages":[{"role":"user","content":"你是谁？请用一句话介绍自己。"}],
       "max_tokens":64,"temperature":0}'
```

MP 模式下日志里能看到每个 TP rank 打印 `UnifiedLMCacheMPConnector initialized succeed`。

### 4.4 代码调用链：本仓在哪里介入

这是本文重点。带 LMCache MP 后，链路上**多出本仓 `lmcache_ascend` 的介入点**（★ 标记）：

```
【安装期：pip install -e . 时】
setup.py run_patches()
        └─► run_integration_patches()（integration/patch/apply_patch.py）
              └─► SglangPatcher.apply_all()（integration/patch/sglang/sglang_patch.py）
                    ★ 往 SGLang 源码的 init_memory_pool 里注入一段代码：
                      当 --attention-backend ascend 且 --enable-lmcache 时，
                      执行「import lmcache_ascend」

【运行期：python -m sglang.launch_server --enable-lmcache --attention-backend ascend】
① launch_server → ModelRunner.init_memory_pool()
        │  ★ 命中上面注入的代码 → import lmcache_ascend
        ▼
② lmcache_ascend/__init__.py 被 import，依次武装：
        ├─ _patch_shape_desc_factory()      ★ 重绑 KV 描述符结构体（防 32 字节截断）
        ├─ _patch_sglang_unified_layout_relay()  ★ 在 lmcache server 进程里生效
        └─ _patch_sglang_npu_pool_views()   ★ 安装 DeepSeek-V4 的三个池视图补丁
        ▼
③ Scheduler 建 KV 池（NPUMHATokenToKVPool）
        ▼
④ 构造 UnifiedLMCacheMPConnector（LMCache 客户端）
        │  ★ sglang_adapter.py：local_rank ↔ global_rank 映射 + TP>1 时
        │     torch.cuda.synchronize() 后再 all_reduce，防 HCCL 死锁
        ▼
⑤ 连接器通过 gRPC 连 lmcache server，注册 KV 池
        │  ★ unified_layout_relay.py：把逐层 4-D 张量重排成昇腾内核要的
        │     「格式 16（K/V 分量）/ 格式 17（平面）」元组
        │  ★ shape_desc_factory.py：传入插件版 PageBufferShapeDesc
        ▼
⑥ 一次请求进来：
        Scheduler → 检查是否命中缓存（lookup）
          ├─ 命中：lmcache server 把 KV 块搬回，跳过对应 prefill（TTFT 下降）
          └─ 未命中：正常 prefill → 把 KV 块存到 lmcache server（store）
        ▼
⑦ decode 产出 token → 返回（与原生一致）
```

**一句话总结**：MP 模式本质是「把引擎侧的 KV 内存布局，翻译成缓存服务器侧昇腾搬运内核期望的格式」，再做**零拷贝**搬运；本仓负责的就是②~⑤这几个翻译与对齐点。

---

## 5. 场景三：原生 vLLM（不带 LMCache）

> 本节按本仓对 vLLM-Ascend 的理解来写。

### 5.1 启动命令

```bash
vllm serve /mnt/sdb/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --port 8900
```

vLLM-Ascend 会自动识别 NPU 并走 Ascend 后端（无需像 SGLang 那样显式 `--attention-backend ascend`）。
看到 `INFO: Uvicorn running on ...` 即启动成功。

### 5.2 一次推理请求

```bash
curl -s http://127.0.0.1:8900/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen",
       "messages":[{"role":"user","content":"你是谁？请用一句话介绍自己。"}],
       "max_tokens":64,"temperature":0}'
```

### 5.3 代码调用链

```
① vllm serve → vllm.entrypoints.openai.api_server
        │  解析 EngineArgs / AsyncEngineArgs
        ▼
② 启动 vLLM 引擎（V1），加载 vllm_ascend 平台插件
        ▼
③ Worker.load_model()
        └─► model_runner 逐层加载模型权重（Qwen2.5）
        ▼
④ 起 FastAPI（/v1/chat/completions 等）
        ▼
⑤ 请求 → tokenizer → 调度器 → model forward（prefill/decode）→ sampler → 输出
```

要点：原生 vLLM 同样**没有 LMCache 参与**。

---

## 6. 场景四：vLLM + LMCache MP 模式

### 6.1 第一步：启动 `lmcache server`

```bash
lmcache server \
  --chunk-size 128 \
  --l1-size-gb 50 \
  --eviction-policy LRU
```

（昇腾上传输模式默认 `lmcache_driven`，vLLM 侧无需额外配置。）

### 6.2 第二步：启动 vLLM（带 LMCache MP）

```bash
vllm serve /mnt/sdb/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 40960 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --no-enable-prefix-caching \
  --port 8900 \
  --kv-transfer-config '{
    "kv_connector": "LMCacheMPConnector",
    "kv_role": "kv_both"
  }'
```

每个 worker 成功时会打印 `Creating transfer context (device_type=npu, mode=lmcache_driven)`。

### 6.3 一次推理请求

```bash
curl -s http://127.0.0.1:8900/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen",
       "messages":[{"role":"user","content":"你是谁？请用一句话介绍自己。"}],
       "max_tokens":64,"temperature":0}'
```

### 6.4 代码调用链：本仓在哪里介入

```
【安装期：pip install -e . 时】
setup.py run_patches()
        └─► run_integration_patches()（apply_patch.py）
              └─► CacheBlendPatcher.apply_all()（integration/patch/vllm/cacheblend_patch.py）
                    ★ 补丁 vllm_ascend.worker.worker：
                        - 注入 VLLMModelTracker.register_model(...)（模型跟踪）
                        - 提前 ensure_kv_transfer_initialized(...)（KV 传输初始化）
                    ★ 补丁 vllm_ascend.ops.rotary_embedding：RoPE 走 _npu_rotary_embedding

【运行期：vllm serve --kv-transfer-config '{"kv_connector":"LMCacheMPConnector",...}'】
① vllm serve → 解析 --kv-transfer-config
        ▼
② vLLM KV 连接器框架按 kv_connector 名字加载「LMCacheMPConnector」（上游 LMCache 提供）
        │  ★ 本仓 lmcache_ascend/integration/vllm/ 下提供 Ascend 变体连接器
        │     （LMCacheAscendConnectorV1Dynamic / V1Impl）
        ▼
③ Worker.load_model()
        │  ★ 命中 CacheBlendPatcher 注入的 VLLMModelTracker.register_model + ensure_kv_transfer_initialized
        ▼
④ 连接器连 lmcache server，注册 KV 块
        ▼
⑤ 请求 → 调度器 → 连接器 start_load_kv()/save_kv() 做 KV 存取 → model forward → 输出
```

---

## 7. SGLang vs vLLM 适配对比总结

### 7.1 启动方式差异

| 维度 | SGLang | vLLM |
|---|---|---|
| 原生启动 | `python -m sglang.launch_server --attention-backend ascend` | `vllm serve`（Ascend 后端自动识别） |
| 挂 LMCache MP | `--enable-lmcache --lmcache-config-file xx.yaml` | `--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both"}'` |
| 缓存服务 | 同一个 `lmcache server`（gRPC） | 同一个 `lmcache server`（gRPC） |
| 本仓注入方式 | `SglangPatcher` 往 `init_memory_pool` 注入 `import lmcache_ascend` | `CacheBlendPatcher` 往 `vllm_ascend.worker.worker` 注入模型跟踪 + KV 初始化 |

### 7.2 本仓适配改动差异（只列到 DSV4 + Qwen2.5B 能跑）

| 层 | SGLang 侧本仓改动 | vLLM 侧本仓改动 |
|---|---|---|
| 激活注入 | `sglang_patch.py`（注入 import）+ `__init__.py`（武装三个补丁） | `cacheblend_patch.py`（worker 模型跟踪 + RoPE） |
| KV 布局翻译 | `unified_layout_relay.py`（16/17 格式）+ `npu_pool_views.py` | 连接器 `vllm_v1_adapter.py`（沿用上游 V1 连接器语义） |
| 描述符结构体 | `shape_desc_factory.py`（防 32B 截断） | 无（vLLM 侧结构体上游已兼容） |
| 并行 rank 映射 / 死锁 | `sglang_adapter.py`（local↔global rank + 同步） | 无（vLLM V1 连接器框架已处理） |
| DSV4 模型算子补丁 | `npu_model_compat.py` 的 DSV4 5 处 + DSV4 专属 env | 无需（vLLM-Ascend 自带 CANN 预编译算子） |

### 7.3 为什么 vLLM 没遇到 SGLang 那套算子问题（关键结论）

- SGLang 在昇腾上跑 DeepSeek-V4 时，**部分前向算子（mHC、MoE hash_topk 等）需要依赖 Triton 或缺失的 CANN 算子**，本仓才需要 `npu_model_compat.py` 用 env 门控的 torch 参考实现去兜底，并激活双 vendor 自定义算子包。
- vLLM-Ascend 的镜像**自带 CANN 预编译算子（KDA/DSA/sparse 等）**，模型前向不需要 Triton 现场编译，所以 vLLM 侧本仓**不需要**这类模型算子补丁，只需 KV 连接器 + worker 模型跟踪的适配。

---

## 8. 本仓「刚好跑通 DeepSeek-V4 + Qwen2.5B」所需的改动清单

> 这是你 MR 里应该保留的部分；GLM/V4.1 相关一律不在此列。

### 8.1 Qwen2.5-7B（标准模型，MP 直接可用）

| 文件 | 作用 |
|---|---|
| `lmcache_ascend/integration/patch/sglang/sglang_patch.py` | 注入 `import lmcache_ascend` |
| `lmcache_ascend/__init__.py` | 激活 `_patch_shape_desc_factory` / `_patch_sglang_unified_layout_relay` / `_patch_sglang_npu_pool_views` |
| `lmcache_ascend/integration/sglang/unified_layout_relay.py` | K/V → 格式 16/17 重排 |
| `lmcache_ascend/integration/shape_desc_factory.py` | 重绑描述符结构体 |
| `lmcache_ascend/integration/sglang/sglang_adapter.py` | rank 映射 + HCCL 死锁修复 |

### 8.2 DeepSeek-V4（额外需要以下）

**代码**：

| 文件 | 补丁 | 作用 |
|---|---|---|
| `npu_pool_views.py` | `install_dsv4_full_page_fold` | C4 多维池 `(257,32,1,512)` 零拷贝压成 2-D |
| `npu_pool_views.py` | `install_dsv4_skip_request_scoped` | 按页数过滤侧车池，剔除 C128 独立地址空间 |
| `npu_pool_views.py` | `install_dsv4_validate_flatten` | dim>2 连续张量 reshape 成 2-D |
| `npu_model_compat.py` | `_patch_dsv4_hc_pre` | hc_pre 可切 torch |
| `npu_model_compat.py` | `_patch_conv_dtype` | conv1d dtype 统一 |
| `npu_model_compat.py` | `_patch_dsv4_hc_sinkhorn_torch` | sinkhorn 纯 torch 兜底 |
| `npu_model_compat.py` | `_patch_dsv4_mhc_combine_torch` | mhc_combine 纯 torch 兜底 |
| `npu_model_compat.py` | `_patch_dsv4_npu_hc_post` | npu_hc_post → torch 兜底 |

**环境变量**（非代码，写进启动脚本）：

```bash
# 双 vendor 自定义算子（custom_transformer + customize）都激活
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:$LD_LIBRARY_PATH"

export SGLANG_OPT_FUSE_WQA_WKV=false           # ★ 修 W8A8 scale/offset（关键）
export SGLANG_OPT_USE_FUSED_HASH_TOPK=false    # MoE hash_topk 走 torch
export SGLANG_OPT_USE_TILELANG_MHC_PRE=false
export SGLANG_OPT_USE_TILELANG_MHC_POST=false
export SGLANG_MAMBA_CONV_DTYPE=float32
```

---

## 9. 环境变量 / 开关速查（仅 DSV4 + Qwen 相关）

| 变量 | 作用 | 模型 |
|---|---|---|
| `SGLANG_OPT_FUSE_WQA_WKV=false` | 不融合 wq_a+wkv，修 W8A8 scale/offset 乱码 | DeepSeek-V4 |
| `SGLANG_OPT_USE_FUSED_HASH_TOPK=false` | MoE hash_topk 走 torch（NPU 无 nvcc） | DeepSeek-V4 |
| `SGLANG_OPT_USE_TILELANG_MHC_PRE/POST=false` | 不用 TileLang mHC | DeepSeek-V4 |
| `SGLANG_MAMBA_CONV_DTYPE=float32` | conv1d dtype | DeepSeek-V4 |
| `ASCEND_CUSTOM_OPP_PATH=$V1:$V2` | 双 vendor 算子激活 | DeepSeek-V4 |
| `ASCEND_GLOBAL_LOG_LEVEL=3` | 降日志级别，防写满盘 | 通用 |

---

## 10. 一图总结

```
                 ┌──────────── 推理引擎 ────────────┐
                 │                                 │
   原生           │  SGLang:  launch_server          │
   (无 LMCache)   │  vLLM:    vllm serve             │
                 │                                 │
   ──────────────┼─────────────────────────────────┤
                 │  加上「缓存」                     │
   带 LMCache MP  │  + lmcache server (gRPC)         │
                 │  + SGLang --enable-lmcache        │
                 │     ★ SglangPatcher → import lmcache_ascend
                 │     ★ unified_layout_relay + npu_pool_views + shape_desc_factory
                 │  + vLLM --kv-transfer-config      │
                 │     ★ CacheBlendPatcher → worker 模型跟踪 + RoPE
                 │     ★ LMCacheMPConnector 连接器
                 └─────────────────────────────────┘
```

**结论**：两套框架的 MP 模式拓扑一致（独立 `lmcache server` + gRPC），差异在于
「怎么把引擎的 KV 布局对齐到昇腾搬运内核」——SGLang 侧本仓做了较多 KV 布局翻译与 DSV4 算子兜底，
vLLM 侧因自带 CANN 预编译算子，本仓只需连接器 + worker 模型跟踪的轻量适配。
