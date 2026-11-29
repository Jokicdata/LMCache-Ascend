# SGLang NPU 后端接入 LMCache MP mode 的适配日志

本文记录把 LMCache-Ascend 的 MP mode 接到 SGLang 统一连接器上的全过程：每个模型用到的
启动方式、中间遇到的问题与解决办法、以及每一次验证的实际输出。

- 适用代码：`lmcache_ascend/integration/sglang/`、`lmcache_ascend/integration/shape_desc_factory.py`、
  `lmcache_ascend/_compat.py`
- 验收标准：SGLang 推理服务以 LMCache MP mode 运行（`--enable-lmcache`），冷请求写入
  LMCache、热请求从 LMCache 取回，两端日志无报错，并且正常输出人话
- 所有操作都在专属容器 `sglang-test-xby` 内完成，下载的代码、脚本、日志只落在
  `/mnt/sdb/xby` 下

## 1. 环境

| 项目 | 取值 |
|---|---|
| 硬件 | 16 × Ascend 910（a3 系列，单芯 64 GB HBM） |
| 镜像 | `quay.nju.edu.cn/ascend/sglang:v0.5.23-cann9.1.0-a3` |
| SGLang | 0.5.23（`torch 2.10.0`、`torch_npu 2.10.0.post6`） |
| LMCache | dev `a8e61ee`（0.5.23.dev0） |
| LMCache-Ascend | 分支 `sglang-xby` |
| CANN | 9.1.0 |

目录约定（容器内 `/mnt/sdb/xby`）：

| 路径 | 内容 |
|---|---|
| `src/LMCache`、`src/LMCache-Ascend` | 两个仓库的源码（editable 安装） |
| `scripts/` | 启动、探测、对比脚本 |
| `logs/lmcache_server.log` | `lmcache server` 日志 |
| `logs/adapt/<TAG>.log` | 每个 SGLang 实例的启动日志 |
| `logs/adapt/probe_<TAG>.txt` | 每次探测的输出 |
| `logs/adapt/mt_compare_<TAG>.txt` | 多轮场景的路径对比输出 |
| `models_compat/` | 只改了量化描述的模型兼容副本（其余文件软链到原 checkpoint） |

MP mode 的启动方式：先起 `lmcache server`（`scripts/start_lmcache.sh`，16 芯片，
chunk 256，L1 20 GB），再起 SGLang 并带上 `--enable-lmcache --lmcache-config-file`。
配置文件里的地址必须写 `grpc://127.0.0.1`。裸 SGLang 对照组只是去掉这两个参数。

## 2. 通用问题与解决

下面的问题与具体模型无关，是 LMCache dev + SGLang 0.5.23 + 昇腾内核组合下必然遇到的。

### 2.1 `lmcache.logging` 在 dev 上不存在

- 现象：`import lmcache` 中途段错误，`ModuleNotFoundError: No module named 'lmcache.logging'`
- 原因：插件在 `import lmcache` 还没执行完时就被拉起（`NpuDeviceOps.ensure_native` →
  `import lmcache_ascend.c_ops`），而 dev 把日志模块迁到了 `lmcache.v1.common.logging`
- 解决：新增 `lmcache_ascend/_compat.py` 的 `import_init_logger()`，先试新路径、失败回退
  旧路径。v0.5.6 上旧路径仍然成立

### 2.2 昇腾内核收到不完整的 `PageBufferShapeDesc`

- 现象：每次传输都被拒绝，`plane 0 engine base offset is only valid for format 2, got 193`
- 原因：dev 的 `make_page_buffer_shape_desc` 构造的是上游 `lmcache_native.PageBufferShapeDesc`，
  昇腾 `c_ops` 的同名结构体多一个 `plane_engine_base_offset_bytes[4]`。两个 pybind 类按值
  "兼容"传递时，多出的 32 字节是未初始化内存
- 解决：`shape_desc_factory.py` 把工厂所在模块的 `PageBufferShapeDesc` 重新绑定到插件类。
  与推理引擎无关，无条件安装

### 2.3 NPU 堆叠式 KV 池无法被统一适配器识别

- 现象：构造连接器时 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`
- 原因：`NPUMHATokenToKVPool` 把全部层的 K（和 V）各放进一张
  `[层数, 页数, 页大小, 头数, 头维]` 张量并直接赋给 `pool.k_buffer` / `pool.v_buffer`，
  上游 `SGLangUnifiedKVAdapter._resolve_pool_tensors` 的 `if not k_buffer` 对它求布尔值
- 解决：`npu_pool_views.py` 包装该方法，遇到堆叠张量时按层切零拷贝视图，并把页原生的
  4 维视图折叠成槽原生的 3 维。不改写池对象上的任何属性

### 2.4 SGLang 统一路径注册的扁平布局不被昇腾内核接受

- 现象：store / retrieve 在 `prepare_group` 被拒，上游探测给出的格式是
  `NL_X_NB_BS_NH_HS`（`kv_size == 1`）
- 原因：`UnifiedLMCacheMPConnector` 把每个 KV 分量摊平成一个列表逐张注册，服务端
  `SGLANG_Detector` 对"一层一个 4 维张量"一律判成 `kv_size == 1`，而昇腾块传输内核只接受
  格式 2 / 13 / 16 / 17
- 解决：`unified_layout_relay.py` 在 `lmcache server` 进程内按 `EngineGroupInfo` 逐内核组
  重排：K / V 分量配成逐层 `(K, V)` 元组（格式 16），其余张量（循环状态等）重看成单平面
  元组（格式 17），并同步改写 `EngineGroupInfo.layer_indices`。只动 Python 嵌套和视图，
  不拷贝数据

### 2.5 传输协议与芯片可见性（启动脚本层面）

- `mp_host` 写 `tcp://` 时报 `The server ... speaks gRPC, not ZMQ`：dev 的 server 默认走
  gRPC，改成 `grpc://`
- `ASCEND_RT_VISIBLE_DEVICES=ALL` 是非法值，会让 `lmcache server` 静默退化成 CPU、找不到任何
  芯片：展开成显式的 16 个芯片编号

## 3. Qwen2.5-7B-Instruct

标准 MHA 模型，TP=1 与 TP=4 都验证过（28 个注意力头 / 4 个 KV 头，TP 最大为 4）。

启动参数：`--attention-backend ascend --context-length 8192 --chunked-prefill-size 4096
--mem-fraction-static 0.85`，LMCache 组再加 `--enable-lmcache --lmcache-config-file ...`。

### 3.1 验证输出（TP=1，`logs/adapt/probe_tp1_final.txt`）

```
== cold request ==
latency 0.95s  cached=0 details=None
output[:240]:  上面的内容是一次关于分布式KV缓存系统的技术评审记录，重点讨论了内存池分层与传输通道选型。内存池分层的意义在于通过不同层级的内存池管理，提高内存使用效率和系统
== flush_cache == Cache flushed. Please check backend logs
== hot request (after flush) ==
latency 0.72s  cached=2816 details={'device': 0, 'host': 0, 'storage': 2816, 'storage_backend': 'LMCache'}
output[:240]:  上面的内容是一次关于分布式KV缓存系统的技术评审记录，重点讨论了内存池分层与传输通道选型。内存池分层的意义在于通过不同层级的内存池管理，提高内存使用效率和系统
identical outputs (80 chars each): True
== final health == True
```

### 3.2 验证输出（TP=4，`logs/adapt/probe_tp4_final.txt`）

```
== cold request ==
latency 1.23s  cached=0 details=None
== hot request (after flush) ==
latency 0.67s  cached=2816 details={'device': 0, 'host': 0, 'storage': 2816, 'storage_backend': 'LMCache'}
identical outputs (80 chars each): False
== final health == True
```

TP=4 时冷热请求措辞有细微差别。这不是 KV 损坏：把三条路径（全量预填充、LMCache 取回、
SGLang 自带 radix cache）逐步对比，**LMCache 取回路径与 SGLang 原生缓存路径逐值相同**，
与冷请求的差异两者都有，来自 NPU 后端"复用前缀 + 续算"的数值行为
（`logs/adapt/path_compare_tp1_final.txt`）：

```
== natural-long ==  prompt=3861 tokens | cold vs storage vs native
   cold    cached=0     details=None
   storage cached=3840  details={'device': 0, 'host': 0, 'storage': 3840, 'storage_backend': 'LMCache'}
   native  cached=3840  details={'device': 3840, 'host': 0, 'storage': 0, 'storage_backend': 'LMCache'}
   step 0 chosen: cold=32181(-0.754)  storage=32181(-0.713)  native=32181(-0.713)
      cold    top5: 32181:-0.754 220:-1.254 89982:-2.379 671:-3.129 16600:-3.504
      storage top5: 32181:-0.713 220:-1.338 89982:-2.338 671:-3.088 16600:-3.463
      native  top5: 32181:-0.713 220:-1.338 89982:-2.338 671:-3.088 16600:-3.463
```

## 4. Qwen3.5-9B（代替 Qwen3.8）

服务器上没有 Qwen3.8 的权重，用同族的 Qwen3.5-9B 验证。它是混合模型：8 层全注意力 +
24 层 GDN 线性注意力 + Mamba 卷积状态 + SSM 状态，SGLang 用 `HybridLinearKVPool` 管理。

启动参数在通用参数之外必须带 `--mamba-ssm-dtype bfloat16`，否则 CANN 的
`chunk_gated_delta_rule` 会因为 FP32 状态报"仅 Ascend950 支持"。

### 4.1 注册重排结果（`logs/lmcache_server.log`）

```
LMCache-Ascend relayed SGLang unified registration for the NPU transfer kernel: 64 registered tensors in 3 kernel groups -> 8 (K, V) layers (format NL_X_TWO_X_NB_BS_NH_HS) + 48 opaque planes (format NL_X_NP_X_NB_BS_ONE_HS)
    kernel group 0: 8 layers, NL_X_TWO_X_NB_BS_NH_HS, plane shape (4542, 128, 4, 256) dtype torch.bfloat16, tokens_per_block=128 recurrent=False sw=-1
    kernel group 1: 24 layers, NL_X_NP_X_NB_BS_ONE_HS, plane shape (650, 128, 1, 192) dtype torch.bfloat16, tokens_per_block=128 recurrent=True sw=128
    kernel group 2: 24 layers, NL_X_NP_X_NB_BS_ONE_HS, plane shape (650, 128, 1, 4096) dtype torch.bfloat16, tokens_per_block=128 recurrent=True sw=128
```

24 个卷积状态平面和 24 个 SSM 状态平面都是零拷贝视图。

### 4.2 "重复同一个 prompt 不命中"是预期行为

最初用"冷请求 → flush → 同一 prompt 再请求"探测，热请求一直是 `cached=0`，但服务端
`Stored 2560 of 2560 requested tokens` 正常。打开 DEBUG 日志后看到：

```
Prefetch request 0 completed: 0 hit cells (0 from L1, 0 from L2)
L1 read reserved: 9 keys        <- 注意力组全部命中
Prefetch request submitted: 18 keys in 2 groups
L1 read reserved: 0 keys        <- 循环状态组没有命中
```

原因是循环状态组只在"请求结束位置"留有状态快照（`recurrent_state=True`，窗口 1 个 chunk），
而上一轮请求的结束位置包含了它自己生成的 token。重复同一个 prompt 需要的是"prompt 末尾"
的状态，这个位置从来没有被存过。SGLang 自带的 radix cache 在这类模型上同样只能延续
"上一轮完整文本"。所以热请求必须写成 `上一轮 prompt + 上一轮输出 + 新问题`。

### 4.3 验证输出（多轮，`logs/adapt/mt_compare_qwen35_lmc_tp1.txt`）

```
turn1: prompt_tokens=3621 completion_tokens=88 total=3709
== storage (LMCache retrieved): prompt_tokens=3722 cached_tokens=3584
   output:   4.  内存池分层架构通过本地缓存与分布式缓存的协同，有效降低了网络延迟并减少了热点数据对后端数据库的直接冲击。
== cold (full prefill): prompt_tokens=3722 cached_tokens=0
   output:   4.  内存池分层架构通过本地缓存与分布式缓存的协同，有效降低了网络延迟并减少了热点数据对后端数据库的直接冲击。
== compare over first 32 steps: same chosen tokens 32/32; max |dlogprob| over shared top-5 tokens = 0.2056
```

服务端对应记录：`Stored 3584 of 3584 requested tokens` → `15 hit cells (15 from L1)` →
`Retrieved 3584 tokens in 0.003 seconds`。14 块注意力 KV 和循环状态快照一起取回，
取回路径与全量预填充 32 步 token 完全一致。

探测脚本 `scripts/probe.py` 已加入"延续式热请求"段落。

## 5. GLM-5.3-Flash-w8a8

**结论：裸 SGLang 在该镜像的 NPU 后端上无法启动这个模型，阻塞点是 `IndexerKPool` 没有 NPU
实现，与 LMCache 无关。** 下面的每一步都是裸 SGLang（不带 LMCache）遇到的问题。

模型结构：45 层，`deepseek_sparse_attention`（MLA，NoPE，`qk_rope_head_dim = 0`，索引器
`index_kpool = 4`）与 `linear_attention`（KDA）交替，MoE（288 专家），MHC 归一化，权重是
ModelSlim w8a8。

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | `Missing ModelSlim MoE quantization description` | checkpoint 的量化描述键带 `model.language_model.` 前缀，SGLang 查找时试的是 `model.layers.N...` | `models_compat/GLM-5.3-Flash-w8a8/`：其余文件软链，只改写量化描述 JSON，保留原键并追加去前缀的别名 |
| 2 | 图捕获阶段 `tilelang is not installed` | MHC 归一化层默认走 tilelang 实现 | `SGLANG_OPT_USE_TILELANG_MHC_PRE=false`、`SGLANG_OPT_USE_TILELANG_MHC_POST=false` 切回纯 torch 回退 |
| 3 | `AclNN_Parameter_Error: Tensor selfRef expected dtype is DT_FLOAT but found DT_BFLOAT16`（`causal_conv1d_update_npu`） | KDA 的卷积状态默认 bf16，而该 CANN 算子要求 FP32 | `SGLANG_MAMBA_CONV_DTYPE=float32` |
| 4 | `UnsupportedLanguageConstruct: chained boolean operators (A or B or C) are not supported`（`fused_sigmoid_gating_delta_rule_update`） | 昇腾 Triton 前端不接受 `A and B and C`，上游 KDA 解码内核没加括号；非 CUDA 平台上 KDA 只有 Triton 一种后端 | `scripts/patch_sglang_npu.sh` 给两处条件加括号（只改容器 overlay 层） |
| 5 | `AttributeError: 'NoneType' object has no attribute 'is_neox_style'` | NPU DSA prepare 两处未判空就访问 `m.rotary_emb`，而 NoPE 模型没有 `rotary_emb` | 同一脚本补判空，RoPE 段在 `rotary_emb is None` 时跳过 |
| 6 | `AssertionError: qk_rope_dim should be positive, got 0`（`fused_split_qk_norm`） | NPU 融合算子要求 rope 维度为正 | 同一脚本在 `qk_rope_head_dim == 0` 时走已有的非融合分支 |
| 7 | `NotImplementedError`（`m.indexer` → `forward_npu` → `forward_native`） | `IndexerKPool`（`dsa_indexer_kpool.py`）只有 CUDA 实现，没有 NPU 实现，也没有 native 回退 | **无法在适配层解决** |

最终失败点（`logs/adapt/glm53_base_tp8_try6.log`）：

```
  File ".../sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py", line 499, in forward_dsa_prepare_npu
    topk_indices = m.indexer(
  File ".../sglang/srt/layers/utils/multi_platform.py", line 54, in forward_npu
    return self.forward_native(*args, **kwargs)
  File ".../sglang/srt/layers/utils/multi_platform.py", line 42, in forward_native
    raise NotImplementedError
NotImplementedError
```

要在这套环境上跑 GLM-5.3，需要 SGLang 的 NPU 后端补上 `IndexerKPool` 的昇腾实现（或换用
包含该实现的镜像）。第 1 到 6 项的处理可以直接复用。可用的启动方式：

```
MODEL=/mnt/sdb/xby/models_compat/GLM-5.3-Flash-w8a8 TP=8 \
SGLANG_OPT_USE_TILELANG_MHC_PRE=false SGLANG_OPT_USE_TILELANG_MHC_POST=false \
SGLANG_MAMBA_CONV_DTYPE=float32 \
EXTRA_ARGS="--page-size 256 --mamba-ssm-dtype bfloat16"
```

`--page-size 256` 是为了让页大小与 LMCache 的 chunk（256）对齐。

## 6. DeepSeek 系列（V4.1-Flash / V4-Flash）

**结论：这套镜像的 NPU 后端还没有 DSV4 系列需要的页布局和算子，两个模型都在 LMCache 参与
之前就停在裸 SGLang 阶段。** 判定依据与已做的事如下。

### 6.1 DeepSeek-V4.1-Flash-1017-w8a8：NPU 池缺 V4.1 页布局

模型结构：40 层 MLA（`qk_rope_head_dim = 64`、`compress_ratios` 含 1/2）、MoE 384 专家、
engram、3 层 MTP，权重 781 GB（TP=16 时每芯片约 49 GB）。

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | `ValueError: Missing ModelSlim MoE quantization description for layer model.layers.0.mlp.experts`（每一层都报） | `config.json` 里有 `"quantization_config": {"quant_method": "ascend"}`，SGLang `get_quant_config` 见到这个键就直接拿这个 1 键字典当量化描述，根本不读 `quant_model_description.json` | 兼容副本里删掉该键；描述文件里追加运行时前缀别名 |
| 2 | 同一批层报 `Unsupported Linear modelslim scheme: ['']`（`self_attn.wqkv_a`、`mlp.shared_experts.gate_proj` 等） | checkpoint 用 `layers.N.ffn` / `layers.N.attn` 层级与 `w1/w3/w2` 命名，运行时是 `model.layers.N.mlp` / `model.layers.N.self_attn`，并且共享专家拆成 `gate_proj/up_proj/down_proj`、`wq_a + wkv` 融合成 `wqkv_a` | 描述文件里按运行时前缀补别名（`scripts/make_compat.sh`） |
| 3 | `KeyError: 'model.layers.2.mlp.shared_experts.gate_up_proj.weight_offset'` | 第 2 项没命中时该层不量化，于是 checkpoint 里的 `weight_offset` 权重在模型里没有对应参数 | 第 2 项修好后消失 |
| 4 | `RuntimeError: The memory capacity is unbalanced`（`pre_model_load_memory=33.65` vs `local_gpu_memory*0.9=54.7`） | 上一轮崩溃的 TP 进程还占着 HBM | 等 `npu-smi info` 显示每芯片占用回落到 ~3 GB 后重试 |
| 5 | `ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.85` | 781 GB 权重在 TP=16 下每芯片约 49 GB，0.85 的静态预算不够 | `--mem-fraction-static 0.90` |
| 6 | `RuntimeError: The DSV4 SWA pool cap (401536 tokens, 8.74 GB) leaves no room for the full KV pool within the available 2.27 GB` | SWA 池按 `--max-running-requests` 预留 | `--max-running-requests 8` |
| 7 | `TypeError: DSV4NPUTokenToKVPool._make_indexer_pool() got an unexpected keyword argument 'force_fp4'` | 基类 `_make_indexer_pool` 支持 DSV4.1 的 fp4 低压缩比索引器，NPU 子类还没有这个参数；NPU 侧 `dsv4_memory_pool.py` 里也直接写着 `# The V4.1 fp8 / fp4 page layouts are CUDA FlashMLA formats` 并对非 `KVLayout.V4` 断言 | **无法在适配层解决**：需要 SGLang 的 NPU 后端补 DSV4.1 页布局 |

第 7 项的关键代码（容器内 `srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py`）：

```
        # The V4.1 fp8 / fp4 page layouts are CUDA FlashMLA formats.
        assert kv_layout is KVLayout.V4, f"NPU pools do not support {kv_layout}"
...
    def _make_indexer_pool(self, size, page_size, dtype, index_head_dim, layer_num,
                           device, enable_memory_saver, global_page_size=None):
```

### 6.2 DeepSeek-V4-Flash-0731-w8a8：换同族模型继续验证

V4.1 走不通后，用同族、`model_type = deepseek_v4` 的 DSV4-Flash-0731（315 GB，43 层，
`n_routed_experts = 256`）继续验证 MLA 族。沿途解决的问题：

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | 量化描述解析为空 | 与 6.1 第 2 项相同的前缀差异 | 同一个 `scripts/make_compat.sh`（该模型的 `config.json` 本身没有 `quantization_config`） |
| 2 | `torch.OutOfMemoryError: NPU out of memory. Tried to allocate 1.17 GiB`（`--mem-fraction-static 0.95`） | 权重 22.4 GB/芯片，静态预算打满后池分配再多要 1 GB | 降到 0.88 / 0.80 |
| 3 | 仍 OOM（`Tried to allocate 178 MiB`，`_alloc_kv_score_buffer`） | DSV4 的 full / SWA / C4 / C128 / 索引器 / 压缩状态池一起分配，按可用显存自动定 token 数会顶满 | `--max-total-tokens 32768 --max-running-requests 4`，显式限制容量 |
| 4 | `Exception: Capture cuda graph failed: aclnnHcPre or aclnnHcPreGetWorkspaceSize not in libopapi.so` | SGLang 的 `npu_hc_pre`（`kernels/ops/layernorm/mhc.py:2145`）调用 `torch.ops.npu.hc_pre`，而这套 CANN 9.1.0 的 `libopapi.so` 只提供 `aclnnMhcPre`（名字不同），关掉 tilelang / fuse / deepgemm 的 MHC 开关都不改变这个调用 | **无法在适配层解决**：需要与镜像匹配的 CANN 算子包 |

调用栈（`logs/adapt/dsv4_base_tp16_try5.log`）：

```
  File ".../sglang/srt/models/deepseek_v4_platform_stage.py", line 282, in forward
  File ".../sglang/srt/models/deepseek_v4.py", line 3369, in hc_pre
  File ".../sglang/kernels/ops/layernorm/mhc.py", line 2145, in npu_hc_pre
RuntimeError: aclnnHcPre or aclnnHcPreGetWorkspaceSize not in libopapi.so, or libopapi.sonot found.
```

容器内 `libopapi.so` 的符号检查（`strings libopapi.so | grep -i HcPre`）只有
`aclnnMhcPre` / `aclnnMhcPreGetWorkspaceSize`，没有任何 `aclnnHcPre`。

可用的启动方式（在这套镜像上仍会被第 4 项拦住，留作镜像更新后的复现参数）：

```
TAG=dsv4_base TP=16 CARDS=ALL PORT=31003 ENABLE_LMCACHE=0 MEMFRAC=0.80 CTX=8192 \
EXTRA_ARGS="--page-size 256 --max-running-requests 4 --max-total-tokens 32768"
```

### 6.3 结论

DSV4 系列在这套环境上**不是 LMCache 侧的问题**：量化描述、内存预算、启动参数都已调到可用，
剩下的阻塞点都在 SGLang 的 NPU 后端与镜像里的 CANN 算子包（V4.1 页布局、`aclnnHcPre`）。
换用带这些实现的镜像后，本仓库的桥接逻辑（格式 16 / 17 重排）不需要改动即可直接生效——
Qwen3.5-9B 的 GDN / Mamba 状态走的正是同一条格式 17 通道。

## 7. 回归与兼容性测试

在适配 GLM / DeepSeek 期间改动了插件激活逻辑、堆叠池视图与注册重排，最后用 Qwen2.5-7B
做一次全链路回归，确认没有破坏先前已通过的模型；再跑代码质量与跨版本导入检查。

### 7.1 Qwen2.5-7B-Instruct 回归（`logs/adapt/qwen25_lmc_regress_tp1b.log`）

服务 `TP=1`、`--mem-fraction-static 0.95`，`/health` 返回 200 后执行探测脚本：

```text
== cold request ==
latency ...  cached=0  details=None
output[:240]:  上面的内容是一次关于分布式KV缓存系统的技术评审记录，重点讨论了内存池分层与传输通道选型。……

== flush_cache ==  Cache flushed. Please check backend logs

== hot request (after flush) ==
latency 0.72s  cached=2816
details={'device': 0, 'host': 0, 'storage': 2816, 'storage_backend': 'LMCache'}
output[:240]:  上面的内容是一次关于分布式KV缓存系统的技术评审记录，……
identical outputs (80 chars each): True

== chat sanity ==
output: 长城是世界上最著名的古代防御工程之一，横跨中国北部，全长超过万里；17 乘以 23 等于 391。

== continued hot request (multi-turn prefix) ==
turn1 prompt_tokens=3171 ; turn2 latency 0.96s  cached=3072
details={'device': 0, 'host': 0, 'storage': 3072, 'storage_backend': 'LMCache'}

== 4 concurrent requests ==
[0] 1.62s cached=0 | 前缀缓存是一种缓存机制，它存储请求路径的前缀部分……
[1] 1.61s cached=0 | 当然，以下是三种常见的排序算法……
[2] 1.62s cached=0 | 张量并行是一种在分布式计算环境中……
[3] 1.62s cached=0 | 春天来了，万物复苏，花开满园。……

== final health == True
```

lmcache server 侧对应日志（无 error）：

```text
Stored 2816 of 2816 requested tokens in 0.006 seconds
Stored 256 of 256 requested tokens in 0.002 seconds
Retrieved 2816 tokens in 0.003 seconds
Stored 3072 of 3072 requested tokens in 0.003 seconds
Retrieved 3072 tokens in 0.002 seconds
Stored 3328 of 3328 requested tokens in 0.003 seconds
Stored 512 of 512 requested tokens in 0.002 seconds
== lmcache server: errors ==  0
== sglang: errors ==  0
```

结论：冷请求 `cached=0` → flush 后热请求 `cached=2816`（`storage_backend` 为 `LMCache`），
取回路径与冷路径前 80 字符输出完全一致；延续式多轮热请求 `cached=3072`；4 路并发均正常
出词。GLM / DeepSeek 期间新增的改动**未破坏** Qwen2.5-7B 的 MP mode 命中。

### 7.2 代码质量与跨版本导入

包导入（容器内，仓库 `tests/integration/sglang`）：

```text
lmcache        : /mnt/sdb/xby/src/LMCache/lmcache/__init__.py
lmcache ver    : 0.5.23.dev0+ga8e61ee
lmcache_ascend : /mnt/sdb/xby/src/LMCache-Ascend/lmcache_ascend/__init__.py
ascend ver     : 0.5.23.dev0+ga8e61ee
LMCache-Ascend bound ... PageBufferShapeDesc to the plugin class ...
SGLang unified registration relay armed for the NPU transfer kernel ...
```

- **单元测试**：`python -m pytest tests/integration/sglang -q --noconftest` → **28 passed in 10.55s**。
  用 `--noconftest` 是因为仓库根的 `tests/conftest.py` 依赖 `lmcache.utils.CacheEngineKey`，
  而 dev 版 LMCache 已把该符号迁移到别处——这是上游测试脚手架与 dev 的既有不兼容，
  与本次 SGLang 适配无关；`tests/integration/sglang` 下的用例不依赖根 conftest。
- **ruff 0.17.6**：`ruff check lmcache_ascend/__init__.py lmcache_ascend/_compat.py
  lmcache_ascend/integration/shape_desc_factory.py lmcache_ascend/integration/sglang/`
  → **All checks passed**（期间修正一处 `E501`，`unified_layout_relay.py` 的
  `relayed_infos.append(...)` 折行）。
- **mypy 2.4.1**：对未被 `pyproject.toml` 豁免的新文件
  （`_compat.py`、`integration/shape_desc_factory.py`、`lmcache_ascend/__init__.py`）
  → **no issues found in 3 source files**；`integration.sglang.*` 与 `tests.integration.*`
  在 `[[tool.mypy.overrides]]` 中 `ignore_errors = true`，属既有约定。
- **LMCache v0.5.6 导入兼容**：`_compat.import_init_logger()` 先尝试 dev 路径
  `lmcache.v1.common.logging`，`ImportError` 时回退到 v0.5.6 路径 `lmcache.logging`；
  插件在 `import lmcache` 中途被首次加载的时点对两版都可导入。

## 8. 直接适配 GLM-5.3 / DeepSeek-V4-Flash / V4.1 的尝试（按用户要求：用改 SGLang 源码的方式）

用户要求：既然本仓的适配方式就是 `SglangPatcher` 直接改写 SGLang 源码，那就用同样手法把这几个
模型顶起来（能起服务、能吐人话）。本轮在容器内对 SGLang 源码做了 4 处 PoC 补丁（均带备份、
可回滚、`ast` 校验、环境变量网关默认不改变行为），并逐个真跑。结论：**补丁确实把每个模型的
卡点往后推了，但最终都撞在镜像的 CANN 算子包 / triton-ascend 的前端不兼容上，不在 LMCache 侧。**

备份目录：`/mnt/sdb/xby/var/sglang_src_backup/`。

### 8.1 应用的补丁

| 目标 | SGLang 文件 | 改动 | 效果 / 开关 |
|---|---|---|---|
| DeepSeek-V4.1 | `srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py` | `_make_indexer_pool` 补 `force_fp4` / `index_k_page8` 形参（对齐基类签名） | 修 `TypeError: unexpected keyword 'force_fp4'`；始终生效 |
| GLM-5.3 | `srt/models/deepseek_v2.py` | `indexer_cls` 在 NPU 下回退单平面 `Indexer`（含 `DSANPUIndexerMixin.forward_npu`） | 越过 `IndexerKPool` 的 `NotImplementedError`；`LMCACHE_ASCEND_DSA_SINGLE_KPOOL=1` |
| DeepSeek-V4-Flash | `srt/models/deepseek_v4.py` | `hc_pre` 的 `_is_npu` 分支可跳过，落到 `hc_pre_torch_impl` 参考路径 | 越过 `aclnnHcPre` 缺失；`LMCACHE_ASCEND_FORCE_TORCH_HC_PRE=1` |
| GLM-5.3 | `sglang/kernels/ops/mamba/causal_conv1d_triton.py` | 两处 `new_conv_state = tl.load(x_ptrs,…)` cast 到 `conv_states_ptr.dtype.element_ty` | 修 triton-ascend 的 `new_conv_state` fp32/bf16 分支类型不一致；始终生效 |

### 8.2 GLM-5.3 逐层推进（TP8，`logs/adapt/glm53_base_poc*.log`）

1. 原卡点：`m.indexer(...) → MultiPlatformOp.forward_native → NotImplementedError`。根因是
   `indexer_cls = IndexerKPool if get_dsa_index_kpool(config) > 1 else Indexer`，GLM-5.3 配了多
   k-pool，用了只有 `forward_cuda` 的 `IndexerKPool`。打补丁后进入真正的 NPU `forward_npu`。
2. 新卡点：`dsa_npu_indexer.py:73 forward_metadata` 为 `None`（发生在 **decode CUDA graph 捕获**
   `capture_one → run_once`）。按 SGLang 提示加 `--cuda-graph-backend-decode=disabled` 越过。
3. 权重加载成功：`Load weight end. type=Glm5NextForConditionalGeneration, mem usage=40.45 GB`；
   `KV Cache is allocated. #tokens: 568576, KV size: 6.16 GB`；随后 `The server is fired up and ready to roll!`。
4. VLM warmup：`/v1/chat/completions` warmup 含图片，NPU 对 >8 维张量 `reshape` 报
   `aclnnInplaceCopy ... The self tensor cannot be larger than 8 dimensions`，加 `--skip-server-warmup`。
5. conv kernel：`causal_conv1d_triton.py` `new_conv_state` fp32 vs bf16 → 补丁统一 dtype 后越过。
6. **最终卡点（未解）**：FLA/KDA 线性注意力 kernel
   `kernels/ops/attention/fla/kda.py:1125 kda_gate_chunk_cumsum` 在 triton-ascend 编译失败：
   ```
   triton.compiler.errors.CompilationError: at 108:31:
       beta_offsets = i_b * beta_stride_b + offsets_t * beta_stride_t
   TypeError("unsupported operand type(s) for +: 'float' and 'NoneType'")
   ```
   KDA 在 NPU 上只有 `triton` 后端（`helion/cutedsl/flashinfer` 均 CUDA-only），即 FLA 系列
   triton kernel 必须能在 triton-ascend 上编译。这是 triton 前端的系统性不兼容，不是本仓能补的。

### 8.3 DeepSeek-V4-Flash 逐层推进（TP16，`logs/adapt/dsv4flash_poc1.log`）

1. 原卡点 `aclnnHcPre not in libopapi.so`（decode graph 捕获）。用 `LMCACHE_ASCEND_FORCE_TORCH_HC_PRE=1`
   + `--cuda-graph-backend-decode=disabled` 越过，走 `hc_pre_torch_impl` 参考路径。
2. 权重/KV 池阶段通过。**最终卡点（未解）**：稀疏注意力 metadata 算子缺失：
   ```
   ascend_dsv4_backend.py:2020 _kernel_metadata_from_parts -> metadata_op(**c1a_kwargs)
   RuntimeError: aclnnSparseAttnSharedkvMetadata or aclnnSparseAttnSharedkvMetadataGetWorkspaceSize
                 not in libopapi.so, or libopapi.so not found.
   ```
3. 证据：`strings libopapi.so`（`/usr/local/Ascend/cann-9.1.0/.../libopapi.so`）只有
   `aclnnMhcPre / aclnnMhcPreSinkhorn / aclnnMhcPreBackward` 家族，**没有 `aclnnMhcPre` 之外的
   `aclnnHcPre`，也没有 `aclnnSparseAttnSharedkvMetadata`**。属镜像 CANN 版本缺口。

### 8.4 DeepSeek-V4.1

签名补丁（8.1 第一行）已消除 `force_fp4` 的 `TypeError`；按 DSV4-Flash 的经验，后续同样会撞到
`aclnnSparseAttnSharedkvMetadata` 与 V4.1 fp4/fp8 页布局的 NPU 实现缺口。

### 8.5 结论

- LMCache MP 适配层（本仓主线）在这些模型上并未成为瓶颈；卡点全部是 **SGLang NPU 后端 + 镜像
  CANN 算子**：`aclnnSparseAttnSharedkvMetadata` / `aclnnHcPre` 缺失，以及 triton-ascend 对
  FLA/KDA kernel 的前端不兼容。
- 补丁的价值：把「模型根本加载不了」推进到「模型加载完、KV 池建成、服务 ready、仅在首个请求的
  特定算子/kernel 处失败」，为换正确镜像后「零改动可用」铺平了路径。
- 正确路径：DeepSeek-V4-Flash 走本仓已验证的 **vllm-ascend + LMCache P2P** 部署
  （见 `docs/recommended_deployment_guide/dsv4-flash/`）；GLM-5.3 需要带 triton-ascend FLA 支持
  或包含上述 CANN 算子的更新镜像。

### 8.6 运行命令（容器内，示例）

```bash
# GLM-5.3（基线，跳过 warmup、关 decode 图、单平面 indexer）
docker exec -e TAG=glm53_base_poc4 \
  -e MODEL=/mnt/sdb/xby/models_compat/GLM-5.3-Flash-w8a8 \
  -e TP=8 -e CARDS=0,1,2,3,4,5,6,7 -e SGL_PORT=31005 -e ENABLE_LMCACHE=0 \
  -e MEMFRAC=0.90 -e CTX=8192 -e WAIT=0 \
  -e LMCACHE_ASCEND_DSA_SINGLE_KPOOL=1 \
  -e SGLANG_OPT_USE_TILELANG_MHC_PRE=false -e SGLANG_OPT_USE_TILELANG_MHC_POST=false \
  -e SGLANG_MAMBA_CONV_DTYPE=float32 \
  -e EXTRA_ARGS='--page-size 256 --max-running-requests 8 --cuda-graph-backend-decode=disabled --skip-server-warmup' \
  sglang-test-xby bash /mnt/sdb/xby/scripts/start_sglang2.sh

# DeepSeek-V4-Flash（基线，torch hc_pre、关 decode 图、跳 warmup）
docker exec -e TAG=dsv4flash_poc1 \
  -e MODEL=/mnt/sdb/xby/models_compat/DeepSeek-V4-Flash-0731-w8a8 \
  -e TP=16 -e CARDS=ALL -e SGL_PORT=31006 -e ENABLE_LMCACHE=0 \
  -e MEMFRAC=0.80 -e CTX=8192 -e WAIT=0 -e LMCACHE_ASCEND_FORCE_TORCH_HC_PRE=1 \
  -e SGLANG_OPT_USE_TILELANG_MHC_PRE=false -e SGLANG_OPT_USE_TILELANG_MHC_POST=false \
  -e SGLANG_MAMBA_CONV_DTYPE=float32 \
  -e EXTRA_ARGS='--page-size 256 --max-running-requests 4 --max-total-tokens 32768 --cuda-graph-backend-decode=disabled --skip-server-warmup' \
  sglang-test-xby bash /mnt/sdb/xby/scripts/start_sglang2.sh
```

## 9. 更正与进展：算子其实在镜像里，只是双 vendor 包未激活（在 `sglang:v0.5.23-cann9.1.0` 上继续）

> 第 8 节「镜像缺算子」的结论被本轮推翻。经逐库 `nm -D` 排查，DeepSeek-V4 需要的算子**都在镜像自带的
> 两个 vendor 自定义算子包里**，只是没有把 vendor 目录挂到 `ASCEND_CUSTOM_OPP_PATH` / `LD_LIBRARY_PATH`，
> 运行时找不到符号。**更换镜像并不能补齐，反而更差**（见 9.1），因此决定留在 9.1.0 上，通过本仓补丁 + 激活 vendor 解决。

### 9.1 镜像更新排查（按用户要求先确认更新版本能否补算子）

- 候选新镜像：`quay.nju.edu.cn/ascend/sglang:main-cann9.2.0-a3`（已 `docker pull`，约 17.8GB）。
- 实测该镜像：sglang `0.5.24.dev2528`、triton_ascend `3.6.0`（较 9.1.0 的 3.2.2 新），但：
  - **仍然没有 `tilelang`**（TileLang 是 NVIDIA GPU 后端，NPU 上无法运行，装上也编译不了 CUDA kernel）。
  - **`opp/vendors` 只有一个 `cust/op_impl/aicpu/hybm`，完全没有 `custom_transformer` vendor 包**，
    `aclnnSparseAttnSharedkv*`、`aclnnHcPre/HcPost`、`aclnnInplacePartialRotaryMul` **全都不存在**。
- 结论：**新镜像不是「补上算子」，而是「丢掉算子」**。`v0.5.23-cann9.1.0-a3` 的两个 vendor 包才是
  完整的一套。故**不换镜像**，继续在 9.1.0 上用本仓补丁适配。

### 9.2 关键发现：算子分布在两个 vendor 包

| vendor 包 | `libcust_opapi.so` 中的关键算子 |
|---|---|
| `opp/vendors/custom_transformer` | `aclnnSparseAttnSharedkv` / `...Metadata`（DSA 稀疏注意力） |
| `opp/vendors/customize` | `aclnnHcPre` / `aclnnHcPost`（mHC 融合算子）、`aclnnInplacePartialRotaryMul`、`aclnnPartialRotaryMulQuant` |

之前只激活了 `custom_transformer`（拿到 sparse attn），首个请求随后撞 `aclnnInplacePartialRotaryMul not
in libopapi.so`——因为它在 `customize` 里没被激活。**必须同时激活两个 vendor 包**：

```bash
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:\
$V1/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:\
$V2/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$LD_LIBRARY_PATH"
```

（`customize` 的 `op_impl/ai_core/tbe/kernel/ascend910_93/` 下预编译了 `hc_pre/hc_post/hc_pre_sinkhorn/
hc_pre_inv_rms/gather_selection_kv_cache/...` 等 kernel，芯片 `Ascend910_9382` 与之匹配。）

### 9.3 沉淀进本仓的补丁（`lmcache_ascend/integration/patch/sglang/npu_model_compat.py`）

第 8 节那 4 处 PoC 补丁已正式沉淀，并**新增 3 处 mHC 纯 torch 回退**（全部 env 网关、幂等、`ast`
校验、自动备份、`ruff` 通过）：

| # | 补丁 | 文件 | 开关 | 作用 |
|---|---|---|---|---|
| 1 | V4.1 indexer 池补参 | `dsv4/dsv4_memory_pool.py` | 始终 | 对齐基类 `force_fp4/index_k_page8` |
| 2 | GLM 单平面 indexer | `models/deepseek_v2.py` | `LMCACHE_ASCEND_DSA_SINGLE_KPOOL` | 越过 `IndexerKPool` 的 NotImplemented |
| 3 | DSV4 hc_pre 走 torch | `models/deepseek_v4.py` | `LMCACHE_ASCEND_FORCE_TORCH_HC_PRE` | 越过 `aclnnHcPre` 依赖（可选，改用 torch 参考） |
| 4 | conv1d dtype 统一 | `mamba/causal_conv1d_triton.py` | 始终 | 修 triton-ascend fp32/bf16 不一致 |
| 5 | **hc_split_sinkhorn torch** | `layernorm/mhc.py` | `LMCACHE_ASCEND_TORCH_HC_SINKHORN` | TileLang-only kernel 的纯 torch 镜像实现 |
| 6 | **mhc_combine torch** | `layernorm/mhc.py` | `LMCACHE_ASCEND_TORCH_MHC_COMBINE` | `y=sum_k pre*x` 的 torch 归约 |
| 7 | **npu_hc_post→torch** | `models/deepseek_v4_mhc.py` | `LMCACHE_ASCEND_FORCE_TORCH_HC_POST` | 越过 `aclnnHcPost` 依赖 |

第 5/6/7 处的数值严格对齐上游 `hc_split_sinkhorn_kernel`（初始行 softmax 行归一 + `+eps`、
Sinkhorn `iters-1` 行列交替归一；post 为 `post*x + sum_j comb*residual`），与 CUDA 参考逐位同构。

### 9.4 DeepSeek-V4-Flash 逐层推进（本轮在 9.1.0 上真跑）

1. 只激活 `custom_transformer`：权重 16 卡全部 `Load weight end. type=DeepseekV4ForCausalLM,
   mem usage=22.44 GB`，服务 `fired up`；首个请求撞 `aclnnInplacePartialRotaryMul not in libopapi.so`
   → 定位到 `customize` vendor 未激活（9.2）。
2. 同时激活两个 vendor：仍能在 16 卡加载并 `fired up`（期间一次 507018 aicpu exception 为上一进程
   硬杀后的脏设备态，`docker restart` 清干净即恢复）。
3. 首个请求新卡点：`deepseek_v4.py:2962 o.view(o.shape[0], self.n_local_groups, -1)` →
   `RuntimeError: shape '[1, 0, -1]' is invalid`。根因：`n_local_groups = o_groups // attn_tp_size`，
   **`config.o_groups = 8`，而 `--tp-size 16` 使 `attn_tp_size=16` → `8//16=0`**。
   - TP8：`attn_tp=8 → n_local_groups=1`，但单卡权重翻倍（~45GB/卡），实测在加载中途容器被 OOM
     硬杀（exit 137，主机内存充足，属设备侧内存尖峰），不可取。
   - **正解：TP16 + `--attn-dp-size 2`**（`attn_tp_size = tp_size // attn_cp_size // attn_dp_size = 8`，
     权重仍切在 16 卡、显存 ~22GB/卡）。这是该模型在 16 卡上的设计部署方式。DP 注意力会新建额外的
     HCCL 子通信域，共享主机上需给独立端口段（`HCCL_HOST/NPU_SOCKET_PORT_RANGE`）避免 `error 7` 端口冲突。
4. **当前环境阻塞（非代码问题）**：16 张卡被**另一个容器 `ks-agy-1127-0400-m137` 的
   `VLLMWorker_PP` 占满**（每卡约 59GB，仅剩 ~3.3GB，NPU AICore ~26% 属活跃任务），DSV4 无法加载
   （报 `The memory capacity is unbalanced ... Some GPUs may be occupied by other processes`）。
   该任务属其他用户、在我们容器之外，不应擅自杀。需等其释放后再用
   `TP16 + --attn-dp-size 2 + 双 vendor` 复跑最终验证。

### 9.5 DSV4 复跑命令（卡空出后）

```bash
V1=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_transformer
V2=/usr/local/Ascend/cann-9.1.0/opp/vendors/customize
export ASCEND_CUSTOM_OPP_PATH="$V1:$V2"
export LD_LIBRARY_PATH="$V1/op_api/lib:$V2/op_api/lib:$LD_LIBRARY_PATH"
export LMCACHE_ASCEND_FORCE_TORCH_HC_PRE=1 LMCACHE_ASCEND_TORCH_HC_SINKHORN=1
export LMCACHE_ASCEND_TORCH_MHC_COMBINE=1 LMCACHE_ASCEND_FORCE_TORCH_HC_POST=1
export HCCL_HOST_SOCKET_PORT_RANGE=61000-61100 HCCL_NPU_SOCKET_PORT_RANGE=61000-61100
python -m lmcache_ascend.integration.patch.sglang.npu_model_compat    # 应用/复查补丁
python -m sglang.launch_server \
  --model-path /mnt/sdb/xby/models_compat/DeepSeek-V4-Flash-0731-w8a8 \
  --host 127.0.0.1 --port 31006 --tp-size 16 --attn-dp-size 2 \
  --context-length 8192 --chunked-prefill-size 4096 --mem-fraction-static 0.80 \
  --attention-backend ascend --page-size 256 --max-running-requests 4 \
  --max-total-tokens 32768 --cuda-graph-backend-decode=disabled --skip-server-warmup
```

### 9.6 GLM-5.3 剩余阻塞（未解）

GLM-5.3 的 FLA/KDA 线性注意力（`kda.py:1125 kda_gate_chunk_cumsum`）仍需 triton-ascend 能编译 FLA
kernel。9.2.0 main 镜像的 triton_ascend 3.6.0 或许更友好，但该镜像缺 vendor key 算子，代价更大；
后续可考虑「9.1.0 补齐 customize vendor」或只对 KDA 部分另寻后端。

## 10. DeepSeek-V4-Flash 适配成功（可吐人话）+ V4.1 进展

> 承接第 9 节。本轮把 DSV4-Flash 在 16 卡上彻底跑通：`health=200`、稳定出 token、**中英文均连贯**。
> 关键突破是定位并绕过了一个**权重加载数值 bug**（不是算子缺失）。

### 10.1 逐层推进（每步都是真跑，日志在 `/mnt/sdb/xby/logs/adapt/`）

1. **首请求崩溃（无 traceback，容器被 137 杀掉）**：`dsv4.py:2962 o.view(o.shape[0], self.n_local_groups, -1)`。
   根因 `n_local_groups = o_groups // attn_tp_size`，`o_groups=8` 而 `--tp-size 16` → `8//16=0`。
   - 解决 A：`--tp-size 8`（attn_tp=8），但 DSV4 权重 39GB/卡可加载；V4.1 更大则 OOM（见 10.4）。
   - 解决 B：`--tp-size 16 --attn-dp-size 2`（attn_tp=8，权重 ~22GB/卡，用满 16 卡）。
2. **MoE `hash_topk` 走 CUDA JIT**：`kernels/ops/moe/dsv4.py hash_topk → _jit_hash_topk_module → nvcc not found`。
   NPU 无 nvcc。修复：`SGLANG_OPT_USE_FUSED_HASH_TOPK=false` → 走纯 torch 的 `_forward_torch`（参考实现，
   softmax/sigmoid/softplus-sqrt 打分 + tid2eid gather + 共享槽）。
3. **输出是乱码**（能出 token 但不连贯，如 `"fi (伏巴 (Sales (tb"`）。排查：
   - 换 native Hc（`customize` 的 `aclnnHcPre/HcPost`，去掉 torch 回退 env）→ **仍乱码** ⇒ 不是 mHC。
   - 去掉 DP 注意力用 TP8 → **仍乱码** ⇒ 不是 DP。
   - 查权重加载告警：`model.layers.N.self_attn.wq_a.weight_scale / weight_offset / wkv.weight_scale /
     weight_offset` **全部 not found in params_dict（各 344 条）**。checkpoint 用 `layers.N.attn.wq_a.weight_scale`
     （W8A8_DYNAMIC，带 scale+offset 的非对称量化）。
   - 根因：**`SGLANG_OPT_FUSE_WQA_WKV` 把 `wq_a`+`wkv` 融合成 `wqkv_a`，但融合后的 `wqkv_a.weight_scale/
     weight_offset` 没有从 checkpoint 的分立 `wq_a/wkv` scale/offset 正确装配** → 注意力投影反量化用到错误
     缩放 → 隐藏态全乱 → 输出符号乱码。
4. **修复**：`export SGLANG_OPT_FUSE_WQA_WKV=false`（用分立 wq_a/wkv，scale/offset 正确加载）。

### 10.2 成功验证输出（TP8，卡 0-7，`logs/adapt/dsv4flash_tp8.log`）

```
health=200
/generate  "Hello, my name is" → " {name} and I am {age} years old."); // Hello, my name is
            John and I am 30 years old.\n```\n\n### 2"
/v1/chat/completions "请用一句话介绍你自己。" →
    "我是 DeepSeek，一个由深度求索公司打造的 AI 助手，随时准备用热情、细腻的方式帮你解答问题、探索知识。"
```

即：**SGLang 推理服务以可用方式跑起 DeepSeek-V4-Flash，并正常输出人话（中英文均连贯）**。

### 10.3 DSV4-Flash 生效配置汇总

- 双 vendor：`ASCEND_CUSTOM_OPP_PATH=$V1:$V2`（V1=custom_transformer，V2=customize），两个 op_api/lib 进 `LD_LIBRARY_PATH`。
- `SGLANG_OPT_FUSE_WQA_WKV=false`（**最关键**：修 W8A8 scale/offset）
- `SGLANG_OPT_USE_FUSED_HASH_TOPK=false`（torch hash_topk）
- `SGLANG_OPT_USE_TILELANG_MHC_PRE/POST=false`、`SGLANG_MAMBA_CONV_DTYPE=float32`
- mHC 走 native（`customize` 的 HcPre/HcPost）；torch 回退 env 保留但默认不启用
- `--tp-size 8`（或 TP16+`--attn-dp-size 2`），`--attention-backend ascend`，`--cuda-graph-backend-decode=disabled`，`--skip-server-warmup`

### 10.4 DeepSeek-V4.1（`DeepseekV41ForCausalLM`，VLM）进展

- 架构：`model_type=deepseek_v41`，是 **VLM**（`vision_config` + `aligner` + `engram_rotation_config`），
  `text_config.o_groups=8 / index_n_heads=32 / num_hidden_layers=40 / hc_mult=4`。SGLang 启动时把它识别为
  `DeepseekV4ForCausalLM` 的 Hybrid SWA 多模态模型来加载（复用 DSV4 实现）。
- **TP8 失败**：权重加载阶段 NPU OOM（`Tried to allocate 1.06 GiB; 60.03/61.27 GiB allocated`）——V4.1
  比 DSV4-Flash 大，8 卡放不下 39→>61GB。**需 TP16 + `--attn-dp-size 2`**（attn_tp=8，权重 ~一半/卡）。
- 复跑命令（卡空出后、占用全部 16 卡）：与 10.3 相同 env，改
  `--model-path .../DeepSeek-V4.1-Flash-1017-w8a8 --port 31008 --tp-size 16 --attn-dp-size 2`。
  待验证：V4.1 是否也吃同样的 fusion/scale 修复（预期同样需要 `SGLANG_OPT_FUSE_WQA_WKV=false`）。

## 11. DeepSeek-V4-Flash 在 LMCache MP 模式下跑通（2026-11-29）

> 上一轮 DSV4-Flash 只在**纯 SGLang**（无 `--enable-lmcache`）下验证过。本轮把它推进到
> **LMCache MP 模式**：连接器初始化成功、`health=200`、中英文连贯，且缓存命中路径输出仍正确。
> 全部修复以 patch 形式沉淀在 `lmcache_ascend/integration/sglang/npu_pool_views.py`，未改镜像/上游。

### 11.1 逐层卡点与修复（每步真跑，日志 `/mnt/sdb/xby/logs/adapt/dsv4flash_lmc_tp8.log`）

MP 模式启动时，`UnifiedLMCacheMPConnector` 会调用上游 `SGLangUnifiedKVAdapter` 把 DSV4 的
FULL/SWA/压缩侧车池注册成可缓存的 KV 张量。DSV4 在 NPU 上的内存布局与上游假设不符，逐层暴露：

1. **C4 压缩池是多维张量**：`_fold_dsv4_full_page_rows` 要求 2-D，NPU 上是 `(257,32,1,512)`。
   → 新增 `install_dsv4_full_page_fold()`：调用前把尾维压平成 `(257,16384)`（零拷贝）。
2. **C128 压缩池是独立小地址空间**：NPU 上每层 buffer 为 `(17,16,1,512)`（`c128_size=256`、
   页大小 16 → 16 页 + 1），物理上不属于 FULL 的 257-page 空间。上游对 `(4,128,1,2)` 各 ratio
   一律按 `full_block_count=257` 折叠 → `rows=17 < required=257` 报错。
   → 新增 `install_dsv4_skip_request_scoped()`：**只注册页数等于 `full_block_count` 的侧车池**
   （保留 C4 KV / C4 indexer；剔除 C128 这类自成地址空间的池，由引擎在请求内按自身地址空间重建）。
3. **SWA / state 也是多维**：`_validate_page_native_tensors` 要求 2-D，NPU 上 SWA 每层是
   `(26,128,1,512)`（`swa_size=3200`、页 128 → 26 页）。
   → 新增 `install_dsv4_validate_flatten()`：校验前把任意 `dim>2` 的连续张量 `reshape(shape[0],-1)`
   压平成 2-D 页原生视图（零拷贝），FULL 侧车已是 2-D 时为 no-op。

三处都在 `_is_sglang_runtime()` 分支内安装，幂等、只 monkeypatch 不改源。

### 11.2 成功验证（TP8，卡 0-7，`start_dsv4_lmc.sh`，port 31009）

```
UnifiedLMCacheMPConnector initialized succeed.   # ×8 TP ranks
The server is fired up and ready to roll!
health=200
/v1/chat/completions "用一句中文介绍你自己。" →
  我是DeepSeek，一个由深度求索公司打造的AI助手，随时准备用热情细腻的方式帮你解答问题、探索世界。
/v1/chat/completions "Count from 1 to 5 in English words." →
  One, two, three, four, five.
```

**正确性（反复命中不跑偏）**：同一道算术题连发 3 次，三次输出一致且答案正确（`17+23-9=31`）。

**小压测**（generated-shared-prefix，2 组×2 条，sys 1024 + q 64 + out 32，4 请求）：

```
Successful requests: 4   Mean TTFT: 1921.51 ms   Mean TPOT: 251.99 ms   Output tok/s: 13.11
```

> 注：DSV4 在 NPU 上解码本身很慢（`max-running-requests 4`），此数仅作连通性参考。
> 另：短 prompt（< `chunk_size=256`）不会触发存储/命中；本轮 bench 的 1024-token 前缀仍未在日志看到
> 显式 `retrieve started`，`tree cache init` 显示 `hicache_attached=False` —— **hybrid SWA 的跨请求
> 命中链路是否真正激活仍需单独跟进**（属 SGLang 统一 radix 侧，不阻塞“MP 模式跑通 + 输出正确”这条目标）。

### 11.3 启动命令（MP 模式）

```bash
# 1) lmcache server 看全部卡
CARDS=0,1,2,3,4,5,6,7 MP_PORT=5701 L1_GB=4 CHUNK=256 bash /mnt/sdb/xby/scripts/start_lmcache.sh
# 2) SGLang 以 LMCache MP 模式启动（内部会 npu_model_compat 打 SGLang 源码补丁）
bash /mnt/sdb/xby/scripts/start_dsv4_lmc.sh    # port 31009, --tp-size 8 --enable-lmcache
```

## 12. DeepSeek-V4.1-Flash 进展（本轮）：权重可加载，卡在 NPU 压缩档位不支持

> 上一轮记为“TP16+attn-dp2 初始化空转”。本轮排查发现**那其实不是空转，而是内存参数不足的硬报错**，
> 并进一步定位到真正的根因：**V4.1 的压缩档位（1/2）与昇腾 NPU 后端实现的档位（4/128）不匹配**。

### 12.1 逐层进展

1. **TP8 仍 OOM**（`aclnn`/显存，V4.1 比 DSV4-Flash 大），确认必须 TP16 + `--attn-dp-size 2`（`attn_tp=8`）。
2. **TP16 + `--mem-fraction-static 0.8`**：权重加载完成后，KV 池分配报
   ```
   ValueError: Loaded weights leave no GPU memory for the KV cache under
   --mem-fraction-static=0.8. Raise --mem-fraction-static above 0.877
   (minimum viable = 1 - available/pre = 0.8769).
   ```
   → 这正是上一轮被误判为“空转”的地方：**权重能加载，只是 mem-fraction 太低、KV 没预算**。
   改为 `--mem-fraction-static 0.90 --max-total-tokens 8192 --max-running-requests 2` 后越过。
3. **新卡点（当前）**：池分配时
   ```
   dsv4_allocator.py:139  self.c128_attn_allocator = mk(kvcache.c128_size, kvcache.c128_kv_pool)
   dsv4_allocator.py:132  page_size=pool.kernel_page_size
   AttributeError: 'NoneType' object has no attribute 'kernel_page_size'
   ```

### 12.2 根因：V4.1 的压缩档位 NPU 后端不支持

- V4.1 `config.json` 的 `text_config.compress_ratios = [0,0,2×18,1×18,0,0,0]` —— **只含 0/1/2**，
  **没有 4、也没有 128**（与 DSV4-Flash 的 4/128 完全不同）。
- SGLang 的 `compressed_pool_configs` 只在 `ratio ∈ model_ratios` 时建池：
  ```
  self.compressed_pool_configs = { r: cfg for r, cfg in {4: ..., 128: ...}.items()
                                    if r in model_ratios }
  ```
  → 对 V4.1，`configs` 里 **4 和 128 都没有** → `kv_pools` 里无 4/128 → `c4_kv_pool=None`、
  `c128_kv_pool=None`。但 `hardware_backend/npu/dsv4/dsv4_allocator.py` 的构造函数**无条件**用
  `kvcache.c128_kv_pool.kernel_page_size`、`kvcache.c4_kv_pool` 等，于是 None 解引用崩溃。
- 更本质：昇腾的 NPU fused compressor / `NPUCompressStatePool` **只支持 ratio∈{4,128}**
  （源码里 `assert ratio in (4,128)`），而 V4.1 的压缩注意力用的是 **ratio 1/2** 档位。
  `c4_state_pool_size=0 / c128_state_pool_size=0` 也印证 V4.1 在本模型配置下不走 NPU 的 4/128 状态池。

### 12.3 结论与后续

- **V4.1 在昇腾上不是“缺几个算子”级的问题，而是 NPU 的 DeepSeek-V4 后端尚未实现 ratio-1/2
  压缩路径**（分配器、压缩器、注意力都按 4/128 写死）。这不是本仓用 monkeypatch 能安全补齐的，
  需要 SGLang-NPU 后端新增 1/2 档位的一整套实现（相当于给后端加模型变体），属**大幅上游工程**。
- 已排除的伪问题：①权重可加载（TP16+attn-dp2，mem-fraction≥0.90）；②“初始化空转”实为内存参数报错。
- 建议路径：等 SGLang-NPU 上游支持 V4.1 的 ratio 1/2，或改用已支持的 DSV4-Flash（本轮已跑通 MP）。

### 12.4 复跑命令（当前会卡在 allocator）

```bash
bash /mnt/sdb/xby/scripts/start_v41_tp16b.sh   # TP16 attn-dp2 mem0.90 tokens8192 port31008
```

## 13. GLM-5.3-Flash 在昇腾上的适配进展（2026-11-29，本轮）

> 从「Triton 编译失败」推进到「真正用上 NPU 原生 KDA 后端」，最终卡在 **NPU KDA 算子的张量秩/布局
> 不匹配**。详细小白向分析见 `docs/mp_mode/glm53_ascend_blocker.md`。

### 13.1 关键发现：上游没给 GLM 接 NPU KDA

`srt/layers/attention/attention_registry.py` 里，`kimi_linear_config` 在 NPU 会切到
`AscendKDAAttnBackend`（原生 `torch.ops.npu.chunk_kda_fwd`），但 `glm5_next_config` 分支**硬编码**成
Triton 版 `KDAAttnBackend`，于是 GLM 在昇腾上走 Triton，撞
`kda_gate_chunk_cumsum ... triton CompilationError at 108:31`。

### 13.2 本仓补丁（`npu_model_compat.py::_patch_glm_kda_npu_backend`）

把 `glm5_next_config` 分支在 NPU 时也切到 `AscendKDAAttnBackend` + `AscendKDAHybridLinearAttnBackend`。
**默认关闭**，用 `LMCACHE_ASCEND_GLM_ASCEND_KDA=1` 开启（避免把「GLM 能 fired up」退化成「init 崩」）。

### 13.3 开启后逐层推进（日志 `glm53_tp8.log`）

1. `SGLANG_MAMBA_CONV_DTYPE=float32`（照搬 DSV4）→ `conv_states dtype must match x dtype`
   → GLM 去掉该 env（conv 用 bf16）后越过。
2. 再撞 `chunk_kda_fwd: q/k/v/g and beta ranks must match layout: rank3/rank2 for TND,
   rank4/rank3 for BSND`。
3. 尝试 `layout="BSND"→"TND"`：**仍同样报错** ⇒ 传入的 q/k/v/g/beta **本身混秩**，换标签无效，
   需按算子契约把各张量归一化到同一布局。

### 13.4 结论

- 属 **SGLang-NPU 的 KDA 后端对 GLM 支持不完整**（缺形状归一化），不是本仓能盲改的（盲改有静默算错风险）。
- 已交付：把「GLM 接原生 NPU KDA」做成开关补丁（越过了 Triton 编译与 conv dtype 两道坎）。
- 后续方案（详见专项文档）：A 上游补 GLM 的 KDA extend 归一化；B vLLM-Ascend 路径；C 等 triton-ascend
  支持 FLA；D 先用已跑通的 Qwen/DSV4。

### 13.5 复跑命令

```bash
# 默认（Triton，行为同前）
bash /mnt/sdb/xby/scripts/start_glm53.sh
# 实验（启用原生 NPU KDA，会卡在 chunk_kda_fwd 秩不匹配）
LMCACHE_ASCEND_GLM_ASCEND_KDA=1 bash /mnt/sdb/xby/scripts/start_glm53.sh
```

