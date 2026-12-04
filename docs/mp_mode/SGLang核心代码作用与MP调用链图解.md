# SGLang 核心适配代码作用与 MP 调用链图解（小白向）

> **⚠️ 本文已过时（历史归档）。**
> 文中描述的"7 个文件"路线包含 `npu_model_compat.py`（直接修改 SGLang 源文件）、`_compat.py`、`shape_desc_factory.py`，这些已在 commit `8eb8fc8` 全部删除；后续又删除了死代码 `sglang_adapter.py`。当前适配为**纯运行时钩子**：SGLang 安装目录零改动、零 import、零 setattr，所有钩子只打在 LMCache 仓库自己的类上。
> **请阅读现行文档：《无patch版昇腾适配代码详解与全链路调用图解.md》**（本文仅作旧路线参考）。

> 本文面向第一次接触 LMCache-Ascend 的读者，用大白话讲清楚：**我们到底改了哪些代码、每一段代码是干什么的、以及"没接 LMCache"和"接了 LMCache MP mode"两次请求分别是怎么一步步跑起来的。**
>
> 适用对象：DeepSeek-V4 与 Qwen2.5B 这两个已经跑通的模型。GLM-5.3、DeepSeek-V4.1 的未成功尝试**不在本文范围内**。

---

## 0. 先回答一个问题：我们为什么要改代码？

SGLang 本身能跑在昇腾 NPU 上，LMCache 本身也有 MP（Multiple Process，多进程 KV 缓存）模式。问题在于：**两者各自都成立，但拼到一起时对不上。**

打个比方：

- SGLang 的 KV 缓存池是一个"抽屉柜"——把 32 层的东西**叠成一摞**，每层是一张连续大张量，形状是 `[层数, 页数, 页大小, 头数, 头维]`。
- LMCache 的 MP 传输内核是一个"快递员"——它只认**一层一层分开**的包裹（`list[Tensor]`），而且只收几种固定包装格式（编号 2 / 13 / 16 / 17）。

于是"抽屉柜"直接交给"快递员"就炸了：要么说"布尔值歧义"，要么说"这个格式我不支持"。

我们的适配代码，本质就是**在两者中间加一个"翻译 + 打包"层**，让 SGLang 的东西能被 LMCache 认出来、搬得动、传得对。下面 7 个文件全是干这件事的。

---

## 1. 全局图：谁在什么时候被调用（一次看完）

```
┌────────────────────────────── 一次 SGLang + LMCache MP 推理的完整链路 ─────────────────────────────┐
│                                                                                                     │
│   SGLang 启动（带 --enable-lmcache）                                                                 │
│        │                                                                                            │
│        │  构造 MP 连接器时，LMCache 确认跑在昇腾 NPU 上                                              │
│        │  → 加载 lmcache_ascend 插件                                                                 │
│        ▼                                                                                            │
│   ★ lmcache_ascend/__init__.py  执行激活逻辑（本仓适配总入口）                                         │
│        │                                                                                            │
│        │  依次武装 4 个补丁：                                                                         │
│        │   ① _seed_partial_lmcache_device_ops()     （时序补丁）                                     │
│        │   ② _patch_shape_desc_factory()             （描述符）                                       │
│        │   ③ _patch_sglang_npu_pool_views()          （KV 池布局，仅 scheduler）                      │
│        │   ④ _patch_sglang_unified_layout_relay()    （注册格式重排，在 lmcache server）               │
│        ▼                                                                                            │
│   SGLang scheduler 构造 KV 池（NPUMHATokenToKVPool 堆叠式）                                            │
│        │  ★ npu_pool_views.py 把堆叠池切成逐层视图                                                    │
│        ▼                                                                                            │
│   构造 UnifiedLMCacheMPConnector（客户端）  ──gRPC──►  lmcache server 进程                             │
│                                                        │  ★ unified_layout_relay.py 重排成 16/17 格式 │
│                                                        │  ★ shape_desc_factory.py 换插件结构体        │
│                                                        ▼                                             │
│                                                   昇腾块传输内核（纯字节搬运）                           │
│                                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

记不住全部没关系，先记住一句话：**`__init__.py` 是总开关，剩下的文件是四个"翻译官"，各自解决一类"对不上"的问题。**

---

## 2. 调用前 vs 调用后：两次请求各是怎么跑的

### 2.1 【调用前】原生 SGLang，不带 LMCache

这是最"朴素"的情况：SGLang 自己管理 KV 缓存，用完就丢，不跨进程共享。

```
          用户提问："用中文回我一句话"
                     │
                     ▼
        ┌───────────────────────────────┐
        │  python -m sglang.launch_server │  启动推理服务
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  ModelRunner.init_memory_pool()│  分配显存，建 KV 缓存池
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────────────────┐
        │  NPUMHATokenToKVPool（昇腾堆叠式 KV 池）     │
        │  k_buffer / v_buffer = [层,页,页大小,头,头维] │
        └───────────────────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  forward()：注意力内核读写本池     │  本地算，本地读
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  HTTP 返回生成结果               │  KV 用后即弃，下次重新 prefill
        └───────────────────────────────┘
```

特点：**KV 缓存只活在当前进程里**，不经过任何"快递员"，所以 LMCache 那套"对不上"的问题根本不会出现——这也是为什么"原生 SGLang 能跑"。

### 2.2 【调用后】SGLang + LMCache MP mode

接了 LMCache 后，KV 缓存要**跨进程共享**：SGLang 是"生产方"，`lmcache server` 是"仓储方"，两者通过 gRPC 通信。中间就多出了一整段"翻译 + 打包"环节。

```
          用户提问："用中文回我一句话"
                     │
                     ▼
        ┌───────────────────────────────┐
        │  python -m sglang.launch_server │  ← 带上 --enable-lmcache 等参数
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  ModelRunner.init_memory_pool()│  建堆叠式 NPU KV 池（同上）
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────────────────┐
        │  ★ lmcache_ascend/__init__.py 激活         │  ← 本仓适配总入口
        │    · _seed_partial_lmcache_device_ops      │     补"半初始化窗口"
        │    · _patch_shape_desc_factory             │     换结构体
        │    · _patch_sglang_npu_pool_views          │     切 KV 池视图
        │    · _patch_sglang_unified_layout_relay    │     重排注册格式
        └───────────────────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────────────────┐
        │  ★ npu_pool_views.py                      │
        │    把 [层,页,页大小,头,头维] 堆叠池          │
        │    → 逐层 list + 折叠成槽原生 [槽,头,头维]     │
        └───────────────────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  UnifiedLMCacheMPConnector     │  客户端：把逐层张量摊平成列表注册
        └───────────────────────────────┘
                     │  gRPC（注册消息含 EngineGroupInfo）
                     ▼
        ┌───────────────────────────────────────────┐
        │  ★ unified_layout_relay.py（lmcache server）│
        │    · K/V 分量 → 逐层 (K_i, V_i) 元组，格式16  │
        │    · 其余平面 → 不透明单平面元组，格式17        │
        └───────────────────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────────────────┐
        │  ★ shape_desc_factory.py                  │
        │    把描述符工厂换成插件的 PageBufferShapeDesc │
        │    （含昇腾专有 plane_engine_base_offset）    │
        └───────────────────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  昇腾块传输内核（纯字节搬运器）     │  只认格式 2/13/16/17
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  KV 存入 lmcache server         │  命中时把缓存装回，跳过对应 prefill
        └───────────────────────────────┘
                     │
                     ▼
        ┌───────────────────────────────┐
        │  HTTP 返回生成结果               │
        └───────────────────────────────┘
```

对比两张图就能看出：**"调用后"比"调用前"多出来的，正是我们 7 个文件里 6 个真正干活的文件**（剩下 1 个是包占位符）。下面逐个讲。

---

## 3. 7 个核心文件逐个拆解

### 3.1 `lmcache_ascend/__init__.py` —— 总开关

- **它是谁**：插件的入口文件。只要 LMCache 在昇腾 NPU 上加载 `lmcache_ascend`，这个文件就会被执行。
- **坏在哪里**：LMCache 加载插件时，`import lmcache` 还没执行完（处于"半初始化"状态）。此时若急着用 `lmcache.device_ops`，会 `ImportError`，导致整个插件激活失败，LMCache 会静默退化成"没找到插件"——**所有 MP 传输掉回 torch 慢路径，慢约 8 倍，而且不报错，极难察觉**。
- **怎么改**：底部一段 `if not LMCACHE_ASCEND_PATCHED:` 是总调度，依次武装 4 个补丁，且**每个补丁单独 `try/except`**，任何一个失败都不会拖垮其余补丁。其中：
  - `_seed_partial_lmcache_device_ops()`：先放一个"懒代理"占位，等 `lmcache` 初始化完成后自动变成真身，堵住上面那个时序坑。
  - `_patch_shape_desc_factory()`：换描述符（见 3.3）。
  - `_patch_sglang_npu_pool_views()`：只在 SGLang 引擎进程（scheduler）里装，切 KV 池视图（见 3.4）。
  - `_patch_sglang_unified_layout_relay()`：无条件装，重排注册格式（见 3.5）。
- **在流程中的位置**：两张图里最顶上的 `★ __init__.py 激活`。

### 3.2 `lmcache_ascend/_compat.py` —— 跨版本翻译小助手

- **它是谁**：一个 26 行的兼容层，只有一个函数 `import_init_logger()`。
- **坏在哪里**：LMCache 的 dev 版本把日志函数 `init_logger` 从 `lmcache.logging` 挪到了 `lmcache.v1.common.logging`；老版本还在老地方。插件在 `import lmcache` 中途被加载，得对两个版本都成立。
- **怎么改**：先试新路径，`ImportError` 就退回老路径。
- **在流程中的位置**：被其它所有文件调用，纯"垫脚石"，不直接参与 KV 传输。

### 3.3 `lmcache_ascend/integration/shape_desc_factory.py` —— 换"快递单"格式

- **它是谁**：负责把上游描述符工厂造的"快递单"换成插件自己的。
- **坏在哪里**：昇腾内核要的 `PageBufferShapeDesc` 结构体比上游同名结构体**多一个字段** `plane_engine_base_offset_bytes[4]`。上游工厂造出来的是"小结构体"，内核却按"大结构体"去读，读到多出来的 32 字节是**未初始化内存（随机值）**，于是报 `plane N engine base offset is only valid for format 2, got <随机值>`，传输被拒。
- **怎么改**：把工厂所在模块的 `PageBufferShapeDesc` 这个名字重新指向插件类（`c_ops.PageBufferShapeDesc`），让内核收到完整结构体。
- **在流程中的位置**：传输前的最后一步，保证"快递单"字段齐全。

### 3.4 `lmcache_ascend/integration/sglang/npu_pool_views.py` —— 拆抽屉柜

- **它是谁**：让 LMCache 的 `SGLangUnifiedKVAdapter` 认识 SGLang 的**堆叠式** NPU KV 池。
- **坏在哪里**：上游 `_resolve_pool_tensors` 以为 `k_buffer/v_buffer` 是逐层 `list[Tensor]`，结果拿到的是多维张量，`if not k_buffer` 直接抛 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`。
- **怎么改**：把堆叠张量按层切出**零拷贝视图**，再把 `[页,页大小,头,头维]` 折叠成 `[页*页大小,头,头维]`（槽原生）。此外还带了 3 个 DeepSeek-V4 专属子补丁：
  - `install_dsv4_full_page_fold()`：把 DSV4 的多维 FULL 侧车池（C4 压缩池、DSA indexer）压平成 2-D 页原生。
  - `install_dsv4_skip_request_scoped()`：只登记与 FULL 页空间对齐的侧车池，剔除地址空间不一致的 C128。
  - `install_dsv4_validate_flatten()`：校验前把多维连续张量压平成 2-D。
- **在流程中的位置**：scheduler 里、构造连接器之前，把"抽屉柜"拆成"一层一层"。

### 3.5 `lmcache_ascend/integration/sglang/unified_layout_relay.py` —— 打包成内核认识的格式

- **它是谁**：跑在 **`lmcache server` 进程**里，把 SGLang 统一路径注册的扁平张量列表重排成昇腾内核认识的布局。
- **坏在哪里**：SGLang 把每个 KV 分量摊平成一个列表注册，服务端探测器一律判成 `NL_X_NB_BS_NH_HS`，而昇腾内核**不支持这个格式**，每次 store/retrieve 都在 `prepare_group` 被拒。
- **怎么改**：按随注册消息带来的 `EngineGroupInfo`（按 形状+dtype 分桶，恰好对应内核组）逐组重排：
  1. **K/V 分量** → 配成逐层 `(K_i, V_i)` 元组，格式 **16**。
  2. **其余平面**（MLA 潜变量、DSA 索引器、循环状态等）→ 看成不透明单平面元组，按块内 token 维切行，格式 **17**。
  - 全程只动 Python 嵌套和张量视图，**不拷贝数据**；用 `contextvars` 在 `create_cache_context` 和 `KVLayerGroupsManager` 之间传递改写后的分组声明，避免多线程串数据。
- **在流程中的位置**：gRPC 注册之后、真正搬字节之前。

### 3.6 `lmcache_ascend/integration/sglang/__init__.py` —— 占位包

- **它是谁**：一行 SPDX 声明，作用只是让 `lmcache_ascend/integration/sglang/` 被 Python 当作一个包。没有逻辑，但少了它 `npu_pool_views` 和 `unified_layout_relay` 就导入不了。

### 3.7 `lmcache_ascend/integration/patch/sglang/npu_model_compat.py` —— DeepSeek-V4 算子兜底

- **它是谁**：一组**可选的 SGLang 源码补丁**，需要显式运行（或调用 `apply_all()`）才会打到已安装的 SGLang 源码上。每次编辑都幂等、自动备份原文件、写入前做语法检查。
- **坏在哪里**：DeepSeek-V4 的 MHCA（多头压缩注意力）用到的几个算子，在昇腾 NPU 上**没有对应的底层实现**（例如 TileLang 没有 NPU 后端、`aclnnHcPost` 这个 CANN 算子在当前环境缺失），直接跑会报错或算错。
- **怎么改**：用"环境变量门控 + torch 兜底"的方式，把这些算子切到纯 torch 参考实现，CUDA 上保持原样。核心 5 处：
  - `_patch_dsv4_hc_pre`：`LMCACHE_ASCEND_FORCE_TORCH_HC_PRE` 时 `npu_hc_pre` 走 torch。
  - `_patch_conv_dtype`：统一因果卷积状态的数据类型。
  - `_patch_dsv4_hc_sinkhorn_torch`：`hc_split_sinkhorn` 的纯 torch 镜像（原内核是 TileLang，NPU 无后端）。
  - `_patch_dsv4_mhc_combine_torch`：`mhc_combine` 用 torch 归约。
  - `_patch_dsv4_npu_hc_post`：`LMCACHE_ASCEND_FORCE_TORCH_HC_POST` 时绕过缺失的 `aclnnHcPost`。
- **在流程中的位置**：这是**唯一不在 MP 数据链路里、而是修"模型本身算不动"**的文件。Qwen2.5B 这种标准密集模型用不到它，DeepSeek-V4 才需要。

---

## 4. 一张表总结：哪个文件管哪件事

| 文件 | 在哪运行 | 解决哪类"对不上" | 一句话作用 |
| --- | --- | --- | --- |
| `__init__.py` | 插件加载时 | 总开关 + 激活时序 | 依次武装 4 个补丁，各自独立容错 |
| `_compat.py` | 插件加载时 | 版本差异 | `init_logger` 新旧路径兼容 |
| `shape_desc_factory.py` | 传输前 | 结构体字段缺失 | 换成含昇腾专有字段的描述符 |
| `npu_pool_views.py` | SGLang scheduler | KV 池是堆叠式 | 堆叠池 → 逐层槽原生视图（+DSV4 折叠） |
| `unified_layout_relay.py` | lmcache server | 注册格式内核不支持 | 扁平列表 → 格式 16/17 元组 |
| `sglang/__init__.py` | — | 包占位 | 让目录成为合法 Python 包 |
| `npu_model_compat.py` | 手动执行 | DeepSeek-V4 算子缺口 | 环境变量门控 + torch 兜底 |

---

## 5. 四类问题总览（收尾一张图）

```
┌─────────────────── 适配要解决的四类问题 ───────────────────┐
│                                                            │
│  ① 激活时序   import lmcache 半初始化窗口                   │
│              → __init__.py 的 _seed_partial_device_ops      │
│              （不补则 MP 退化 torch，慢 8×，且不报错）        │
│                                                            │
│  ② KV 布局    堆叠池 / 扁平注册 / 16·17 格式                 │
│              → npu_pool_views + unified_layout_relay        │
│                                                            │
│  ③ 结构体     32 字节 vs 插件结构体                          │
│              → shape_desc_factory 重绑工厂类                 │
│                                                            │
│  ④ 模型算子   DeepSeek-V4 的 NPU kernel 缺口                 │
│              → npu_model_compat 环境变量门控 + torch 兜底    │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

**一句话总结**：`__init__.py` 是总开关；①③ 让"快递单"和"时序"不出错，② 把 SGLang 的"抽屉柜"拆开并打包成内核认识的格式，④ 让 DeepSeek-V4 这个模型本身在 NPU 上算得动。七者合起来，就是 SGLang 能以 LMCache MP mode 正常跑起来、并输出人话的全部秘密。
