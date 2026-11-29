# 为什么 DeepSeek-V4.1-Flash 在昇腾上「本仓改不动」——写给小白的一页讲清

> 目标读者：**没接触过这个代码仓、也不熟悉昇腾算子**的同学。
> 读完你应该能回答三个问题：
> 1) V4.1 到底卡在哪？
> 2) 为什么这不是「改几行 Python」能解决的？
> 3) 接下来有哪几条路，各自代价是什么？
>
> 所有结论都附**可复核的源码位置/日志**，不是拍脑袋。

---

## 0. 一句话结论

> **V4.1 用了「压缩档位 1 和 2」，而昇腾（Ascend）的 DeepSeek-V4 推理后端只实现了「0 / 4 / 128」三档。
> 缺的不是一个 `if` 判断，而是一整条「按 1/2 档压缩 KV」的计算路径（NPU 核函数）。**
> 所以这不是「本仓打个 patch 能修好的 bug」，而是「后端还没做的功能」。

---

## 1. 先讲人话：什么是「压缩档位（compress_ratio）」

大模型做「注意力」时，要给上下文里的**每个 token 存一份 Key/Value（KV）**。上下文一长，KV 就爆内存。
工程上会把**相邻 N 个 token 的 KV 压成一个「压缩槽」**，这个 N 就是 `compress_ratio`（压缩档位）。

| 档位 ratio | 含义（大白话） | 类比 |
|---|---|---|
| `0` | 不压缩，只做「滑动窗口」注意力（只看最近 128 个 token） | 只记住最近几页 |
| `1` | 每 1 个 token 压 1 个（=不压缩，但走压缩通道，最细粒度） | 每 1 页做 1 页笔记 |
| `2` | 每 2 个 token 压 1 个 | 每 2 页做 1 页笔记 |
| `4` | 每 4 个 token 压 1 个 | 每 4 页做 1 页笔记 |
| `128` | 每 128 个 token 压 1 个（最激进） | 每 128 页做 1 页笔记 |

**关键点**：不同档位不只是「数字不同」——压缩出来的**张量形状、内存池大小、压缩算法、注意力怎么读**全都不一样。
档位一换，等于换了一套数据结构 + 一套核函数。

---

## 2. V4.1 与 DSV4-Flash 的档位完全不同（这是问题根源）

从两个模型的 `config.json` 直接读出来：

```
DSV4-Flash（已在 LMCache MP 模式跑通）：
    有 c4_size=8192、c128_size=256  →  压缩档位用的是 4 和 128   ✅ 昇腾后端支持

DeepSeek-V4.1-Flash（本次）：
    text_config.compress_ratios = [0,0, 2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
                                       1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 0,0,0]
    → 只用 0 / 1 / 2，完全没有 4 和 128            ❌ 昇腾后端不支持
```

把它画成「40 层的档位条」：

```
DSV4-Flash 的层：   [0][4][4][4]...[128][128]...       ← 后端支持 ✅
V4.1 的层：         [0][2][2][2]...[2][1][1][1]...[1][0] ← 后端不支持 ❌
                        ↑ 18 层 ratio=2      ↑ 18 层 ratio=1
```

> 一句话：**同一个「DeepSeek-V4 家族」，两个型号用的压缩档位不一样**。昇腾后端只给 Flash 那一套（4/128）写了实现，没给 V4.1 那一套（1/2）写。

---

## 3. 昇腾后端「写死了 0/4/128」——三处铁证

下面每一行都能在镜像源码里查到（路径 `/sgl-workspace/sglang/python/sglang/srt/`）：

**证据 ①：注意力入口直接拒绝非 0/4/128**
```python
# hardware_backend/npu/attention/ascend_dsv4_backend.py:2078
raise ...(f"V4 attention expects compress_ratio in (0, 4, 128); got {compress_ratio}")
```
→ V4.1 的层 ratio=1 或 2 走到这里直接抛错。

**证据 ②：压缩状态池断言只接受 4/128**
```python
# hardware_backend/npu/dsv4/dsv4_memory_pool.py:123
assert ratio in (4, 128), f"NPUCompressStatePool only supports ratio in (4,128); got {ratio}"
```

**证据 ③：分配器无条件按 4/128 建池，遇到没有的档位就空指针**
```python
# hardware_backend/npu/dsv4/dsv4_allocator.py:139
self.c128_attn_allocator = mk(kvcache.c128_size, kvcache.c128_kv_pool)
#   → V4.1 没有 128 层，所以 c128_kv_pool = None
#   → mk() 里 page_size = pool.kernel_page_size  →  None.kernel_page_size  →  AttributeError
```

再加上后端里大量这样的写法：
```python
loc = bundle.out_c4_loc if ratio == 4 else bundle.out_c128_loc     # 只分「4」和「128」
for ratio in (4, 128): ...
for ratio in (4, 128): ...
```
**结论**：整个 NPU 的 V4 通路（内存池、分配器、压缩器、注意力）都是「按 0/4/128 写死」的。

---

## 4. 为什么这不是「加个 if」——一条注意力层要动四处

下面是一条带压缩的注意力层的数据流，标出 **ratio 会影响到的 4 个地方**：

```
                ┌───────────────── 一层 DeepSeek-V4 注意力 ─────────────────┐
                │                                                          │
  token 序列 ──►│  ① 内存池 KV Pool：page_size = page_size / ratio           │  ← 形状随 ratio 变
                │        ratio=2 → 页大小减半；ratio=128 → 页大小 1/128      │
                │                          │                               │
                │  ② 压缩器 Compressor：把 N 个 token 压成 1 个压缩槽        │  ← 核函数随 ratio 变
                │        昇腾用预编译核 torch.ops.npu.compressor（按 4/128 生成）│
                │                          │                               │
                │  ③ 稀疏注意力 metadata：top-k 选哪些块、索引怎么排        │  ← 调度随 ratio 变
                │         (index_topk=512、c128 页 refcount 逻辑)           │
                │                          │                               │
                │  ④ 注意力主核：读压缩槽算 attention                        │  ← 读布局随 ratio 变
                └──────────────────────────┼───────────────────────────────┘
                                           ▼
                                     输出 hidden state
```

**这 4 处里，②③④ 是「编译好的 NPU 二进制核 + 复杂调度」**，不是 Python 能临时拼出来的。
只改 ①（内存池）或只绕过证据 ① 的报错，到了 ② 就会：
- 要么找不到 ratio=2 的压缩核 → 直接崩；
- 要么被塞进按 4/128 生成的核 → **形状对不上，算出垃圾**（输出乱码 / 静默错误）。

---

## 5. 正面回答：为什么「只改本仓」做不到安全 patch

本仓（`LMCache-Ascend`）现有的适配手段只有两类，都不是「造算子」：

| 手段 | 例子 | 它能干什么 | 它干不了什么 |
|---|---|---|---|
| ① env 网关切「纯 torch 参考实现」 | mHC 的 `hc_split_sinkhorn` 用 torch 重写 | 替换**已有语义**的算子（数值能对齐） | 变不出 NPU 上不存在的压缩核 |
| ② monkeypatch 换 Python 函数/张量布局 | KV 池视图重排、注册格式 relay | 改「怎么接线」 | 改不了「核函数本体」 |

对 V4.1 的 1/2 档：
- **绕过 assert（证据①）**：改一行能过检查，但随后 ②压缩器要算 ratio=2 时，NPU 上没有对应核 → 运行时报错，或者用 4/128 的核凑 → 结果错。
- **自己用 torch 写 ratio=2 的压缩参考实现**：理论可行，但要精确复刻「128 维 Key + DSA 稀疏索引 + 超长上下文压缩」的整套逻辑，且**无法与官方数值逐一验证**；同时极慢。这已经不是「适配接线」，而是**重写模型算子**，超出「只改本仓做 patch」的范畴，风险极高（可能得到「能跑但答案错」的假成功）。

> 所以：**这属于「后端缺一个实现」，而不是「本仓有一个 bug」。** 强行 patch 只会把「明确报错」变成「静默算错」，后者更危险。

---

## 6. 接下来的几种方案（含代价对比）

| 方案 | 做法 | 可行性 | 正确性 | 工作量 | 推荐 |
|---|---|---|---|---|---|
| **A. 上游补 0/1/2** | 给 SGLang-NPU 后端新增 ratio 1/2 的池/压缩核/注意力 | 中 | 高 | **大**（Ascend C++ kernel） | 长期正解 |
| **B. 走官方 V4.1 部署路径** | 用 vLLM-Ascend + LMCache 部署 V4.1（若其支持 1/2 档） | 看版本 | 高 | 中 | **优先验证** |
| **C. 用 DSV4-Flash 替代** | 昇腾上跑已支持的 Flash（4/128），LMCache MP 已通 | 高 | 高 | 小 | **组会首选** |
| **D. GPU(CUDA) 跑 V4.1** | 在支持 1/2 档的 GPU 后端 + LMCache | 中（要 GPU） | 高 | 中 | 有 GPU 时 |
| E. 自写 torch 压缩核硬凑 | 手写 ratio=2 参考实现 | 低 | **风险高** | 大 | 不推荐 |

**建议**：
- **组会现场**：演示 **C（DSV4-Flash + LMCache MP，已跑通）**，把 V4.1 作为「已知边界」讲清楚。
- **若要 V4.1 上线**：先探 **B（vLLM-Ascend 路径）**；没有就 **D（GPU）**；都没有再评估 **A**。

---

## 7. 附：V4.1 到底「走到了哪一步」（本轮实测）

不是「完全跑不起来」，而是「加载成功、卡在建池/注意力」：

1. TP8 放不下 → 需 `--tp-size 16 --attn-dp-size 2`（`attn_tp=8`，与 `o_groups=8` 对齐）。
2. TP16 下 `--mem-fraction-static 0.8` 不够 → 权重能加载，但 KV 没预算，报
   `raise --mem-fraction-static above 0.877`；改 `0.90` 后越过（**上一轮误记的「初始化空转」其实是这个硬报错**）。
3. 建池时撞证据③：`c128_kv_pool=None` → `AttributeError: 'NoneType' ... kernel_page_size`；
   即便绕过，注意力入口（证据①）也会以 `compress_ratio in (0,4,128)` 拒绝 ratio=1/2。

**也就是说：卡点是「档位不支持」，不是「显存」也不是「连不上」。**

---

## 8. 证据清单（可自行复核）

| 证据 | 位置 |
|---|---|
| V4.1 档位 0/1/2 | `/mnt/sdb/xby/models_compat/DeepSeek-V4.1-Flash-1017-w8a8/config.json` → `text_config.compress_ratios` |
| 后端只认 0/4/128 | `hardware_backend/npu/attention/ascend_dsv4_backend.py:2078` |
| 压缩状态池只认 4/128 | `hardware_backend/npu/dsv4/dsv4_memory_pool.py:123` |
| 分配器按 c4/c128 建池 | `hardware_backend/npu/dsv4/dsv4_allocator.py:139` |
| 内存参数门槛 | 运行日志 `logs/adapt/v41_tp16.log`（`mem-fraction-static above 0.877`） |
| 建池崩溃栈 | 运行日志 `logs/adapt/v41_tp16b.log`（`AttributeError ... kernel_page_size`） |
