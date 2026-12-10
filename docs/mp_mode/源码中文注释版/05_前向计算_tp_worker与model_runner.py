# -*- coding: utf-8 -*-
"""
【源码中文注释版 · 第 5 篇】前向计算：tp_worker → model_runner → 采样出下一个 token
对应调用图：图 2 的 S6-1、S6-2（S6 run_batch 的内部展开）

本篇你将学到的 Python 语法：
  torch.Tensor（张量）、with 多个上下文管理器、getattr 带默认值、
  bool() 与 and 短路求值、四分支 if/elif 分派
"""


# =============================================================================
# 一、srt/managers/tp_worker.py :: forward_batch_generation（L622，节选）
#    —— 第 4 篇 run_batch() 调用的就是它
# =============================================================================
    def forward_batch_generation(
        self,                                    # self = TpModelWorker 实例
        batch: Optional[ScheduleBatch],          # 调度器组好的批（请求列表+元信息）
        forward_batch: Optional[ForwardBatch] = None,  # 可选：直接给现成的批
        pp_proxy_tensors: Optional[PPProxyTensors] = None,  # 流水线并行用的中间张量
        # ...(其余参数省略)...
    ) -> GenerationBatchResult:                  # 返回值类型标注
        # ★ 第 1 步：把"调度批"翻译成"前向批" ★
        # ScheduleBatch 是调度器眼里的批（请求、队列状态……）；
        # ForwardBatch 是模型眼里的批（input_ids 张量、位置编号、KV 池下标……）。
        # init_new 是类方法（第 2 篇讲过 @classmethod），负责这个翻译。
        forward_batch = ForwardBatch.init_new(
            batch,
            self.model_runner,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=False,
        )

        # ★ 第 2 步：跑模型前向 ★
        # model_runner.forward 内部会调 _forward_raw（第二节），
        # 返回值 out 里的 logits_output 就是模型输出的 logits（见第三节解释）。
        out = self.model_runner.forward(
            forward_batch,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph
        # ↑ 【Python 基础 34：一行给两个变量赋值】
        # 右边是元组 (a, b)，左边拆开接住，等价于两行分别赋值。

        # ★ 第 3 步：打包结果 ★
        # GenerationBatchResult：一次前向的结果包（logits、是否能用图模式等）
        batch_result = GenerationBatchResult(
            logits_output=logits_output,
            can_run_cuda_graph=can_run_cuda_graph,
            # ...(专家分布统计等字段省略)...
        )

        # ★ 第 4 步：采样（源码在函数更深处，这里讲主干）★
        #   batch_result.next_token_ids = self.model_runner.sample(
        #       logits_output, forward_batch
        #   )
        # 即第三节的 sample()：从 logits 里按概率抽出一个 token 作为"下一个词"。
        # 返回后回到第 4 篇的 run_batch，结果进 result_queue 排队等处理。
        # ...(流水线并行非末段、投机采样等分支省略)...
        return batch_result


# =============================================================================
# 二、srt/model_executor/model_runner.py :: _forward_raw（L1963，节选）
#    —— 真正调模型 forward 的地方，四条执行路径
# =============================================================================
    def _forward_raw(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors],
        # ...(其余参数省略)...
    ) -> ModelRunnerOutput:
        # 【Python 基础 35：getattr(对象, "属性名", 默认值)】
        # 比较安全的取属性写法：模型有 prepare_for_forward 这个方法就取出
        # 函数对象，没有就得到 None，不会报错。
        prepare = getattr(self.model, "prepare_for_forward", None)
        if prepare is not None:
            prepare(forward_batch)      # 有的话，先让模型做一次前向准备

        # 【基础 14 复习：with 可以同时管多个上下文】
        # 这里一次进入两个上下文：模型配置覆盖 + 前向上下文 ctx_mgr，
        # 退出时自动清理，等价于两层嵌套 with。
        with (
            get_model().override(shared_experts=self.model.shared_experts_config),
            ctx_mgr,
        ):
            # ---- 判断能不能用"图模式"跑 ----
            # 【基础 36：and 短路求值 + bool()】
            # A and B and C：左边一旦是 False，右边不再计算，整体为 False。
            # 条件是：这批是 decode 模式 且 建好了图运行器 且 图运行器
            # 说"这批的形状我能跑"——三条都成立才允许走图模式。
            can_run_graph = bool(
                mode_check()
                and self.decode_cuda_graph_runner
                and self.decode_cuda_graph_runner.can_run_graph(forward_batch)
            )

            # ★ 路径 1：decode 图模式（最快，逐 token 生成阶段走这里）★
            # 图模式 = 把整个模型的一次前向预先"录制"成一张固定的算子图，
            # 之后每步直接"回放"，免去 Python 逐算子下发的开销。
            # （NPU 上对应的是图模式/算子融合，思想相同。）
            if can_run_graph:
                ret = self.decode_cuda_graph_runner.execute(
                    forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=True)

            # ---- 下面是"现场执行"（eager，直算）的三条路径 ----
            # 路径 2：分层 prefill（大 prompt 拆层算，特定优化，少用）
            if forward_batch.forward_mode.is_split_prefill():
                ret = self.forward_split_prefill(forward_batch, ...)

            # 路径 3：prefill 图模式（算 prompt 阶段用图加速）
            elif (
                forward_batch.forward_mode.is_extend(...)
                and self.prefill_cuda_graph_runner is not None
                and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)
                # ...(其余条件省略)...
            ):
                ret = self.prefill_cuda_graph_runner.execute(...)

            # 路径 4：最普通的直算（兜底路径，什么优化都不用）
            else:
                ret = self.forward(...)   # 内部调 model.forward(...)，
                # 一层一层跑 Transformer，每层都读写 KV cache 池

            # 不论走哪条路径，出来都统一包装成 ModelRunnerOutput
            return ModelRunnerOutput(logits_output=ret, can_run_graph=False)


# =============================================================================
# 三、model_runner.sample（L2103，节选）—— 从 logits 里抽下一个 token
# =============================================================================
    def sample(
        self,
        logits_output: LogitsProcessorOutput,  # 模型原始输出
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """
        【Python 基础 37：torch.Tensor 张量】
        Tensor 是 PyTorch 的核心数据结构：一个多维数组，可以整个放在 NPU 上，
        支持批量数学运算。模型的所有输入输出都是 Tensor。

        【什么是 logits】
        模型最后一层输出的是"词表得分表"：长度 = 词表大小（几万~十几万），
        每个数表示"下一个词是这个 token"的原始得分（可为任意大小，未归一化）。
        """

        # 第 1 步：预处理 logits —— 按每个请求的采样参数做数学变换：
        #   temperature（温度）：logits / temperature，越小分布越尖锐
        #   top_p / top_k：只保留得分靠前的一部分候选
        #   语法约束（grammar）：把不合法 token 的得分压到 -inf
        #   （_preprocess_logits 内部完成，源码细节省略）
        self._preprocess_logits(
            logits_output, forward_batch.sampling_info
        )

        # ...(水印等特殊分支省略)...

        # 第 2 步：真正采样（源码更深处）：
        #   next_token_ids = sampler(logits_output.next_token_logits, ...)
        # 默认策略：把 logits 过 softmax 变成概率分布，再按分布随机抽一个 token；
        # greedy（贪心）策略：直接取得分最大的那个 token。
        # 抽出来的 token id 存进 next_token_ids 张量（批里每个请求一个）。
        # 它随 batch_result 回到调度器 → 第 4 篇的 process_batch_result
        # → 第 6 篇的 detokenizer 把它翻译成文字。
        # ...(返回 next_token_ids)...
