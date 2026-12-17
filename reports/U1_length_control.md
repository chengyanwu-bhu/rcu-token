# U1：长度控制 / 信息量分析（2026-12-16，CPU teacher-forcing + 贪心解码）

> 目的：检验 G4 的 exact 优势是不是"目标序列更短"的 artifact。
> 数据：`data/processed/g4c/{v}/test.parquet`（n=20,011，从未参与选模）；三 seed（42/43/44）的 `best.pt`。
> 脚本：`src/eval_nll.py`（teacher-forced NLL，含 EOS 不含 PAD）；汇总 `src/u1_summarize.py`；原表 `reports/U1_nll/U1_summary.csv`。

## 结果（mean over 3 seeds；exact/tok_acc 为修正口径的贪心解码）

| 变体 | 参考长度 L | bits/seq | bits/token | unigram bits/token | teacher tok_acc | 贪心 exact | 贪心 tok_acc | exact^(1/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **rcu** | **2.69** | **5.75 ± 0.07** | 1.560 ± 0.019 | 5.18 | 0.753 ± 0.003 | **0.3993** | 0.5463 | 0.711 |
| attr | 7.58 | 6.41 ± 0.02 | 0.747 ± 0.002 | 5.40 | 0.876 ± 0.001 | 0.3858 | **0.6262** | 0.882 |
| atom | 15.36 | 9.80 ± 0.43 | 0.599 ± 0.027 | 4.15 | 0.885 ± 0.007 | 0.2826 | 0.5488 | 0.921 |
| frag | 4.32 | 8.80 ± 0.13 | 1.655 ± 0.024 | 6.34 | 0.732 ± 0.004 | 0.2774 | 0.4635 | 0.743 |
| char | 24.00 | 10.66 ± 0.18 | 0.427 ± 0.007 | 4.00 | 0.918 ± 0.002 | 0.2768 | 0.5110 | 0.948 |

- `bits/seq` = 整条目标序列的 NLL（bits），即模型眼里"这条序列还剩多少信息"；`exact^(1/L)` = 全对路径上的平均每 token 正确率。
- `unigram bits/token` 是训练集 token 先验的熵（不含上下文）；模型远低于先验（negative excess bits）说明产物条件提供了大量信息。

## 解读（关键，须据此改写论文叙事）

1. **exact 排序与 bits/seq 排序一致**：rcu 5.75 < attr 6.41 < frag 8.80 < atom 9.80 < char 10.66。
   整序列层面的优势 = **每条序列要连续预测的独立决策更少、需要传输的残余信息更少**（rcu 比 atom 少 4.0 bits/seq ≈ 58%）。
2. **但每 token 层面 RCU 并不更好**：bits/token 1.56 是五者中最高之一（frag 1.66）；teacher-forced token 准确率 0.753 显著低于 atom 0.885 / char 0.918 / attr 0.876；贪心 tok_acc 0.546 与 atom 0.549 持平。
   `exact^(1/L)`：rcu 0.711 < attr 0.882 < atom 0.921 < char 0.948 —— 说明 atom/char 的每个 token 更"好猜"，只是需要 15–24 个连续正确。
3. **因此，严谨说法是**：RCU 把"反应中心类型 + 离去基团档"压缩成 2.7 个**高信息密度**的决策（1.56 bits/token），在相同模型/数据/预算下换来整序列 exact +11.7 pt 与 10× 数据效率；**代价是每条序列只携带 5.75 bits 残余信息**（类型级有损，28.6:1 塌缩），且每个 token 的条件准确率并不高于原子/字符表示。
4. **对论文的意义**：不能写"RCU 在每个 token 上更可学"。应写成「**决策链压缩（decision-chain compression）**」：在固定 seq2seq 接口与预算下，表示粒度决定"要连续做对多少步、每步带多少信息"；exact 指标系统性奖励短目标，本文同时报告 bits/seq 与 bits/token 作为校正口径。是否带来真实下游收益必须由 U6（端到端反应物生成）检验。
5. **对 U2（BPE）的预测**：BPE 平均 11.9 token、更像 char/atom（每 token 低熵、序列长），预期 exact 落在 atom/char 附近（~27–30%），而 bits/seq 更接近 8–10 bits —— 若成立，说明"化学结构化的短 token"（RCU/FG→类型）才是压缩来源，数据驱动的 subword 合并做不到同等压缩。
