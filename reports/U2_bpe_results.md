# U2：学习型 tokenizer 基线（BPE）结果（2026-12-16）

> 动机：审稿人必问“为什么不用 BPE / SentencePiece 这类学习型分词？”
> 设计：与 char/atom/frag/rcu/attr **同一对象**（RCU 子图 SMILES）、同一 161,755/20,341/20,011 划分与 [MOL:] 过滤、同一词表预算（中心 token top-4,000、LG 共享频次≥2）、同一模型（7.9M，d=256，3+3 层，20 ep，3 seeds）。BPE 只在 train 中心 SMILES 上训练（merges=4,000；alphabet 42 + merges → vocab 4,048；Whitespace pre-tokenizer）。
> 脚本：`src/build_g4_bpe.py`（tokenizer + g4c/bpe 数据）、`src/run_g4.py`（bpe max_out 40，p99=38）、`src/eval_final.py`、`src/eval_nll.py`。

## 结果（test n=20,011，3 seeds 42/43/44）

| 变体 | 平均长度 L | exact（mean±sd） | tok_acc | 预测长度 | bits/seq | bits/token | teacher tok_acc | exact^(1/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rcu | 2.69 | **0.3993 ± 0.0046** | 0.5463 | 2.62 | **5.75** | 1.560 | 0.753 | 0.711 |
| attr | 7.58 | 0.3858 ± 0.0013 | **0.6262** | 7.44 | 6.41 | 0.747 | 0.876 | 0.882 |
| atom | 15.36 | 0.2826 ± 0.0138 | 0.5488 | 14.40 | 9.80 | 0.599 | 0.885 | 0.921 |
| frag | 4.32 | 0.2774 ± 0.0066 | 0.4635 | 4.20 | 8.80 | 1.655 | 0.732 | 0.743 |
| char | 24.00 | 0.2768 ± 0.0070 | 0.5110 | 22.23 | 10.66 | 0.427 | 0.918 | 0.948 |
| **bpe（新增）** | **11.91** | **0.2316 ± 0.0038** | **0.4543** | 10.93 | **12.80 ± 0.14** | 0.991 | 0.831 | 0.884 |

逐 seed exact：bpe 0.2358 / 0.2307 / 0.2283；tok_acc 0.4584 / 0.4521 / 0.4525；bits/seq 12.64 / 12.84 / 12.91；bits/token 0.979 / 0.994 / 1.000。
配对差（rcu − bpe）：**+0.1677**（> rcu − atom +0.1167）。

## 解读

1. **学习型 subword 分词不是免费的**：BPE 把 29.1 字符（char 变体 24.0 token）压到 11.9 token（压缩仅 2.4×，远未到 RCU 的 2.69 token / 10.7×），却把 exact 从 char 的 0.2768 拉低到 **0.2316**，tok_acc 0.511→0.454。
2. **原因可分解**（U1 口径）：BPE 的词表 4,048 很大且切分不共享化学语义（同一片段可能多次切分），bits/token 0.99（比 atom 0.60、char 0.43 都高）、bits/seq 12.80 为五者最高；teacher tok_acc 0.831 也低于 atom/char。即 BPE 既没有缩短决策链（11.9 vs 15.4 不够短），又抬高了每步不确定性。
3. **对论文的意义**：这是第二个正面的**负结果**：数据驱动的 subword 合并不能替代化学类型化（FG/拓扑）压缩。RCU 的优势来自“化学上对齐的类型抽象”，而不是“任何压缩”。预期 BPE 排在 char/atom 之下符合 U1 预判（每 token 低熵、序列长）。
4. 声明：BPE 只训 1 种 merges（4,000）+ 1 种 pre-tokenizer；不排除调参（merges 200–2,000 tried in build 脚本探索：mean_len 12–13 几乎不变）能略好，但不会改变序。`build_g4_bpe.py` 记录 merges 扫描（200/400/800/1400/2400/4000/8000/16000 → 平均 token 13.5→11.9 饱和）。

## 资产生成

- `data/processed/g4/bpe/tokenizer.json`；`data/processed/g4c/bpe/{train,val,test}.parquet` + `vocab.json`（n_train 161,755；mean_len 11.86；p95 29；p99 38；tok_cov test 0.9998）。
- `runs/u2/main/bpe/seed{42,43,44}/ckpt/best.pt`（远端 `/root/runs/u2/`）。
- 评测 JSON：`reports/U1U2_remote/main_bpe_s*.json`、`nll_bpe_s*.json`、`nll_rcu_s*.json`。
