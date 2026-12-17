# G4 对照数据定版（g4c）与实验矩阵

> 2026-12-15。任务 1（RCU-Token / 表示篇）· 待 GPU 的最高优先级实验。

## 1 相对初版 g4 的三个必要修正

| # | 问题 | 证据 | 修法 |
|---|---|---|---|
| 1 | **共享的 `[MOL:...]` token 混淆五种表示** | g4 全量中 **62.9%** 的序列含 `[MOL:<骨架>]`，该 token 五变体完全相同，唯一值 **33,569**，top-1k 仅覆盖 **76%** | 只保留**纯 has_lg** 子集 → `g4c`（train **161,755**）；序列里只剩「本变体中心 token + 共享 `[LG:...]` + `<sep>`」 |
| 2 | **词表预算不一致** | 唯一中心 token：char 46 / atom 75 / rcu 7,275 / attr 7,314 / frag 28,611（差两个数量级），不截断比的就不是"表示"而是"词表大小" | 统一截断：中心 token 取训练集 top-**4,000**；LG 共享词表频次 ≥2（五变体同一套 322 个）；未知落 `<unk_rcu>` |
| 3 | **`max_out=40` 截断 char** | char 序列 p95=57、p99=65、max=158（旧 g4）；原 `max_out=40` 会截掉 9.5% 样本 | 按变体 p99 设置：rcu 12 / char 70 / atom 40 / frag 16 / attr 24（实现见 `src/run_g4.py::MAX_OUT`） |

## 2 定版数据集（`data/processed/g4c/`）

| 变体 | 含义 | n_train | 输出词表 | 其中中心 / LG | 序列长 mean (p95) | tok 覆盖 train / test | 序列全在词表内 train |
|---|---|---|---|---|---|---|---|
| **rcu** | 类型化 token（方案 C） | 161,755 | 4,329 | 4,000 / 322 | **2.69** (5) | 99.5% / 99.1% | 98.7% |
| **char** | 同一 RCU 子图 SMILES 逐字符 | 161,755 | 371 | 42 / 322 | 24.0 (57) | 100% / 100% | 99.9% |
| **atom** | 子图原子环境 token | 161,755 | 398 | 69 / 322 | 15.36 (33) | 100% / 100% | 99.9% |
| **frag** | 子图 BRICS 片段 token | 161,755 | 4,329 | 4,000 / 322 | 4.3 (8) | 96.0% / 95.6% | 83.5% |
| **attr** | rcu + 属性（Δχ / pKa 档 / 位阻 / 杂化） | 161,755 | 4,329 | 4,000 / 322 | 7.59 (13) | 99.8% / 99.7% | 98.7% |

要点：
- **五种表示编码的是同一个对象**（同一 RCU 子图 + 同一 LG），仅粒度不同——不存在"信息量不同"的不公平；
- **vocab 预算相同**（4,000 + 322），差异只落在「用多少 token 表达同一子图」：rcu 2.7 个 token vs char 24 个 vs atom 15 个 vs frag 4.3 个；
- **frag 天生不封闭**（seq_cov 83.5%）：BRICS 片段长尾大，每 6 条就有 1 条含词表外片段 → 这是片段级的固有代价，正是「复用率」指标要量化的东西；
- train/test 的 tok 覆盖率几乎相同（如 rcu 99.5% vs 99.1%）→ 没有"测试词表外溢"的乐观偏差。

## 3 反应中心单元的「类型级损失」（审稿人必问）

| 口径 | 数值 |
|---|---|
| 高置信唯一 synthon（去映射号） | 371,760 |
| 其中可映射到 RCU token | 233,600 |
| 唯一 RCU token | **8,157** |
| **synthon / token 压缩比** | **28.6 : 1** |
| 每 token 覆盖的唯一 synthon 数 | mean 28.6｜median 1｜p95 26｜**max 37,863** |
| 最大 token | `[FG:aryl@C]` → **37,863** 个不同 synthon；`[FG:aniline@N]` → 18,429；`[SIG:O2-*-C3-O1-C3]` → 16,678 |

**读法**：RCU token 是**类型级**表示（"芳基碳"），不是结构级。这正是（a）它能在 4,000 词表内覆盖 99% 的原因，（b）它**无法还原具体分子结构**的原因 → 任务 2（RCU-Guide）必须用「产物 + RCU 条件 → 反应物 SMILES」的条件生成，而不能"由 RCU 重建反应物"。

## 4 数据效率子集（五变体共用同一批反应，seed 42）

`data/processed/g4c/subsets/frac_{01,05,10,25,50}.parquet`（仅 `idx` 列，由 `train.py --subset` 读取）

| 比例 | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|---|
| 条数 | 1,617 | 8,087 | 16,175 | 40,438 | 80,877 | 161,755 |

## 5 实验矩阵（`src/run_g4.py`）

| 队列 | 配置 | 次数 | 目的 |
|---|---|---|---|
| **main** | 5 变体 × 3 seed（42/43/44）× 20 epoch，满数据 | **15** | G4 主对照（同参数量 7.9M、同数据、同预算） |
| **eff** | 5 变体 × 5 比例 × 1 seed × 8 epoch | **25** | 数据效率曲线（达到同等 exact 需要多少条反应） |
| ood | 用 main 的 best.pt 在 scaffold / time 划分评测 | 0（只推理） | 泛化（`src/eval_ood.py`） |

指标：`exact`（整条序列全对，主指标）、`tok_acc`、`reuse`（非 unk 比例，反映词表覆盖）、以及**每变体的序列长度**作为 intrinsic 成本。

**判读口径（先写死，防事后解释）**：
- 若 rcu 在 `exact` 或 `数据效率` 上优于 char/atom/frag → 主张"类型化 token 更可学"；
- 若 char/atom 的 `tok_acc` 更高但 `exact` 更低 → 属"长序列的 exact 惩罚"，须同时报 `tok_acc` 与「每序列 token 数」，并改用**数据效率**作主判据；
- 若 frag 在低数据下优于 rcu → 说明"片段级在少样本时更稳"，如实报告（这正是 attr/负结果同篇 的写法）；
- 若 attr ≤ rcu（预期）：属性在当前任务里是**确定性派生**（Δχ/hyb/位阻都由 RCU token 唯一决定），不带来新信息 → 报为"属性层在本任务无增益，需在任务 2/3 的条件生成与副产物任务中检验其价值"。

## 6 算力需求（等用户确认，未租）

| 项 | 估算 |
|---|---|
| 单步耗时（T4 实测基线：rcu 436k 数据 0.34 s/step） | 161k → 632 step/epoch → **约 3.6 min/epoch（rcu，T4）** |
| 4090 相对 T4 | 约 3–5×（Transformer 前向主导） |
| main 15 run | 约 **8–14 GPU·h**（4090；char 最慢、rcu 最快） |
| eff 25 run（子集小） | 约 **3–5 GPU·h** |
| **合计** | **12–20 GPU·h** |
| 费用 | 4090 ¥1.8–2.5/h → **¥25–50**；含调试试错预算 **≤ ¥100** |
| 窗口 | 2 天（按量计费、关机不计费） |

**替代（不租）**：把 `deliver/rcu-g4c.zip`（35 MB）上传 Kaggle 作为 Dataset，由我推送 15+25 个 kernel 跑；缺点是免费队列排队数小时/次、每周约 30 GPU·h 配额 → 需 2–4 周，且 char/atom 更慢会挤占配额。

## 7 资产清单

| 路径 | 内容 |
|---|---|
| `data/processed/g4c/{rcu,char,atom,frag,attr}/{train,val,test}.parquet` + `vocab.json` | 定版训练数据（39 MB） |
| `data/processed/g4c/summary.json` | 全部统计 |
| `data/processed/g4c/subsets/frac_*.parquet` | 数据效率子集 |
| `deliver/rcu-g4c.zip` | 35 MB，可直接上传 Kaggle |
| `src/build_g4_final.py` | 定版构建（去 MOL、统一词表、子集） |
| `src/run_g4.py` | 实验编排（main/eff，可 --dry-run、--resume） |
| `src/train.py` | 新增 `--max-out/--subset/--seed` |
| `reports/P2_rcu_collapse.json` | 类型级损失统计 |


## 8 OOD 配套（2026-12-15 补）

scaffold 划分修正后（见 `P3_序列化与三套划分.md` §6），同步重建了 scaffold 划分版的 G4 数据：

| 目录 | 划分 | n_train | 说明 |
|---|---|---|---|
| `data/processed/g4c/` | random（canon_key 分组） | 161,755 | G4 主对照（同分布） |
| `data/processed/g4c_scaf/` | **scaffold（clean Murcko）** | 167,794 | OOD——训练集/测试集骨架零重叠 |

`g4c_scaf` 实测（rcu）：tok_cov train 99.6% / **test 98.5%**（略低于 random 的 99.1%——这正是"新骨架"带来的词表外溢，属 OOD 的真实代价）。五变体口径一致。

**OOD 队列**：`python -m synthon_token.src.run_g4 --mode ood --seeds 42 --device cuda`
（5 变体 × 1 seed × 20 epoch，输出 `runs/g4/ood/{v}/seed42/`；评测用
`src/eval_ood.py --split test`，已本地验证可跑）。

**预算修正**：ood 5 run 与 main 同量级 → 再加约 3–6 GPU·h；**总计 ≈ 15–26 GPU·h → ¥30–65**，预算上限仍 ≤ ¥100。
