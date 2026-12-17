"""把 G4 五变体定版为「可训数据」：去 MOL 混淆 + 统一词表预算 + 数据效率子集。

两个必须处理的问题（见 reports/P4_G4_数据定版.md）：

1. **去掉共享的 `[MOL:]` token**。g4/{v} 里 62.9% 的样本含 `[MOL:<骨架>]`，
   该 token 在五个变体中完全相同、且唯一值 33,569（top1k 仅覆盖 76%）。
   它会把"表示之间的差异"稀释掉（每个变体都得先学会这个 33k 词表的长尾）。
   → 本脚本只保留**纯 has_lg** 的子集（train 161,755 条），此时序列里只剩
     「本变体的中心 token + 共享的 [LG:...] + <sep>」，差异归因干净。

2. **统一中心词表预算**。五个变体的唯一中心 token 数差两个数量级
   （char 46 / atom 75 / rcu 7,275 / attr 7,314 / frag 28,611）。
   若不截断，比较的是"词表大小"而不是"表示"。→ 一律取训练集频次 top-K（K=4000），
   其余落 `<unk_rcu>`；LG 共享词表取频次 ≥2（五变体同一套）。
   覆盖率（reuse）作为**表示自身的性质**单独报告，不作为调参结果。

输出：`data/processed/g4c/{v}/{train,val,test}.parquet` + `vocab.json`，
以及 `data/processed/g4c/subsets/frac_{1,5,10,25,50}.parquet`（仅 idx，五变体共用）。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SPECIAL = ["<pad>", "<sos>", "<eos>", "<sep>", "<unk_rcu>", "<unk_mol>", "<unk_lg>"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "synthon_token/data/processed/g4"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/data/processed/g4c"))
    ap.add_argument("--center-k", type=int, default=4000, help="中心 token 词表上限（五变体相同）")
    ap.add_argument("--lg-min", type=int, default=2, help="LG 共享词表最小频次")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    variants = ["rcu", "char", "atom", "frag", "attr"]
    summary: dict = {"center_k": a.center_k, "lg_min": a.lg_min, "variants": {}}

    # 先固定子集（五变体共用同一批反应）
    ref = pd.read_parquet(src / "rcu/train.parquet", columns=["idx", "seq"])
    ref = ref[~ref.seq.str.contains(r"\[MOL:", regex=True)].reset_index(drop=True)
    sub_dir = out / "subsets"
    sub_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ref))
    for pct in (1, 5, 10, 25, 50):
        k = max(1, int(len(ref) * pct / 100))
        ids = ref.idx.values[perm[:k]]
        pd.DataFrame({"idx": ids}).to_parquet(sub_dir / f"frac_{pct:02d}.parquet", index=False)
    summary["subset_sizes"] = {f"frac_{p}": int(max(1, int(len(ref) * p / 100))) for p in (1, 5, 10, 25, 50)}

    for v in variants:
        vd = out / v
        vd.mkdir(parents=True, exist_ok=True)
        parts = {}
        for sp in ("train", "val", "test"):
            d = pd.read_parquet(src / v / f"{sp}.parquet")
            d = d[~d.seq.str.contains(r"\[MOL:", regex=True)].reset_index(drop=True)
            parts[sp] = d
        tr = parts["train"]

        # 词表：中心 token top-K（按频次）+ LG 共享（频次 ≥ lg-min）
        c_cnt, lg_cnt = Counter(), Counter()
        for s in tr.seq:
            for t in s.split():
                if t.startswith("[LG:"):
                    lg_cnt[t] += 1
                elif t not in SPECIAL:
                    c_cnt[t] += 1
        center = [t for t, _ in c_cnt.most_common(a.center_k)]
        lg_tok = [t for t, c in lg_cnt.most_common() if c >= a.lg_min]
        out_tokens = SPECIAL + center + lg_tok
        vset = set(out_tokens)

        # 输入字符表（同 train）
        chars = sorted(set("".join(tr["prod"].tolist())))
        in_chars = ["<pad>", "<unk>"] + chars

        for sp, d in parts.items():
            d.to_parquet(vd / f"{sp}.parquet", index=False)

        # 覆盖率统计（token 级 / 序列级）
        def cov(d: pd.DataFrame) -> dict:
            tok_in = tok_all = seq_ok = 0
            for s in d.seq:
                ok = True
                for t in s.split():
                    tok_all += 1
                    if t in vset:
                        tok_in += 1
                    else:
                        ok = False
                seq_ok += int(ok)
            return {"tok_cov": round(tok_in / max(1, tok_all), 4),
                    "seq_cov": round(seq_ok / max(1, len(d)), 4)}

        lens = tr.seq.str.split().str.len()
        meta = {
            "variant": v,
            "input_chars": in_chars,
            "output_tokens": out_tokens,
            "sep": "<sep>",
            "meta": {
                "n_train": int(len(tr)),
                "n_val": int(len(parts["val"])),
                "n_test": int(len(parts["test"])),
                "n_out_tokens": len(out_tokens),
                "n_center_vocab": len(center),
                "n_lg_vocab": len(lg_tok),
                "center_unique_train": int(len(c_cnt)),
                "center_instances_train": int(sum(c_cnt.values())),
                "seq_len_mean": round(float(lens.mean()), 2),
                "seq_len_p95": int(lens.quantile(0.95)),
                "seq_len_max": int(lens.max()),
                "coverage": {sp: cov(parts[sp]) for sp in ("train", "val", "test")},
            },
        }
        (vd / "vocab.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        summary["variants"][v] = meta["meta"]
        m = meta["meta"]
        print(f"[{v}] n {m['n_train']:,} | out_vocab {m['n_out_tokens']:,} "
              f"(center {m['n_center_vocab']:,} + lg {m['n_lg_vocab']}) | "
              f"len {m['seq_len_mean']} p95 {m['seq_len_p95']} | "
              f"tok_cov train {m['coverage']['train']['tok_cov']:.3f} "
              f"test {m['coverage']['test']['tok_cov']:.3f} | "
              f"seq_cov train {m['coverage']['train']['seq_cov']:.3f}", flush=True)

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", out / "summary.json")


if __name__ == "__main__":
    main()
