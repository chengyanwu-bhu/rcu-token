"""RCU 层词表统计（方案 C 定版后的实测）。

输入：修复后的全量抽取结果（synthons_mapped_v2.parquet）
口径：
  - 只统计**含连接点**的 synthon（来自 T1/T3/T2/T3b 的切分产物）→ 走 rcu_of 打 token
  - 无连接点的整分子（T4 路径）单独统计 encode_synthon 的骨架词表
输出：token 类型数、按实例加权的覆盖率曲线、FG/SIG 构成、可命名比例
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT))
from synthon_token.src.rcu import rcu_of          # noqa: E402
from synthon_token.src.tokenizer import _PATTS    # noqa: E402


def _tok(item):
    smi, n = item
    try:
        t, _sub, _info = rcu_of(smi)
    except Exception:
        return None, n
    return t, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "synthon_token/data/interim/synthons_mapped_v2.parquet"))
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "synthon_token/reports/P2_rcu_vocab_v2.json"))
    a = ap.parse_args()

    d = pd.read_parquet(a.src, columns=["ok", "confidence", "synthons"])
    d = d[d.ok == True]                                       # noqa: E712
    d["confidence"] = pd.to_numeric(d["confidence"], errors="coerce")
    d = d[d.confidence >= a.min_conf]

    uniq: Counter = Counter()
    mol_only: Counter = Counter()
    for s in d.synthons.fillna(""):
        for f in str(s).split("."):
            if not f:
                continue
            if "*" in f:
                uniq[f] += 1
            else:
                mol_only[f] += 1
    print(f"[instances] 带连接点 {sum(uniq.values()):,}（唯一 {len(uniq):,}）| "
          f"整分子 {sum(mol_only.values()):,}（唯一 {len(mol_only):,}）", flush=True)

    with Pool(a.workers) as pool:
        res = list(pool.imap(_tok, uniq.items(), chunksize=256))

    tok_done = 0
    tk: Counter = Counter()
    fg_c = sig_c = 0
    for t, n in res:
        if t is None:
            continue
        tok_done += n
        tk[t] += n
        if t.startswith("[FG:"):
            fg_c += n
        else:
            sig_c += n

    total = tok_done
    top_tokens = tk.most_common(15)
    rep = {
        "n_reactions": int(len(d)),
        "instances_with_attach": int(sum(uniq.values())),
        "unique_synthons_with_attach": int(len(uniq)),
        "instances_tokenized": int(total),
        "unique_tokens": int(len(tk)),
        "type_instance_ratio": round(len(tk) / total, 4) if total else None,
        "fg_share": round(fg_c / total, 4) if total else None,
        "sig_share": round(sig_c / total, 4) if total else None,
        "coverage_curve": {},
        "top_tokens": [{"token": t, "n": n} for t, n in top_tokens],
        "mol_only_instances": int(sum(mol_only.values())),
        "mol_only_unique": int(len(mol_only)),
    }
    for nmin in (2, 3, 5, 10, 20):
        v = {k for k, x in tk.items() if x >= nmin}
        rep["coverage_curve"][f"N>={nmin}"] = {
            "vocab": len(v),
            "coverage": round(sum(tk[k] for k in v) / total, 4) if total else None,
        }

    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tokens] 实例 {total:,} | 唯一 {len(tk):,} | 类型/实例 {rep['type_instance_ratio']}")
    print(f"[构成] FG {rep['fg_share']:.1%} | SIG {rep['sig_share']:.1%}")
    for k, v in rep["coverage_curve"].items():
        print(f"  {k:6s} vocab={v['vocab']:>6,} 覆盖={v['coverage']:.1%}")
    print("[top]", [t for t, _ in top_tokens[:8]])
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
