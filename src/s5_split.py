"""三套数据划分（P3-T3）。

三套划分的目的不同，缺一不可：
  random   同分布基准；按 canon_key 分组，防止同一化学变换跨 train/test（否则 top-k 虚高）
  scaffold 按产物 Murcko 骨架分组，测"新骨架"泛化
  time     按年份切分，测"新化学"泛化（USPTO grants 覆盖 1976–2016，故用 ≤2010 / 2011–2013 / ≥2014）

三套都必须满足：**跨集 canon_key 重叠 = 0 / 骨架重叠 = 0**，这是 R7（数据泄漏）的验收项。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent


def scaffold_of(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "UNPARSABLE"
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        return "UNPARSABLE"
    return s or "ACY"


def group_split(keys: list[str], frac=(0.8, 0.1, 0.1), seed=42) -> np.ndarray:
    """按 key 分组划分：同 key 的所有行落在同一集合。"""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(keys))
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = int(n * frac[0])
    n_va = int(n * frac[1])
    assign = {}
    for i, k in enumerate(uniq):
        assign[k] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return np.array([assign[k] for k in keys])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=str(ROOT / "synthon_token/data/processed/seq_v2.parquet"))
    ap.add_argument("--meta", default=str(ROOT / "synthon_token/data/processed/uspto_unique.parquet"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/data/processed/splits_v2.parquet"))
    ap.add_argument("--report", default=str(ROOT / "synthon_token/reports/P3_splits.json"))
    a = ap.parse_args()

    seq = pd.read_parquet(a.seq)
    meta = pd.read_parquet(a.meta, columns=["rxn_id", "canon_key", "year", "products"])
    d = seq.merge(meta, left_on="idx", right_on="rxn_id", how="left")
    print(f"[input] {len(d):,} 行；缺 canon_key {d.canon_key.isna().sum()}，缺 year {d.year.isna().sum()}", flush=True)

    d = d[d.canon_key.notna()].copy()
    d["year"] = pd.to_numeric(d.year, errors="coerce")
    d["scaffold"] = [scaffold_of(p) for p in d.products]

    # 1 随机（按 canon_key 分组）
    d["split_random"] = group_split(d.canon_key.tolist(), seed=42)

    # 2 骨架（按产物骨架分组）
    d["split_scaffold"] = group_split(d.scaffold.tolist(), seed=42)

    # 3 时间
    def time_split(y):
        if pd.isna(y):
            return "drop"
        if y <= 2010:
            return "train"
        if y <= 2013:
            return "val"
        return "test"
    d["split_time"] = d.year.map(time_split)
    d = d[d.split_time != "drop"].copy()

    rep = {"n_rows": int(len(d))}
    for col, name in (("split_random", "random"), ("split_scaffold", "scaffold"), ("split_time", "time")):
        vc = d[col].value_counts().to_dict()
        # 泄漏检查
        g = d.groupby(col)
        leak = {}
        if name != "time":
            sets = {k: set(v) for k, v in g.canon_key.apply(set).items()}
        else:
            sets = {k: set(v) for k, v in g.canon_key.apply(set).items()}
        inter = 0
        ks = sorted(sets)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                inter += len(sets[ks[i]] & sets[ks[j]])
        scaf_inter = 0
        if name != "random":
            ss = {k: set(v) for k, v in g.scaffold.apply(set).items()}
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    scaf_inter += len(ss[ks[i]] & ss[ks[j]])
        rep[name] = {"counts": vc,
                     "canon_key_overlap": int(inter),
                     "scaffold_overlap": int(scaf_inter)}

    Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    d[["idx", "seq", "rcu_seq", "n_center", "n_tok", "canon_key", "year", "scaffold",
       "split_random", "split_scaffold", "split_time"]].to_parquet(a.out, index=False)

    print(f"[out] {a.out}")
    for name in ("random", "scaffold", "time"):
        r = rep[name]
        print(f"  {name:9s} {r['counts']} | canon_key 跨集重叠 {r['canon_key_overlap']} | 骨架重叠 {r['scaffold_overlap']}")


if __name__ == "__main__":
    main()
