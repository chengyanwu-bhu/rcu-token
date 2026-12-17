"""修正 scaffold 划分（原 scaffold 列 98% 带原子映射号 → 分组失效）。

原 `splits_v2.scaffold` 直接取自带映射的产物 SMILES，Murcko 骨架里保留了 `:12` 这类映射号，
导致"同一骨架"因编号不同变成不同字符串 → scaffold split 实际退化为随机 split
（抽样实测：clean 骨架 train/test 交集 678 vs random 712，几乎没有差别）。

本脚本：
  1. 从 products SMILES 去映射号 → 去盐/取最大片段 → Murcko 骨架（无环统一记为 `ACY`）；
  2. 按骨架分组做 8:1:1 划分（组按大小降序，贪心填 train→val→test，seed 固定）；
  3. 校验：clean 骨架跨集重叠 = 0；并复核 random 划分在 clean 骨架上的重叠（如实报告）。

输出：`data/processed/splits_v3.parquet`（保留原列 + `scaffold_clean`、`split_scaffold_v2`）。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent


def _scaf(smi: str | None) -> str:
    if not isinstance(smi, str):
        return "ACY"
    best = None
    for s in smi.split("."):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        if best is None or m.GetNumHeavyAtoms() > best.GetNumHeavyAtoms():
            best = m
    if best is None:
        return "ACY"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=best, includeChirality=False)
    except Exception:
        sc = ""
    return sc if sc else "ACY"


def _work(item):
    idx, prod = item
    return idx, _scaf(prod)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(ROOT / "synthon_token/data/processed/splits_v2.parquet"))
    ap.add_argument("--uniq", default=str(ROOT / "synthon_token/data/processed/uspto_unique.parquet"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/data/processed/splits_v3.parquet"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    sp = pd.read_parquet(a.splits)
    uq = pd.read_parquet(a.uniq, columns=["rxn_id", "products"]).set_index("rxn_id")
    prods = uq["products"].reindex(sp["idx"]).tolist()
    print(f"[input] {len(sp):,}", flush=True)

    with Pool(a.workers) as pool:
        res = list(pool.imap(_work, zip(sp["idx"].tolist(), prods), chunksize=2000))
    scaf = dict(res)
    sp["scaffold_clean"] = sp["idx"].map(scaf).fillna("ACY")

    # 骨架分组 8:1:1（组大小降序贪心）
    groups = defaultdict(list)
    for i, s in zip(sp["idx"].tolist(), sp["scaffold_clean"].tolist()):
        groups[s].append(i)
    sizes = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n = len(sp)
    tgt = {"train": int(n * 0.8), "val": int(n * 0.1), "test": n - int(n * 0.8) - int(n * 0.1)}
    cur = {"train": 0, "val": 0, "test": 0}
    assign = {}
    for sc, ids in sizes:
        # 填当前还没满且缺口最大的集合（train→val→test 顺序）
        chosen = None
        for split in ("train", "val", "test"):
            if cur[split] + len(ids) <= tgt[split] or (split == "test" and cur["test"] < tgt["test"]):
                chosen = split
                break
        chosen = chosen or "test"
        cur[chosen] += len(ids)
        for i in ids:
            assign[i] = chosen
    sp["split_scaffold_v2"] = sp["idx"].map(assign).fillna("test")

    def overlap(col_split, col_key):
        tr = set(sp.loc[sp[col_split] == "train", col_key])
        te = set(sp.loc[sp[col_split] == "test", col_key])
        va = set(sp.loc[sp[col_split] == "val", col_key])
        return dict(train=len(tr), test=len(te), val=len(va),
                    tr_te=len(tr & te), tr_va=len(tr & va), va_te=len(va & te))

    print("split_scaffold(旧,带映射) :", overlap("split_scaffold", "scaffold"))
    print("split_scaffold_v2(clean) :", overlap("split_scaffold_v2", "scaffold_clean"))
    print("split_random(clean 骨架) :", overlap("split_random", "scaffold_clean"))
    print("split_random(clean 骨架) 分组分布:", sp["split_random"].value_counts().to_dict())
    print("split_scaffold_v2 分布:", sp["split_scaffold_v2"].value_counts().to_dict())
    sp.to_parquet(a.out, index=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
