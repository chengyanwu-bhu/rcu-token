"""U6（二阶）：产物 SMILES → 反应物 SMILES 端到端数据集（与 g4c 同一批 161,755/20,341/20,011 纯 has_lg 样本）。

目标 reactants = 原反应式中"原子进入产物"的 reactant 组分（按映射号判定，排除试剂），去映射号、
canonical SMILES 排序后按 '.' 连接（与文献 template-free 数据的共同口径一致：只含底物）。
另附 aux 列 = 同一样本的 RCU/LG 序列（来自 g4c rcu seq），用于多任务/前缀引导。

输出 data/processed/u6/{train,val,test}.parquet 列：idx, prod, react, aux, n_react
"""
from __future__ import annotations
import sys, re
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent

def strip_maps(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    maps = {a.GetAtomMapNum() for a in m.GetAtoms() if a.GetAtomMapNum()}
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m), maps

d = pd.read_parquet(ROOT / "synthon_token/data/processed/uspto_unique.parquet",
                    columns=["rxn_id", "reactants", "products"]).set_index("rxn_id")
u6 = {}
for sp in ("train", "val", "test"):
    sp_df = pd.read_parquet(ROOT / f"synthon_token/data/processed/g4c/rcu/{sp}.parquet", columns=["idx", "prod", "seq"])
    rows = []
    n_fail = 0
    for r in sp_df.itertuples():
        rec = d.loc[r.idx]
        prods = [strip_maps(x) for x in str(rec.products).split(".") if x]
        pmaps = set()
        for mm in prods:
            if mm:
                pmaps |= mm[1]
        parts = []
        for x in str(rec.reactants).split("."):
            if not x:
                continue
            mm = strip_maps(x)
            if mm is None:
                continue
            smi, maps = mm
            if maps & pmaps:      # 该组分含进入产物的原子 → 底物
                parts.append(smi)
        if not parts:
            n_fail += 1
            parts = [x for x in str(rec.reactants).split(".") if x][:1]
        parts = sorted(set(parts))
        rows.append((r.idx, r.prod, ".".join(parts), r.seq, len(parts)))
    out = pd.DataFrame(rows, columns=["idx", "prod", "react", "aux", "n_react"])
    u6[sp] = out
    print(sp, len(out), "fail_fallback", n_fail,
          "react_len mean", round(out.react.str.len().mean(), 1),
          "p95", int(out.react.str.len().quantile(0.95)),
          "p99", int(out.react.str.len().quantile(0.99)),
          "max", out.react.str.len().max(), flush=True)
    od = ROOT / "synthon_token/data/processed/u6"; od.mkdir(parents=True, exist_ok=True)
    out.to_parquet(od / f"{sp}.parquet", index=False)
