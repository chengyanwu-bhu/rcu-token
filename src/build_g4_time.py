"""U3 时间 OOD 数据：把 g4（及 g4/bpe）按 splits_v3 的 split_time 重新分到 g4_time。"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
G4 = ROOT / "synthon_token/data/processed/g4"
OUT = ROOT / "synthon_token/data/processed/g4_time"
sp = pd.read_parquet(ROOT / "synthon_token/data/processed/splits_v3.parquet", columns=["idx", "split_time"])
m = dict(zip(sp.idx, sp.split_time))
for v in ["rcu", "char", "atom", "frag", "attr"]:
    d = pd.concat([pd.read_parquet(G4 / v / f"{s}.parquet") for s in ("train", "val", "test")], ignore_index=True)
    d["split_time"] = d["idx"].map(m)
    print(v, len(d), d.split_time.isna().sum(), d.split_time.value_counts().to_dict(), flush=True)
    d = d.dropna(subset=["split_time"])
    for s in ("train", "val", "test"):
        od = OUT / v
        od.mkdir(parents=True, exist_ok=True)
        d[d.split_time == s][["idx", "prod", "seq"]].to_parquet(od / f"{s}.parquet", index=False)
print("done")
