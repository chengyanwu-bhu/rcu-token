# -*- coding: utf-8 -*-
"""s0_parse_pmechdb：把 PMechDB 5 个 CSV 归一化为单表 parquet。

输入目录（用户已下载）：chemical_reactions_/dataset/pmechdb_data/
  combinatorial_all.csv / combinatorial_train.csv / combinatorial_test.csv
  manually_curated_train.csv / manually_curated_test_challenging.csv

字段差异（实测）：
- combinatorial_*：首行为来源说明（需 skiprows=1），列 = SMIRKS, Nu Solvent, Temp(K), sN(N+E), orbital pair classification
- manually_curated_*：无说明行，列 = "SMIRKS and Arrow Codes", "Orbital Pair Classification"
- SMIRKS 尾部带箭头码，形如 "... 10,11=10,20" 或 "... 10,11=10,20;20,21=21,22"

产出列：file, split, smirks, arrow_codes, n_bond_changes, orbital_class,
        nu_solvent, temp_k, mayr_sN_NE
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR  # noqa: E402

SRC = Path(WORKDIR).parent / "chemical_reactions_" / "dataset" / "pmechdb_data"
OUT = Path(WORKDIR) / "data" / "processed" / "pmechdb_steps.parquet"

# 箭头码：a,b=c,d 之间用 ';' 分隔
ARROW_RE = re.compile(r"((?:\d+,\d+=\d+,\d+)(?:;\d+,\d+=\d+,\d+)*)\s*$")


def split_arrow(s: str) -> tuple[str, str]:
    s = str(s).strip()
    m = ARROW_RE.search(s)
    if not m:
        return s, ""
    return s[: m.start()].strip(), m.group(1)


def n_changes(code: str) -> int:
    return 0 if not code else len(code.split(";"))


def load_combinatorial(path: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=1, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    ren = {
        "SMIRKS": "smirks_raw",
        "Nu Solvent": "nu_solvent",
        "Temp(K)": "temp_k",
        "sN(N+E)": "mayr_sN_NE",
        "orbital pair classification": "orbital_class",
    }
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    df["file"] = path.name
    df["split"] = split
    return df


def load_curated(path: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    ren = {
        "SMIRKS and Arrow Codes": "smirks_raw",
        "Orbital Pair Classification": "orbital_class",
    }
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    df["file"] = path.name
    df["split"] = split
    for c in ("nu_solvent", "temp_k", "mayr_sN_NE"):
        if c not in df.columns:
            df[c] = pd.NA
    return df


def main() -> int:
    if not SRC.exists():
        print(f"[FATAL] 目录不存在: {SRC}", file=sys.stderr)
        return 2

    frames = []
    specs = [
        ("combinatorial_all.csv", "all", load_combinatorial),
        ("combinatorial_train.csv", "train", load_combinatorial),
        ("combinatorial_test.csv", "test", load_combinatorial),
        ("manually_curated_train.csv", "train", load_curated),
        ("manually_curated_test_challenging.csv", "test_challenging", load_curated),
    ]
    for fn, split, loader in specs:
        p = SRC / fn
        if not p.exists():
            print(f"[skip] {fn} 不存在")
            continue
        d = loader(p, split)
        d["dataset"] = "combinatorial" if fn.startswith("comb") else "manually_curated"
        frames.append(d)
        print(f"[load] {fn}: {len(d):,} rows", flush=True)

    df = pd.concat(frames, ignore_index=True)
    parts = df["smirks_raw"].map(split_arrow)
    df["smirks"] = [p[0] for p in parts]
    df["arrow_codes"] = [p[1] for p in parts]
    df["n_bond_changes"] = df["arrow_codes"].map(n_changes)
    df = df[
        [
            "dataset",
            "file",
            "split",
            "smirks",
            "arrow_codes",
            "n_bond_changes",
            "orbital_class",
            "nu_solvent",
            "temp_k",
            "mayr_sN_NE",
        ]
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False, compression="zstd")

    stats = {
        "rows": int(len(df)),
        "by_dataset_split": {
            "|".join(map(str, k)): int(v)
            for k, v in df.groupby(["dataset", "split"]).size().items()
        },
        "arrow_code_missing": int((df["arrow_codes"] == "").sum()),
        "bond_change_dist": df["n_bond_changes"].value_counts().head(8).to_dict(),
        "orbital_class_top": df["orbital_class"].value_counts().head(12).to_dict(),
        "mayr_nonnull_rate": round(float(df["mayr_sN_NE"].notna().mean()), 4),
        "output": str(OUT),
    }
    sp = Path(WORKDIR) / "reports" / "P0_pmechdb_stats.json"
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
