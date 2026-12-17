# -*- coding: utf-8 -*-
"""P1-T1 回归测试：库化版 s3_disconnect 必须与 analysis/rcdis.py（v0.2）逐条一致。

做法：从 uspto_unique.parquet 抽 N 条反应，两侧各跑一遍，比较
    ① 断键集合（规范轨道对）② 覆盖率
任一条不一致即判失败并打印差异。

用法:
    python -m synthon_token.src.test_s3_regression --n 200
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import P, WORKDIR  # noqa: E402
from synthon_token.src import s3_disconnect as new  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LEGACY = Path(P.workdir).parent / "analysis" / "rcdis.py"


def load_legacy():
    spec = importlib.util.spec_from_file_location("rcdis_legacy", LEGACY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not LEGACY.exists():
        print(f"[FATAL] 旧实现不存在: {LEGACY}", file=sys.stderr)
        return 2

    legacy = load_legacy()
    df = pd.read_parquet(P.processed + "uspto_unique.parquet" if False else Path(P.processed) / "uspto_unique.parquet",
                         columns=["rxn_smiles", "reactants", "products"])
    df = df.sample(n=min(a.n, len(df)), random_state=a.seed)

    mism = 0
    checked = 0
    skipped = 0
    for _, r in df.iterrows():
        prod = Chem.MolFromSmiles(r["products"])
        if prod is None:
            skipped += 1
            continue
        precs = new.parse_precursors(r["reactants"])
        if not precs:
            skipped += 1
            continue
        try:
            b_old, c_old = legacy.disconnections(prod, precs)
        except Exception:
            skipped += 1
            continue
        b_new, c_new = new.disconnections(prod, precs)
        checked += 1
        if b_old != b_new or abs(c_old - c_new) > 1e-9:
            mism += 1
            if mism <= 5:
                print(
                    f"[MISMATCH] {r['rxn_smiles'][:90]}\n"
                    f"   old: n={len(b_old)} cov={c_old:.4f}\n"
                    f"   new: n={len(b_new)} cov={c_new:.4f}"
                )

    report = {
        "checked": checked,
        "skipped": skipped,
        "mismatch": mism,
        "pass": mism == 0 and checked > 0,
    }
    print(report)
    out = Path(WORKDIR) / "reports" / "P1_rcdis_regression.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
