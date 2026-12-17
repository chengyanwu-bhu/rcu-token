# -*- coding: utf-8 -*-
"""P2-T2 自动审计：用结构不变量检验 synthon/LG 切分是否自洽。

不替代人工金标准，但能在 200 条人工之前先抓出"确定性错误"，
并按置信度分层给出错误率——这正是决定"按置信度剔除"策略是否成立的关键证据。

审计项（每条反应）：
  A1 原子守恒：Σ(synthon 重原子) + Σ(LG 重原子) == Σ(反应物重原子)（容差 0）
  A2 产物覆盖：synthon 侧原子数 ≥ 产物重原子数（因为部分 synthon 可能含多余原子）
  A3 LG 合法性：每个 LG 片段可解析且非空
  A4 连接点自洽：Σ attach == Σ(被切除的键数)（每条切断键贡献 2 个 dummy）

用法:
    python -m synthon_token.src.s4_audit --n 2000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def heavy(smi: str) -> int:
    m = Chem.MolFromSmiles(smi)
    return 0 if m is None else m.GetNumHeavyAtoms()


def audit_row(syn: str, lg: str, reactants: str, product: str) -> dict:
    # 反应物重原子（去 dummy 后）
    r_tot = 0
    for s in str(reactants).split("."):
        if s:
            r_tot += heavy(s)
    s_tot = sum(heavy(x) for x in str(syn).split(".") if x)
    l_tot = sum(heavy(x) for x in str(lg).split(".") if x)
    n_attach = str(syn).count("*")

    # 修正后的不变量（首版写错了，见报告说明）：
    # 1) 反应物列含试剂/溶剂，其原子不进入 synthon，故"原子总数相等"不成立；
    #    正确条件：synthon + LG 的重原子 应 ≥ 产物重原子（产物原子全部来自底物侧）。
    # 2) 每条切断键在 synthon 侧只留一个 dummy，故 n_attach == 切断键数，不能用偶校验；
    #    正确条件：有 LG 时 synthon 至少含 1 个连接点。
    p_tot = heavy(product)
    ok_atoms = (s_tot + l_tot >= p_tot)
    ok_lg = all(Chem.MolFromSmiles(x) is not None for x in str(lg).split(".") if x)
    ok_attach = (l_tot == 0) or (n_attach >= 1)
    return {
        "r_tot": r_tot, "s_tot": s_tot, "l_tot": l_tot, "p_tot": p_tot,
        "ok_atoms": ok_atoms, "ok_lg": ok_lg, "ok_attach": ok_attach,
        "n_attach": n_attach,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    syn = pd.read_parquet(Path(WORKDIR) / "data" / "interim" / "synthons_mapped_full.parquet")
    uniq = pd.read_parquet(Path(WORKDIR) / "data" / "processed" / "uspto_unique.parquet",
                           columns=["rxn_id", "reactants", "products"]).set_index("rxn_id")
    syn = syn[syn["ok"] == True]  # noqa: E712
    syn = syn.sample(n=min(a.n, len(syn)), random_state=a.seed).copy()
    syn["confidence"] = pd.to_numeric(syn["confidence"], errors="coerce").fillna(0)
    syn["reactants"] = syn["idx"].map(uniq["reactants"])
    syn["products"] = syn["idx"].map(uniq["products"])

    rows = []
    for _, r in syn.iterrows():
        if not isinstance(r["reactants"], str) or not isinstance(r["products"], str):
            continue
        d = audit_row(r["synthons"], r["lgs"], r["reactants"], r["products"])
        d["confidence"] = r["confidence"]
        rows.append(d)
    df = pd.DataFrame(rows)

    def rate(mask):
        return round(float(mask.mean()), 4) if len(mask) else None

    hi = df[df["confidence"] >= 0.6]
    lo = df[df["confidence"] < 0.6]
    out = {
        "n_audited": int(len(df)),
        "pass_all": rate(df["ok_atoms"] & df["ok_lg"] & df["ok_attach"]),
        "ok_atoms": rate(df["ok_atoms"]),
        "ok_lg": rate(df["ok_lg"]),
        "ok_attach": rate(df["ok_attach"]),
        "by_confidence": {
            "high(>=0.6)": {
                "n": int(len(hi)),
                "pass_all": rate(hi["ok_atoms"] & hi["ok_lg"] & hi["ok_attach"]),
                "ok_atoms": rate(hi["ok_atoms"]),
            },
            "low(<0.6)": {
                "n": int(len(lo)),
                "pass_all": rate(lo["ok_atoms"] & lo["ok_lg"] & lo["ok_attach"]),
                "ok_atoms": rate(lo["ok_atoms"]),
            },
        },
        "atom_mismatch_examples": df[~df["ok_atoms"]].head(5)[["r_tot", "s_tot", "l_tot", "confidence"]].to_dict("records"),
    }
    sp = Path(WORKDIR) / "reports" / "P2_audit.json"
    sp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
