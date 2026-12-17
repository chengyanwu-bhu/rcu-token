"""U1 汇总：读 reports/U1_nll/main_*.json + P4_G4_final_eval_all.csv → 表（md+json）。"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / "synthon_token/reports"
U = R / "U1_nll"
VAR = ["rcu", "attr", "atom", "frag", "char"]
rows = []
ev = pd.read_csv(R / "P4_G4_final_eval_all.csv")
evm = ev[ev.kind == "main"].groupby("variant")[["exact", "tok_acc", "pred_len"]].mean()
for v in VAR:
    js = [json.loads((U / f"main_{v}_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43, 44)
          if (U / f"main_{v}_s{s}.json").exists()]
    if not js:
        continue
    def ms(k):
        x = [j[k] for j in js]
        return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    L = float(np.mean([j["mean_ref_len"] for j in js]))
    bps, bps_sd = ms("bits_per_seq")
    bpt, bpt_sd = ms("bits_per_token")
    tta, tta_sd = ms("teacher_tok_acc")
    ex = float(evm.loc[v, "exact"]) if v in evm.index else float("nan")
    tok = float(evm.loc[v, "tok_acc"]) if v in evm.index else float("nan")
    ri = float(np.mean([j["uni_bits_per_token"] for j in js]))
    row = {
        "variant": v, "mean_ref_len": round(L, 2),
        "bits_per_seq": round(bps, 2), "bits_per_seq_sd": round(bps_sd, 2),
        "bits_per_token": round(bpt, 3), "bits_per_token_sd": round(bpt_sd, 3),
        "uni_bits_per_token": round(ri, 2),
        "excess_bits_per_token": round(bpt - ri, 2),
        "teacher_tok_acc": round(tta, 4), "teacher_tok_acc_sd": round(tta_sd, 4),
        "greedy_exact": round(ex, 4), "greedy_tok_acc": round(tok, 4),
        "exact_per_token": round(ex ** (1.0 / L), 3) if ex == ex and ex > 0 else None,
        "uni_bits_per_seq": round(ri * L, 1),
        "acc_if_indep": round(tta ** L, 3),
    }
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(U / "U1_summary.csv", index=False)
(U / "U1_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print(df.to_string(index=False))
