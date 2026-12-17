# -*- coding: utf-8 -*-
"""P2-T3：合成子词表构建与"规模—覆盖率"曲线（G2 门禁）。

输入：s3_synthon_map 的全量输出（含 confidence / high_conf）
输出：
    data/processed/vocab_v0.parquet    词表（含 freq、attach_sites、rank）
    reports/P2_vocab_curve.json        四档 N_min 的规模与覆盖率
    reports/P2_vocab_curve.md          可读版（供 G2 决策备忘引用）

口径（务必一致）
----------------
1. 频次按**唯一变换**计：输入已是 uspto_unique（canon_key 去重后），因此 freq 不重复计数。
2. 词表只用 `high_conf`（confidence ≥0.6）子集构建；低置信子集只用于**评估覆盖率**，
   不参与建表 —— 否则低置信噪声会进入词表并污染后续训练。
3. 覆盖率 = 该子集中"synthon 实例落在词表内"的比例（实例级，非分子级）。

用法:
    python -m synthon_token.src.s5_vocab --nmin 3 5 10 20
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR, ensure_dirs  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DUMMY_RE = re.compile(r"\[?[\*:0-9]*\*\]?")


def canon(s: str) -> str | None:
    """规范化 synthon SMILES（含 dummy），保证字符串级去重可靠。"""
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return Chem.MolToSmiles(m)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(Path(WORKDIR) / "data" / "interim" / "synthons_mapped_full.parquet"))
    ap.add_argument("--nmins", type=int, nargs="+", default=[3, 5, 10, 20])
    ap.add_argument("--min-conf", type=float, default=0.6)
    a = ap.parse_args()

    ensure_dirs()
    df = pd.read_parquet(a.input)
    ok = df[df["ok"] == True].copy()  # noqa: E712
    ok["confidence"] = pd.to_numeric(ok["confidence"], errors="coerce").fillna(0.0)
    ok["high_conf"] = ok["confidence"] >= a.min_conf
    print(f"[in] {len(df):,} rows, ok {len(ok):,}, high_conf {int(ok['high_conf'].sum()):,}", flush=True)

    def explode(sub: pd.DataFrame) -> tuple[list[str], Counter]:
        inst: list[str] = []
        bad = 0
        for s in sub["synthons"].fillna(""):
            for tok in str(s).split("."):
                if not tok:
                    continue
                c = canon(tok)
                if c is None:
                    bad += 1
                    continue
                inst.append(c)
        return inst, Counter(inst)

    hi = ok[ok["high_conf"]]
    lo = ok[~ok["high_conf"]]
    inst_hi, cnt_hi = explode(hi)
    inst_lo, _ = explode(lo)
    print(f"[instances] high {len(inst_hi):,}  low {len(inst_lo):,}", flush=True)

    total_hi = max(1, len(inst_hi))
    rows = []
    curve = {
        "n_reactions_total": int(len(df)),
        "n_reactions_ok": int(len(ok)),
        "n_high_conf": int(len(hi)),
        "n_low_conf": int(len(lo)),
        "instances_high": len(inst_hi),
        "instances_low": len(inst_lo),
        "unique_synthons_high": len(cnt_hi),
        "per_reaction_mean_synthons": round(len(inst_hi) / max(1, len(hi)), 3),
        "min_conf_used": a.min_conf,
        "curve": {},
    }

    for nmin in a.nmins:
        vocab = {s for s, c in cnt_hi.items() if c >= nmin}
        cov_hi = sum(cnt_hi[s] for s in vocab) / total_hi
        cov_lo = sum(1 for s in inst_lo if s in vocab) / max(1, len(inst_lo))
        curve["curve"][str(nmin)] = {
            "vocab_size": len(vocab),
            "coverage_high": round(cov_hi, 4),
            "coverage_low": round(cov_lo, 4),
            "oov_high": round(1 - cov_hi, 4),
            "oov_low": round(1 - cov_lo, 4),
            "bytes_per_token_avg": round(
                sum(len(s) for s in vocab) / max(1, len(vocab)), 1
            ),
        }
        rows.append((nmin, len(vocab), cov_hi, cov_lo))
        print(f"[N_min={nmin}] vocab={len(vocab):,} cov_high={cov_hi:.4f} cov_low={cov_lo:.4f}", flush=True)

    # 定版词表：取 N_min 中"覆盖率达标(≥0.95)且词表最小"的一档
    pick = None
    for nmin, size, cov_hi, _ in sorted(rows, key=lambda r: r[0]):
        if cov_hi >= 0.95:
            pick = nmin
            break
    if pick is None:
        pick = a.nmins[0]
    vocab = pd.DataFrame(
        [{"synthon": s, "freq": c, "attach_sites": s.count("*"),
          "smiles_len": len(s), "in_vocab": c >= pick}
         for s, c in cnt_hi.items()]
    ).sort_values("freq", ascending=False).reset_index(drop=True)
    vocab["rank"] = vocab.index + 1
    out = Path(WORKDIR) / "data" / "processed" / "vocab_v0.parquet"
    vocab.to_parquet(out, index=False, compression="zstd")

    curve["chosen_nmin"] = int(pick)
    curve["vocab_v0_size"] = int((vocab["in_vocab"]).sum())

    # Zipf 斜率（log freq vs log rank）
    import numpy as np

    f = vocab["freq"].values[: min(5000, len(vocab))]
    r = np.arange(1, len(f) + 1)
    slope = float(np.polyfit(np.log(r), np.log(f), 1)[0]) if len(f) > 10 else 0.0
    curve["zipf_slope_top5000"] = round(slope, 4)

    sp = Path(WORKDIR) / "reports" / "P2_vocab_curve.json"
    sp.write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# P2-T3 词表规模—覆盖率（G2 门禁）",
        "",
        f"- 输入反应（唯一变换）：{curve['n_reactions_ok']:,}；成功抽取 {curve['n_reactions_ok']:,}",
        f"- high_conf（≥{a.min_conf}）：**{curve['n_high_conf']:,}**（{curve['n_high_conf']/max(1,curve['n_reactions_ok']):.1%}）",
        f"- 低置信：{curve['n_low_conf']:,}",
        f"- 唯一合成子（high_conf）：**{curve['unique_synthons_high']:,}**",
        f"- 平均每条反应 synthon 数：{curve['per_reaction_mean_synthons']}",
        f"- Zipf 斜率（前 5000）：{curve['zipf_slope_top5000']}",
        "",
        "| N_min | 词表大小 | 高置信覆盖率 | 低置信覆盖率 | OOV(高) |",
        "|---|---|---|---|---|",
    ]
    for k, v in curve["curve"].items():
        md.append(f"| {k} | {v['vocab_size']:,} | {v['coverage_high']:.2%} | {v['coverage_low']:.2%} | {v['oov_high']:.2%} |")
    md += ["", f"**定版 N_min = {pick}，词表 v0 = {curve['vocab_v0_size']:,} 个 token**（G2 要求 ≤50,000）", ""]
    (Path(WORKDIR) / "reports" / "P2_vocab_curve.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(curve, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
