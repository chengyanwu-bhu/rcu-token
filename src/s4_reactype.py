"""反应型分型 T1–T5（P1 核心）。

判读试点（30 条）暴露的 5 条失败**全部**集中在"复杂反应型"上，因此必须先把反应
分型，再决定 token 化规则：

  T1  单边偶联      1 个底物失 LG，LG 为大片段（硼酸/锡烷/卤代芳基等）
  T2  多组分偶联    2+ 个底物各自失 LG
  T3  缩合/取代     1 个底物失 LG，但 LG 是小分子（H2O / ROH / HX / NH3）
  T3b 单底物双连接  1 个底物上两个连接点（分子内环化）
  T4  无 LG         环加成、氧化还原、重排（按定义无离去基团）
  T5  其他/异常     LG 解析失败、位点与连接点不自洽

判定只用已抽取结果（roles / lgs / attach_sites），不需要重新做原子映射。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# LG 重原子数 ≤ 此值视为"小分子离去基团"（H2O=1, MeOH=2, HCl=1, NH3=1）
SMALL_LG_HEAVY = 2


def lg_stats(lgs: str) -> tuple[int, int, str]:
    """返回 (LG 片段数, 最大重原子数, 元素签名)。"""
    frags = [x for x in str(lgs).split(".") if x]
    if not frags:
        return 0, 0, ""
    mx, sig = 0, []
    for f in frags:
        m = Chem.MolFromSmiles(f)
        if m is None:
            return len(frags), 99, "unparsable"
        mx = max(mx, m.GetNumHeavyAtoms())
        sig.append("".join(sorted({a.GetSymbol() for a in m.GetAtoms()
                                   if a.GetAtomicNum() not in (0, 6)})))
    return len(frags), mx, "|".join(sig)


def classify(n_sites: int, attach: int, lg_frags: int, lg_max_heavy: int,
             lg_sig: str = "") -> str:
    if lg_max_heavy == 99:
        return "T5_异常"
    if n_sites == 0:
        return "T4_无LG"
    # T4b：LG 是"单个杂原子"（O / S / N）——这是脱氧/脱硫/脱氮（还原、脱水），
    # 不是真正的离去基团。试点中 G035（硝基→羟胺）即此类，被判"粗"。
    if lg_max_heavy == 1 and lg_sig in ("O", "S", "N"):
        return "T4b_脱杂原子"
    if n_sites >= 2:
        return "T2_多组分偶联"
    # 单底物单位点
    if attach >= 2:
        return "T3b_单底物双连接"
    if lg_max_heavy <= SMALL_LG_HEAVY:
        return "T3_缩合取代"
    return "T1_单边偶联"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="synthon_token/data/interim/synthons_mapped_full.parquet")
    ap.add_argument("--out", default="synthon_token/data/processed/reactype.parquet")
    ap.add_argument("--report", default="synthon_token/reports/P1_reactype.json")
    ap.add_argument("--min-conf", type=float, default=0.6)
    a = ap.parse_args()

    df = pd.read_parquet(a.src, columns=["idx", "ok", "confidence", "roles",
                                         "lgs", "attach_sites", "synthons"])
    df = df[df["ok"] == True].copy()                                    # noqa: E712
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df = df[df["confidence"] >= a.min_conf]

    df["n_sites"] = df["roles"].map(lambda r: sum(1 for x in str(r).split("|") if x == "has_lg"))
    df["attach"] = pd.to_numeric(df["attach_sites"], errors="coerce").fillna(0).astype(int)

    stats = [lg_stats(x) for x in df["lgs"]]
    df["lg_frags"] = [s[0] for s in stats]
    df["lg_max_heavy"] = [s[1] for s in stats]
    df["lg_sig"] = [s[2] for s in stats]

    df["reactype"] = [classify(n, at, f, h, g) for n, at, f, h, g
                      in zip(df["n_sites"], df["attach"], df["lg_frags"],
                             df["lg_max_heavy"], df["lg_sig"])]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["idx", "reactype", "n_sites", "attach", "lg_frags", "lg_max_heavy", "lg_sig",
        "confidence", "roles", "lgs", "synthons"]].to_parquet(out, index=False)

    cnt = Counter(df["reactype"])
    total = len(df)
    rep = {
        "n_reactions": total,
        "min_conf": a.min_conf,
        "dist": {k: {"n": v, "share": round(v / total, 4)} for k, v in cnt.most_common()},
        "T4_plus_T5_share": round((cnt.get("T4_无LG", 0) + cnt.get("T4b_脱杂原子", 0)
                                   + cnt.get("T5_异常", 0)) / total, 4),
        "gia_gate_T4T5_le_45pct": (cnt.get("T4_无LG", 0) + cnt.get("T4b_脱杂原子", 0)
                                   + cnt.get("T5_异常", 0)) / total <= 0.45,
        "small_lg_threshold_heavy": SMALL_LG_HEAVY,
        "t3_top_lg_signatures": Counter(df.loc[df.reactype == "T3_缩合取代", "lg_sig"]).most_common(10),
        "t2_attach_dist": df.loc[df.reactype == "T2_多组分偶联", "attach"].value_counts().sort_index().to_dict(),
    }
    Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[rows] {total:,} -> {out}")
    for k, v in cnt.most_common():
        print(f"  {k:20s} {v:>8,}  {v/total:.1%}")
    print(f"[G1] T4+T5 = {rep['T4_plus_T5_share']:.1%}  (阈值 ≤45% -> {'通过' if rep['gia_gate_T4T5_le_45pct'] else '不通过'})")
    print("[T3 高频 LG 签名]", rep["t3_top_lg_signatures"][:5])


if __name__ == "__main__":
    main()
