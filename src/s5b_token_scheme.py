# -*- coding: utf-8 -*-
"""P2-T3b：token 方案对比实验 —— 整片段 vs 分解式（骨架 + 连接点 + 官能团签名）。

背景（G2 失败的直接原因）
------------------------
整片段 synthon 作为 token：**572,261 个唯一值 / 981,950 个实例**，类型/实例比 0.58
（自然语言约 0.05）。即使 N_min=3、词表 3.998 万，覆盖率也只有 **40.5%**。
→ "合成子本身就是有限词表"这一假设，在整片段粒度上**经验上不成立**。

这也解释了近完全合成子库为什么必须把合成子拆成 骨架/官能团/连接子 三类
才能用 1,617 个合成子覆盖 94% 分子——不是设计偏好，是被长尾逼出来的。

本实验对比三种 token 方案（同样只用 high_conf 建表，同样按实例计覆盖率）：
    A  整片段 synthon（基线）
    B  骨架（Murcko scaffold）+ 连接点数
    C  B + 官能团签名（按预定义 SMARTS 命中集合的有序拼接）

用法:
    python -m synthon_token.src.s5b_token_scheme
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR, ensure_dirs  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# 精简官能团 SMARTS 集（覆盖有机合成常见基团；命中即计入签名）
FG_SMARTS = {
    "carboxyl": "[CX3](=O)[OX2H1]",
    "ester": "[CX3](=O)[OX2H0][#6]",
    "amide": "[CX3](=O)[NX3]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "nitrile": "[NX1]#[CX2]",
    "sulfonyl": "[SX4](=O)(=O)[#6,#7]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "amine_prim": "[NX3;H2;!$(NC=O)]",
    "amine_sec": "[NX3;H1;!$(NC=O)]",
    "amine_tert": "[NX3;H0;!$(NC=O)]",
    "aniline": "[NX3][c]",
    "hydroxyl": "[OX2H]",
    "ether": "[OD2]([#6])[#6]",
    "halide_F": "[F]",
    "halide_Cl": "[Cl]",
    "halide_Br": "[Br]",
    "halide_I": "[I]",
    "aryl": "a",
    "heteroaryl": "[a;!#6]",
    "alkene": "[CX3]=[CX3]",
    "alkyne": "[CX2]#[CX2]",
    "boronic": "[BX3]([OX2])[OX2]",
    "triflate": "[OX2]S(=O)(=O)C(F)(F)F",
    "mesyl": "[OX2]S(=O)(=O)[CH3]",
    "tosyl": "[OX2]S(=O)(=O)c1ccc(C)cc1",
}
_PATTS = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}
_PATTS = {k: v for k, v in _PATTS.items() if v is not None}


def fg_sig(m: Chem.Mol) -> str:
    hits = [k for k, p in _PATTS.items() if m.HasSubstructMatch(p)]
    return ",".join(sorted(hits))


def scheme_keys(m: Chem.Mol) -> dict:
    n_attach = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    if not scaffold:
        # 无环分子：骨架为空，用"原子类型计数"兜底，避免所有无环片段塌缩成一个 token
        cnt = Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() != 0)
        scaffold = "acyclic:" + "".join(f"{k}{v}" for k, v in sorted(cnt.items()))
    return {
        "A": Chem.MolToSmiles(m),
        "B": f"{scaffold}|att{n_attach}",
        "C": f"{scaffold}|att{n_attach}|{fg_sig(m)}",
    }


def curve(counter: Counter, nmins: list[int], total: int) -> dict:
    out = {}
    for nmin in nmins:
        vocab = {k for k, c in counter.items() if c >= nmin}
        cov = sum(counter[k] for k in vocab) / max(1, total)
        out[str(nmin)] = {"vocab_size": len(vocab), "coverage": round(cov, 4)}
    return out


def main() -> int:
    ensure_dirs()
    df = pd.read_parquet(Path(WORKDIR) / "data" / "interim" / "synthons_mapped_full.parquet")
    ok = df[(df["ok"] == True) &  # noqa: E712
            (pd.to_numeric(df["confidence"], errors="coerce").fillna(0) >= 0.6)]
    print(f"[in] high_conf reactions {len(ok):,}", flush=True)

    uniq = Counter()
    for s in ok["synthons"].fillna(""):
        for tok in str(s).split("."):
            if tok:
                m = Chem.MolFromSmiles(tok)
                if m is not None:
                    uniq[Chem.MolToSmiles(m)] += 1

    print(f"[unique synthons] {len(uniq):,}; instances {sum(uniq.values()):,}", flush=True)

    counters = {"A": Counter(), "B": Counter(), "C": Counter()}
    total = 0
    for smi, c in uniq.items():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for k, v in scheme_keys(m).items():
            counters[k][v] += c
        total += c

    nmins = [2, 3, 5, 10, 20, 50]
    res = {
        "high_conf_reactions": int(len(ok)),
        "unique_synthons": len(uniq),
        "instances": int(total),
        "type_token_ratio": round(len(uniq) / max(1, total), 4),
        "schemes": {},
    }
    for k in "ABC":
        res["schemes"][k] = {
            "unique_types": len(counters[k]),
            "curve": curve(counters[k], nmins, total),
        }
        print(f"[{k}] unique_types={len(counters[k]):,}", flush=True)
        for nmin in nmins:
            v = res["schemes"][k]["curve"][str(nmin)]
            print(f"    N>={nmin:>3}: vocab={v['vocab_size']:>7,}  cov={v['coverage']:.3f}", flush=True)

    sp = Path(WORKDIR) / "reports" / "P2_token_scheme.json"
    sp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# P2-T3b token 方案对比（G2 决策依据）", "",
          f"- 高置信反应：{res['high_conf_reactions']:,}",
          f"- 唯一整片段 synthon：**{res['unique_synthons']:,}**；实例 {res['instances']:,}；类型/实例比 **{res['type_token_ratio']}**",
          "", "| 方案 | 唯一类型数 | N≥2 词表/覆盖 | N≥3 | N≥5 | N≥10 |",
          "|---|---|---|---|---|---|"]
    for k, name in [("A", "整片段"), ("B", "骨架+连接点"), ("C", "骨架+连接点+官能团签名")]:
        s = res["schemes"][k]
        c = s["curve"]
        md.append(f"| {k} {name} | {s['unique_types']:,} | {c['2']['vocab_size']:,} / {c['2']['coverage']:.1%} | "
                  f"{c['3']['vocab_size']:,} / {c['3']['coverage']:.1%} | {c['5']['vocab_size']:,} / {c['5']['coverage']:.1%} | "
                  f"{c['10']['vocab_size']:,} / {c['10']['coverage']:.1%} |")
    pd.DataFrame([{"scheme": k, "type": t, "freq": c} for k in "ABC" for t, c in counters[k].items()]) \
        .to_parquet(Path(WORKDIR) / "data" / "processed" / "token_scheme_types.parquet", index=False)
    (Path(WORKDIR) / "reports" / "P2_token_scheme.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
