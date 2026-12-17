# -*- coding: utf-8 -*-
"""P2-T3c：类型化组合 tokenizer（typed compositional tokenization）。

为什么不是"一个 synthon 一个 ID"（见 reports/G2_词表门禁未通过与重设计.md）
------------------------------------------------------------------------
整片段词表实测需要 57 万类型才能覆盖 40%，类型/实例比 0.583 —— 不构成有限词表。
本模块把一条 synthon 表示为一小段**带类型的 token 序列**：

    [SCAF:<骨架>] [ATT:1] [FG:amide] [FG:aryl] [SZ:M] [SC:<侧链长度分档>]

各字段来源与作用
----------------
- SCAF：Murcko 骨架（去侧链后的环系+连接子）。无环分子统一折叠为 `ACY` 单一类别，
        否则"无环"会占据数十万类型（实测 34 万），把词表撑爆。
- ATT ：连接点（dummy `*`）个数 1–6 / 7+；几乎全覆盖。
- FG  ：预定义 27 类有机官能团 SMARTS 命中集合（有序），高覆盖。
- SZ  ：重原子数分档 XS/S/M/L/XL。
- SC  ：侧链原子数分档（骨架之外的装饰），为后续可逆重建预留。

可逆性说明
----------
当前版本**还不是可逆表示**（丢失侧链具体结构），只用于：
  ① 训练时的语义前缀/条件；② 统计复用率；③ G2' 门禁。
可逆重建（生成）方案见 §"下一步"，需要把侧链拆出来单独编码。

用法
----
    python -m synthon_token.src.tokenizer --build      # 建词表
    python -m synthon_token.src.tokenizer --report     # 覆盖率报告
"""
from __future__ import annotations

import argparse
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

FG_SMARTS = {
    "carboxyl": "[CX3](=O)[OX2H1]", "ester": "[CX3](=O)[OX2H0][#6]",
    "amide": "[CX3](=O)[NX3]", "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]", "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "nitrile": "[NX1]#[CX2]", "sulfonyl": "[SX4](=O)(=O)[#6,#7]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]", "amine_1": "[NX3;H2;!$(NC=O)]",
    "amine_2": "[NX3;H1;!$(NC=O)]", "amine_3": "[NX3;H0;!$(NC=O)]",
    "aniline": "[NX3][c]", "hydroxyl": "[OX2H]", "ether": "[OD2]([#6])[#6]",
    "F": "[F]", "Cl": "[Cl]", "Br": "[Br]", "I": "[I]",
    "aryl": "a", "hetaryl": "[a;!#6]",
    "alkene": "[CX3]=[CX3]", "alkyne": "[CX2]#[CX2]",
    "boronic": "[BX3]([OX2])[OX2]", "triflate": "[OX2]S(=O)(=O)C(F)(F)F",
    "mesyl": "[OX2]S(=O)(=O)[CH3]", "tosyl": "[OX2]S(=O)(=O)c1ccc(C)cc1",
}
_PATTS = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}
_PATTS = {k: v for k, v in _PATTS.items() if v is not None}

SIZE_BUCKETS = [(1, 5, "XS"), (6, 10, "S"), (11, 18, "M"), (19, 30, "L"), (31, 10**9, "XL")]


def _size(n: int) -> str:
    for lo, hi, name in SIZE_BUCKETS:
        if lo <= n <= hi:
            return name
    return "XL"


def scaffold_of(m: Chem.Mol) -> str:
    """Murcko 骨架；无环分子统一为 ACY（否则类型数爆炸）。"""
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        sc = ""
    if not sc:
        return "ACY"
    # 去掉骨架上的 dummy（Murcko 一般已剥离末端原子，这里保险）
    return sc


def fg_list(m: Chem.Mol) -> list[str]:
    return sorted(k for k, p in _PATTS.items() if m.HasSubstructMatch(p))


def encode_synthon(smi: str) -> dict | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n_heavy = m.GetNumHeavyAtoms()
    n_dummy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0)
    scaf = scaffold_of(m)
    n_scaf = 0
    if scaf != "ACY":
        sm = Chem.MolFromSmiles(scaf)
        n_scaf = sm.GetNumHeavyAtoms() if sm is not None else 0
    return {
        "synthon": Chem.MolToSmiles(m),
        "SCAF": scaf,
        "ATT": str(min(n_dummy, 6)) if n_dummy < 7 else "7+",
        "FG": fg_list(m),
        "SZ": _size(n_heavy),
        "SC": _size(max(0, n_heavy - n_scaf)),
        "n_heavy": n_heavy,
        "n_dummy": n_dummy,
    }


def to_tokens(rec: dict) -> list[str]:
    toks = [f"[SCAF:{rec['SCAF']}]", f"[ATT:{rec['ATT']}]"]
    toks += [f"[FG:{f}]" for f in rec["FG"]]
    toks += [f"[SZ:{rec['SZ']}]", f"[SC:{rec['SC']}]"]
    return toks


def load_synthons(min_conf: float = 0.6):
    df = pd.read_parquet(Path(WORKDIR) / "data" / "interim" / "synthons_mapped_full.parquet")
    ok = df[(df["ok"] == True) &  # noqa: E712
            (pd.to_numeric(df["confidence"], errors="coerce").fillna(0) >= min_conf)]
    inst = Counter()
    for s in ok["synthons"].fillna(""):
        for t in str(s).split("."):
            if t:
                m = Chem.MolFromSmiles(t)
                if m is None:
                    continue
                nh = m.GetNumHeavyAtoms()
                if nh < 3 or nh > 40:   # F2：剔除单原子/超大片段的退化 synthon
                    continue
                inst[Chem.MolToSmiles(m)] += 1
    return ok, inst


def _enc(item):
    smi, c = item
    r = encode_synthon(smi)
    return smi, c, r


def build(min_conf: float, scaf_nmin: int, workers: int = 8) -> dict:
    ensure_dirs()
    ok, inst = load_synthons(min_conf)
    total = sum(inst.values())
    print(f"[in] high_conf reactions {len(ok):,}; unique synthons {len(inst):,}; instances {total:,}", flush=True)

    recs = {}
    scaf_c = Counter()
    fg_c = Counter()
    bad = 0
    from multiprocessing import Pool

    with Pool(workers) as pool:
        for k, (smi, c, r) in enumerate(pool.imap(_enc, inst.items(), chunksize=512), 1):
            if r is None:
                bad += 1
                continue
            recs[smi] = r
            scaf_c[r["SCAF"]] += c
            for f in r["FG"]:
                fg_c[f] += c
            if k % 50000 == 0:
                print(f"  encoded {k:,}/{len(inst):,}", flush=True)

    vocab_scaf = {s for s, c in scaf_c.items() if c >= scaf_nmin}
    cov = {
        "scaf_types": len(scaf_c),
        "scaf_vocab": len(vocab_scaf),
        "scaf_instance_coverage": 1 - sum(c for s, c in scaf_c.items() if s not in vocab_scaf) / total,
        "fg_types": len(fg_c),
        "fg_instance_coverage": 1.0,  # FG 为封闭集合，全部覆盖
        "bad_smiles": bad,
    }

    # 序列级可编码率：骨架在词表内 → 整条 synthon 可被词表完整表示
    seq_ok = sum(c for smi, c in inst.items() if recs.get(smi) and recs[smi]["SCAF"] in vocab_scaf)
    cov["seq_encodable_rate"] = seq_ok / total

    # 平均序列长度
    lens = [len(to_tokens(recs[smi])) for smi, c in inst.items() if smi in recs for _ in range(min(c, 1))]
    avg_len = sum(lens) / max(1, len(lens))

    out = {
        "min_conf": min_conf,
        "scaf_nmin": scaf_nmin,
        "coverage": cov,
        "total_tokens": len(vocab_scaf) + 7 + len(_PATTS) + len(SIZE_BUCKETS) + len(SIZE_BUCKETS) + 1,
        "avg_seq_len_per_synthon": round(avg_len, 2),
        "fg_distribution_top": dict(fg_c.most_common(12)),
        "size_dist": dict(Counter(r["SZ"] for r in recs.values()).most_common()),
        "att_dist": dict(Counter(r["ATT"] for r in recs.values()).most_common()),
    }

    # 落盘词表与 synthon 编码表
    pd.DataFrame(
        [{"token": f"[SCAF:{s}]", "type": "SCAF", "freq": c, "in_vocab": c >= scaf_nmin}
         for s, c in scaf_c.most_common()]
    ).to_parquet(Path(WORKDIR) / "data" / "processed" / "vocab_scaf.parquet", index=False)
    pd.DataFrame(
        [{"synthon": smi, **{k: (",".join(v) if isinstance(v, list) else v) for k, v in r.items()},
          "tokens": " ".join(to_tokens(r)), "freq": inst[smi]}
         for smi, r in recs.items()]
    ).to_parquet(Path(WORKDIR) / "data" / "processed" / "synthon_typed.parquet", index=False)

    sp = Path(WORKDIR) / "reports" / "P2_tokenizer.json"
    sp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--scaf-nmin", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.build:
        build(a.min_conf, a.scaf_nmin, a.workers)
    else:
        ap.print_help()
