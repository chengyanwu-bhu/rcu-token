"""构建任务1（RCU-Token）的 G4 对照数据：同一个目标物的四种「同一信息、不同粒度」表示。

对照设计（关键：四者编码的是**同一个对象**——RCU 子图 + 离去基团，
避免"信息量不同"被审稿人指为不公平）：

  rcu   : [RCU:FG:amide@C][LG:O1-XS]                  ← 我们的类型化 token
  char  : 子图 SMILES 逐字符                          ← 字符级（同子图）
  atom  : 子图原子的环境 token（元素/度/芳香/杂化）    ← 原子级
  frag  : 子图经 BRICS 片段化后的片段 token            ← 片段级（SAFE 类似物）
  attr  : rcu + 属性 token（Δχ / pKa档 / 位阻 / 杂化）  ← 属性层（RQ3 消融）

无离去基团的中心（no_lg）在全部变体里都用同一个 `[MOL:<SCAF>]` token（不参与表示差异）。
LG token 亦全部共用 `[LG:...]`。
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT))
from synthon_token.src.rcu import rcu_of                   # noqa: E402
from synthon_token.src.serialize import lg_token           # noqa: E402
from synthon_token.src.tokenizer import encode_synthon     # noqa: E402

SEP = "<sep>"
SPECIAL = ["<pad>", "<sos>", "<eos>", "<sep>", "<unk_rcu>", "<unk_mol>", "<unk_lg>"]

CHI = {"H": 2.20, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
       "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16, "Br": 2.96, "I": 2.66}
PKA = {"Cl": -7, "Br": -9, "I": -10, "F": 3.2, "O": 16, "S": 7, "N": 35,
       "C": 50, "P": 2.1, "B": 9.2, "Si": 20}


def clean(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def _rcu_token(t: str | None) -> str:
    if not t:
        return "[RCU:?]"
    t = t.strip("[]")
    return f"[RCU:{t}]"


def _center_atom(mol: Chem.Mol):
    for a in mol.GetAtoms():
        for nb in a.GetNeighbors():
            if nb.GetAtomicNum() == 0:
                return a
    return None


@lru_cache(maxsize=40000)
def _sub_mol(syn_smi: str):
    """返回去掉映射号的 RCU 子图（由 rcu_of 内部逻辑得到）。入参需已去映射号。"""
    tok, sub, _info = rcu_of(syn_smi)
    if sub is None:
        m = Chem.MolFromSmiles(syn_smi)
        if m is None:
            return tok, None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return tok, Chem.Mol(m)
    s = Chem.Mol(sub)
    for a in s.GetAtoms():
        a.SetAtomMapNum(0)
        if a.HasProp("atomLabel"):
            a.ClearProp("atomLabel")
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", "*")
    return tok, s


_ISOD = re.compile(r"\[\d+\*\]")


def _norm_frag(smi: str) -> str:
    """把 BRICS 的 `[14*]` 编号统一成 `[*]`，否则同一片段因编号不同被当成不同类型。"""
    smi = _ISOD.sub("[*]", smi)
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else smi


def atom_tokens(m: Chem.Mol) -> list[str]:
    hyb = {Chem.HybridizationType.SP: "1", Chem.HybridizationType.SP2: "2",
           Chem.HybridizationType.SP3: "3", Chem.HybridizationType.S: "s",
           Chem.HybridizationType.SP3D: "4", Chem.HybridizationType.SP3D2: "5"}
    out = []
    for a in m.GetAtoms():
        sym = "*" if a.GetAtomicNum() == 0 else a.GetSymbol()
        if a.GetAtomicNum() == 0:
            out.append("[A:*]")
            continue
        ar = "a" if a.GetIsAromatic() else ""
        out.append(f"[A:{sym}{a.GetDegree()}{ar}&{hyb.get(a.GetHybridization(),'x')}]")
    return out


def frag_tokens(m: Chem.Mol) -> list[str]:
    try:
        frs = sorted({_norm_frag(x) for x in BRICS.BRICSDecompose(m)})
    except Exception:
        frs = []
    if not frs:
        frs = [_norm_frag(Chem.MolToSmiles(m))]
    return [f"[F:{f}]" for f in frs]


def attr_tokens(syn_mol: Chem.Mol, lg_mol: Chem.Mol | None, sub: Chem.Mol | None) -> list[str]:
    out = []
    c = _center_atom(syn_mol)
    if c is not None:
        sym = c.GetSymbol()
        hyb = str(c.GetHybridization())
        hyb = {"SP": "sp", "SP2": "sp2", "SP3": "sp3", "SP3D": "d", "SP3D2": "d2"}.get(hyb, "x")
        out.append(f"[AT:HYB={hyb}]")
        base = CHI.get(sym, 2.5)
        if lg_mol is not None:
            l = _center_atom(lg_mol)
            if l is not None:
                dchi = round(abs(base - CHI.get(l.GetSymbol(), 2.5)), 1)
                out.append(f"[AT:DCHI={dchi}]")
                pka = PKA.get(l.GetSymbol())
                if pka is not None:
                    bucket = ("<0" if pka < 0 else "0-10" if pka < 10 else
                              "10-20" if pka < 20 else "20-40" if pka < 40 else ">=40")
                    out.append(f"[AT:PKA={bucket}]")
        # 位阻代理：中心原子 2 键内的重原子数（在 RCU 子图上用距离矩阵算）
        mm = sub if sub is not None else syn_mol
        try:
            c_sub = _center_atom(mm)
            if c_sub is not None:
                dm = Chem.GetDistanceMatrix(mm)
                ci = c_sub.GetIdx()
                n = sum(1 for j, a in enumerate(mm.GetAtoms())
                        if a.GetAtomicNum() != 0 and dm[ci][j] <= 2)
                out.append(f"[AT:ST={min(n, 9)}]")
        except Exception:
            pass
    return out


def _work(row) -> dict | None:
    idx, synthons, lgs, roles = row
    syn = [x for x in str(synthons).split(".") if x]
    lg = [x for x in str(lgs).split(".") if x]
    rl = [x for x in str(roles).split("|") if x]
    si = li = 0
    out = {"rcu": [], "char": [], "atom": [], "frag": [], "attr": []}
    ncent = 0
    for role in rl:
        if role == "has_lg":
            if si >= len(syn) or li >= len(lg):
                break
            s_smi, l_smi = syn[si], lg[li]
            si += 1
            li += 1
            s_clean = clean(s_smi)
            l_clean = clean(l_smi)
            if s_clean is None:
                continue
            smol = Chem.MolFromSmiles(s_clean)
            lmol = Chem.MolFromSmiles(l_clean) if l_clean else None
            tok, sub = _sub_mol(s_clean)
            lg_tok = lg_token(l_smi)
            if ncent:
                for k in out:
                    out[k].append(SEP)
            out["rcu"] += [_rcu_token(tok), lg_tok]
            if sub is not None:
                sub_smi = Chem.MolToSmiles(sub)
                out["char"] += list(sub_smi) + [lg_tok]
                out["atom"] += atom_tokens(sub) + [lg_tok]
                out["frag"] += frag_tokens(sub) + [lg_tok]
            else:
                for k in ("char", "atom", "frag"):
                    out[k] += ["[U]"] + [lg_tok]
            out["attr"] += [_rcu_token(tok)] + attr_tokens(smol, lmol, sub) + [lg_tok]
            ncent += 1
        elif role == "small_transfer":
            li += 1
        elif role == "no_lg":
            if si >= len(syn):
                break
            s_smi = syn[si]
            si += 1
            sc = clean(s_smi)
            if sc is None:
                continue
            enc = encode_synthon(sc)
            if not enc:
                continue
            mtok = f"[MOL:{enc['SCAF']}]"
            if ncent:
                for k in out:
                    out[k].append(SEP)
            for k in out:
                out[k] += [mtok, "[LG:none]"]
            ncent += 1
    if ncent == 0:
        return None
    return {"idx": int(idx),
            **{k: " ".join(v) for k, v in out.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "synthon_token/data/interim/synthons_mapped_v2.parquet"))
    ap.add_argument("--splits", default=str(ROOT / "synthon_token/data/processed/splits_v2.parquet"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/data/processed/g4"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    d = pd.read_parquet(a.src, columns=["idx", "ok", "confidence", "roles", "synthons", "lgs"])
    d = d[d.ok == True]                                        # noqa: E712
    d["confidence"] = pd.to_numeric(d["confidence"], errors="coerce")
    d = d[d.confidence >= 0.6]
    if a.limit:
        d = d.head(a.limit)
    print(f"[input] {len(d):,}", flush=True)

    rows = [(r.idx, r.synthons, r.lgs, r.roles) for r in d.itertuples()]
    with Pool(a.workers) as pool:
        out = [x for x in pool.imap(_work, rows, chunksize=256) if x]
    print(f"[built] {len(out):,}", flush=True)

    df = pd.DataFrame(out)
    sp = pd.read_parquet(a.splits, columns=["idx", "split_random"])
    df = df.merge(sp, on="idx", how="left")
    df["split_random"] = df["split_random"].fillna("train")

    # 产物 SMILES（与 v2 数据一致：去映射号 + 排序）
    meta = pd.read_parquet(ROOT / "synthon_token/data/processed/uspto_unique.parquet",
                           columns=["rxn_id", "products"]).set_index("rxn_id")

    def clean_prod(p):
        if not isinstance(p, str):
            return None
        parts = []
        for s in p.split("."):
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            for at in m.GetAtoms():
                at.SetAtomMapNum(0)
            parts.append(Chem.MolToSmiles(m))
        return ".".join(sorted(parts)) if parts else None

    df["prod"] = [clean_prod(meta.loc[i, "products"]) if i in meta.index else None for i in df.idx]
    df = df[df["prod"].notna()].reset_index(drop=True)

    base = Path(a.out)
    variants = ["rcu", "char", "atom", "frag", "attr"]
    # 输入字符表（train）
    tr = df[df.split_random == "train"]
    in_chars = ["<pad>", "<unk>"] + sorted(set("".join(tr["prod"].tolist())))
    print(f"[in] {len(in_chars)} chars", flush=True)

    for v in variants:
        vd = base / v
        vd.mkdir(parents=True, exist_ok=True)
        cnt = Counter()
        for s in tr[v]:
            cnt.update(s.split())
        toks = [t for t in cnt if t not in SPECIAL]
        out_tokens = SPECIAL + sorted(toks)
        # 写三个 split
        for name in ("train", "val", "test"):
            sub = df[df.split_random == name][["idx", "prod", v]].rename(columns={v: "seq"})
            sub.to_parquet(vd / f"{name}.parquet", index=False)
        (vd / "vocab.json").write_text(json.dumps({
            "input_chars": in_chars, "output_tokens": out_tokens, "sep": SEP,
            "variant": v,
            "meta": {"n_train": int(len(tr)), "n_tokens": len(out_tokens)},
        }, ensure_ascii=False), encoding="utf-8")
        print(f"  [{v}] vocab {len(out_tokens):,} | train {len(tr):,}", flush=True)


if __name__ == "__main__":
    main()
