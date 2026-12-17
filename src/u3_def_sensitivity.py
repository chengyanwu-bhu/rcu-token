"""U3（CPU 部分）：RCU 定义敏感性 —— 半径 r=1/2/3、纯官能团、纯拓扑。

输入与 P2_rcu_vocab_v2 相同：高置信（≥0.6）synthon 实例，按实例频次加权。
产出：reports/U3_def_sensitivity.json
"""
from __future__ import annotations
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from synthon_token.src.rcu import FG_ORDER, _PATTS, _center_atom, _ring_atoms, _r2, _with_all_dummies, rcu_of  # noqa: E402


def _sig(mol, c, keep):
    def lab(i):
        a = mol.GetAtomWithIdx(i)
        return "*" if a.GetAtomicNum() == 0 else f"{a.GetSymbol()}{a.GetDegree()}"
    others = sorted(k for k in keep if k != c)
    return f"[SIG:{lab(c)}-{'-'.join(lab(k) for k in others)}]"


def _nbrs(mol, c, radius):
    keep = {c}
    frontier = {c}
    for _ in range(radius):
        nxt = set()
        for i in frontier:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() not in keep:
                    nxt.add(nb.GetIdx())
        keep |= nxt
        frontier = nxt
    return keep


def variants(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    c = _center_atom(m)
    if c is None:
        return None
    fg_tok = None
    for name in FG_ORDER:
        p = _PATTS.get(name)
        if p is None:
            continue
        for match in m.GetSubstructMatches(p):
            if c in match:
                fg_tok = f"[FG:{name}@{m.GetAtomWithIdx(c).GetSymbol()}]"
                break
        if fg_tok:
            break
    ring = _ring_atoms(m, c)
    out = {}
    for tag, r in (("r1", 1), ("C", 2), ("r3", 3)):
        if fg_tok:
            out[tag] = fg_tok
        else:
            keep = _with_all_dummies(m, _nbrs(m, c, r) | ring)
            out[tag] = _sig(m, c, keep)
    out["fg_only"] = fg_tok if fg_tok else f"[EL:{m.GetAtomWithIdx(c).GetSymbol()}]"
    keep2 = _with_all_dummies(m, _r2(m, c) | ring)
    out["topo_only"] = _sig(m, c, keep2)
    return out


def _work(item):
    smi, n = item
    try:
        return smi, n, variants(smi)
    except Exception:
        return smi, n, None


def main():
    d = pd.read_parquet(ROOT / "synthon_token/data/interim/synthons_mapped_v2.parquet",
                        columns=["ok", "confidence", "synthons"])
    d = d[d.ok == True]  # noqa: E712
    d["confidence"] = pd.to_numeric(d["confidence"], errors="coerce")
    d = d[d.confidence >= 0.6]
    uniq = Counter()
    for s in d.synthons.fillna(""):
        for f in str(s).split("."):
            if f and "*" in f:
                uniq[f] += 1
    print(f"[uniq] {len(uniq):,} synthons, {sum(uniq.values()):,} instances", flush=True)
    items = list(uniq.items())
    with Pool(3) as pool:
        res = list(pool.imap(_work, items, chunksize=256))
    names = ["C", "r1", "r3", "fg_only", "topo_only"]
    cnt = {k: Counter() for k in names}
    fail = 0
    agree = Counter()
    n_ok = 0
    for smi, n, v in res:
        if v is None:
            fail += n
            continue
        n_ok += n
        for k in names:
            cnt[k][v[k]] += n
        for k in ("r1", "r3", "fg_only", "topo_only"):
            agree[k] += n if v[k] == v["C"] else 0
    rep = {"n_instances": sum(uniq.values()), "n_unique": len(uniq), "n_ok": n_ok, "fail": fail, "variants": {}}
    for k in names:
        c = cnt[k]
        n_inst = sum(c.values())
        v3 = sum(v for v in c.values() if v >= 3)
        v10 = sum(v for v in c.values() if v >= 10)
        rep["variants"][k] = {
            "n_types": len(c),
            "type_instance_ratio": round(len(c) / n_inst, 4),
            "instances": n_inst,
            "cov_N3": round(v3 / n_inst, 4),
            "cov_N10": round(v10 / n_inst, 4),
            "top1_share": round(c.most_common(1)[0][1] / n_inst, 4),
            "top1": c.most_common(1)[0][0],
            "fg_share": round(sum(v for t, v in c.items() if t.startswith("[FG:")) / n_inst, 4),
            "agree_with_C": round(agree[k] / n_ok, 4) if k in agree else 1.0,
        }
    (ROOT / "synthon_token/reports/U3_def_sensitivity.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
