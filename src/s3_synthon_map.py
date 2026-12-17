# -*- coding: utf-8 -*-
"""P2-T1c：基于原子映射的合成子抽取（映射版，替代无映射版）。

为什么换（见 reports/P2_extraction_path_decision.md）
--------------------------------------------------
无映射 + MCS 无法稳定给出"产物原子 ↔ 反应物原子"的对应关系，6 个版本实测
成功率 32–67% 或噪声不可控。原子映射下这一步变成确定性操作：

    反应物中 map 号出现在产物里的原子 → 保留（synthon 侧）
    反应物中 map 号不出现在产物里的原子 → 离去（LG 侧）

R8 的口径：映射只用于**离线构库**；在线推理时模型直接输出 synthon，不需要映射。

置信度策略
----------
RXNMapper 在 USPTO 子集上 confidence 中位 ~0.69，约 36% 低于 0.5。
因此本脚本保留 confidence 列，并给出 high_conf 标志（默认阈值 0.6），
构建词表时只用 high_conf 子集，全量映射留作训练语料。

用法
----
    python -m synthon_token.src.s3_synthon_map --limit 3000 --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import CFG, WORKDIR, ensure_dirs  # noqa: E402

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(max(1, (CFG.runtime.n_workers or 8) // 2))


def _strip_ext(smi: str) -> str:
    return smi.split(" |", 1)[0] if " |" in smi else smi


def _cut_and_split(mol: Chem.Mol, keep: set[int]) -> tuple[str, str, int]:
    """按 keep/非keep 边界断键，返回 (synthon_smiles, lg_smiles, n_attach)。"""
    drop = {a.GetIdx() for a in mol.GetAtoms()} - keep
    cut = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
           if (b.GetBeginAtomIdx() in keep) != (b.GetEndAtomIdx() in keep)]
    if not cut:
        return Chem.MolToSmiles(mol), "", 0

    rw = Chem.RWMol(mol)
    for i, j in cut:
        try:
            rw.RemoveBond(i, j)
        except Exception:
            continue
    for i, j in cut:
        for a in (i, j):
            d = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(a, d, Chem.BondType.SINGLE)
    # 关键：synthon 必须是"含进入产物原子"的那一片，**不能按片段大小猜**。
    # 反例（V116 HWE）：离去基团是磷酸酯（9 重原子）、保留部分只有 CH2-C#N（3 个），
    # 按大小选会把两者完全对调（已在 200 条人工判读中确认 5 例）。
    for i in keep:
        rw.GetAtomWithIdx(i).SetIntProp("__keep", 1)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        try:
            Chem.SanitizeMol(m, catchErrors=True)
        except Exception:
            return "", "", len(cut)

    frags = list(Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False))
    syn, rest = None, []
    for f in frags:
        if syn is None and any(a.HasProp("__keep") for a in f.GetAtoms()):
            syn = f
        else:
            rest.append(f)
    if syn is None:
        return "", "", len(cut)
    return (
        Chem.MolToSmiles(syn),
        ".".join(Chem.MolToSmiles(r) for r in rest) if rest else "",
        len(cut),
    )


def extract_mapped(mapped_rxn: str, confidence: float = 1.0,
                   min_conf: float = 0.6) -> dict:
    """从一个已映射的反应串抽取 synthon / LG。"""
    if ">>" not in mapped_rxn:
        return {"ok": False, "reason": "no_arrow"}
    react_s, prod_s = mapped_rxn.split(">>", 1)

    prods = [Chem.MolFromSmiles(s) for s in prod_s.split(".") if s]
    if not any(prods):
        return {"ok": False, "reason": "bad_product"}
    prod_maps: set[int] = set()
    for p in prods:
        if p is None:
            continue
        for a in p.GetAtoms():
            if a.GetAtomMapNum():
                prod_maps.add(a.GetAtomMapNum())

    synthons, lgs, roles, n_attach, n_small = [], [], [], 0, 0
    for s in react_s.split("."):
        if not s:
            continue
        q = Chem.MolFromSmiles(s)
        if q is None:
            roles.append("bad_mol")
            continue
        keep = {a.GetIdx() for a in q.GetAtoms() if a.GetAtomMapNum() in prod_maps}
        if not keep:
            roles.append("reagent")
            continue
        if len(keep) == q.GetNumAtoms():
            # 整体保留但本身很小（水、甲醇、甲醛等）：多数是被误判成"底物"的试剂/溶剂
            if q.GetNumHeavyAtoms() < 3:
                roles.append("small_transfer")
                lgs.append("")
                n_small += 1
                continue
            synthons.append(Chem.MolToSmiles(q))
            lgs.append("")
            roles.append("no_lg")
            continue
        syn, lg, na = _cut_and_split(q, keep)
        if not syn:
            roles.append("sanitize_fail")
            continue
        # 单原子/双原子"合成子"（如 CBr4 只贡献一个 Br，synthon=*Br）不是合成子，
        # 而是"小基团转移"：试剂把 Br/OH 交出去。这类不应进入 RCU 词表（21.6% 的反应含这种片段）。
        _sm = Chem.MolFromSmiles(syn)
        if _sm is not None and _sm.GetNumHeavyAtoms() < 3:
            roles.append("small_transfer")
            lgs.append(lg)
            n_attach += na
            n_small += 1
            continue
        synthons.append(syn)
        lgs.append(lg)
        n_attach += na
        roles.append("has_lg")

    if not synthons:
        return {"ok": False, "reason": "|".join(sorted(set(roles))) or "no_synthon"}

    return {
        "ok": True,
        "confidence": round(float(confidence), 4),
        "high_conf": bool(confidence >= min_conf),
        "n_synthon": len(synthons),
        "n_lg": sum(1 for x in lgs if x),
        "n_no_lg": roles.count("no_lg"),
        "n_small_transfer": n_small,
        "synthons": ".".join(synthons),
        "lgs": ".".join(x for x in lgs if x),
        "mapped_rxn": mapped_rxn,
        "roles": "|".join(roles),
        "attach_sites": n_attach,
    }


# ---- 每个 worker 懒加载一份模型 ----
_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from rxnmapper import RXNMapper

        _MODEL = RXNMapper()
    return _MODEL


def _worker(args):
    idx, rxn = args
    try:
        m = _get_model()
        out = m.get_attention_guided_atom_maps([_strip_ext(rxn)])[0]
        mapped = out.get("mapped_rxn") or ""
        conf = float(out.get("confidence") or 0.0)
        r = extract_mapped(mapped, conf)
        r["idx"] = idx
        if not r.get("ok"):
            r["mapped_rxn"] = mapped[:300]
        return r
    except Exception as e:
        return {"idx": idx, "ok": False, "reason": f"exc:{type(e).__name__}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(Path(WORKDIR) / "data" / "processed" / "uspto_unique.parquet"))
    ap.add_argument("--out", default=str(Path(WORKDIR) / "data" / "interim" / "synthons_mapped.parquet"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=CFG.runtime.n_workers)
    ap.add_argument("--min-conf", type=float, default=0.6)
    a = ap.parse_args()

    ensure_dirs()
    t0 = time.time()
    df = pd.read_parquet(a.input, columns=["rxn_id", "rxn_smiles"])
    if a.limit:
        df = df.head(a.limit)
    print(f"[in] {len(df):,} reactions  workers={a.workers}", flush=True)

    rows = []
    gen = ((i, s) for i, s in zip(df["rxn_id"], df["rxn_smiles"]))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(_worker, gen, chunksize=64), 1):
            rows.append(r)
            if k % 2000 == 0:
                el = time.time() - t0
                print(f"  {k:,}/{len(df):,}  {el:.0f}s  {k/el:.1f} rxn/s", flush=True)

    out = pd.DataFrame(rows)
    ok = out[out["ok"] == True].drop(columns=["ok"])  # noqa: E712
    fail = out[out["ok"] != True]  # noqa: E712
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False, compression="zstd")

    from collections import Counter

    role_c = Counter()
    for r in ok.get("roles", []):
        role_c.update(str(r).split("|"))

    stats = {
        "input_rows": int(len(df)),
        "ok": int(len(ok)),
        "ok_rate": round(len(ok) / max(1, len(df)), 4),
        "fail": int(len(fail)),
        "fail_reasons": fail["reason"].value_counts().head(8).to_dict() if len(fail) else {},
        "confidence_median": float(ok["confidence"].median()) if len(ok) else 0,
        "high_conf_rate": round(float(ok["high_conf"].mean()), 4) if len(ok) else 0,
        "component_roles": dict(role_c.most_common(10)),
        "n_synthon_dist": ok["n_synthon"].value_counts().head(8).to_dict() if len(ok) else {},
        "has_lg_rate": round(float((ok["n_lg"] > 0).mean()), 4) if len(ok) else 0,
        "attach_sites_mean": round(float(ok["attach_sites"].mean()), 3) if len(ok) else 0,
        "elapsed_sec": round(time.time() - t0, 1),
        "throughput_rxn_per_s": round(len(df) / max(1e-9, time.time() - t0), 1),
        "output": a.out,
    }
    sp = Path(WORKDIR) / "reports" / "P2_synthon_mapped.json"
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
