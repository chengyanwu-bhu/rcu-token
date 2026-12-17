# -*- coding: utf-8 -*-
"""P2-T1b：全局归属的无映射合成子抽取（synthon / LG 二分）。

两版演进（重要，勿回退）
------------------------
v1（局部映射）先对每个组分单独 MCS 再判"键环境是否变化"，结果**漏判**：
    交互偶联中"新生成的那根键"两端分属不同组分，局部映射里两侧邻居都缺席，
    因此真实底物也被判成"无反应中心"，成功率从 99.6% 掉到 66.7%。
v2（本版，全局归属）先把**所有组分**与产物建立全局对应关系，再在**产物侧**
    遍历每根产物键判断它是否在反应物侧存在：
      · 两端都映射、且同组分、且该键存在     → 保留键
      · 两端映射但跨组分 / 同组分无此键      → **新成键**，两端原子记为反应中心
      · 任一端未映射                        → 新成键，已映射一端记为反应中心
    这样 TEA / PPh3 / CBr4 这类"旁观试剂"因不含新成键原子被正确剔除。

输出：每个反应给出 synthon（带 `*` 连接点）与 LG 的 SMILES 拼接串，
      以及 `n_reactive`（全局反应中心原子数）供属性层使用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import CFG, WORKDIR, ensure_dirs  # noqa: E402
from synthon_token.src.s3_disconnect import _mcs_map  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def _assign_global(product: Chem.Mol, qs: list[Chem.Mol], timeout: float):
    """所有组分 → 产物的全局对应（**贪心**，与 RC-Dis 同策略）。

    为什么不能按"先到先得"：产物上同一个芳环可能同时被溶剂（甲苯）和真底物映射，
    先到者会把产物原子抢走，真底物随后只能拿到零星原子，导致反应中心判定失败
    （实测成功率从 66.7% 进一步掉到 40.6%）。
    因此先按"该组分能保住的产物键数"降序排序，再分配未被占用的产物原子。
    """
    pbonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in product.GetBonds()]
    cands = []
    for ci, q in enumerate(qs):
        m1, m2, _ = _mcs_map(product, q, timeout=timeout)
        if not m1:
            continue
        pos = {a: idx for idx, a in enumerate(m1)}
        keep = 0
        for i, j in pbonds:
            if i in pos and j in pos and q.GetBondBetweenAtoms(m2[pos[i]], m2[pos[j]]) is not None:
                keep += 1
        cands.append((keep, len(m1), ci, m1, m2))
    cands.sort(reverse=True, key=lambda x: (x[0], x[1]))

    assign: dict[int, tuple[int, int]] = {}
    per_comp: dict[int, tuple[list[int], list[int], int]] = {}
    for keep, _, ci, m1, m2 in cands:
        per_comp[ci] = (m1, m2, keep)
        for pa, qa in zip(m1, m2):
            assign.setdefault(pa, (ci, qa))
    return assign, per_comp


def _reactive_by_component(product: Chem.Mol, qs: list[Chem.Mol],
                           assign: dict[int, tuple[int, int]]) -> dict[int, set[int]]:
    """在产物侧逐键判定，返回 {component_idx: {comp_atom_idx, ...}} 反应中心原子。"""
    reactive: dict[int, set[int]] = {}
    for b in product.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = assign.get(i), assign.get(j)
        if ai is None and aj is None:
            continue
        if ai is None or aj is None:
            hit = ai if ai is not None else aj
            reactive.setdefault(hit[0], set()).add(hit[1])
            continue
        if ai[0] != aj[0]:
            reactive.setdefault(ai[0], set()).add(ai[1])
            reactive.setdefault(aj[0], set()).add(aj[1])
            continue
        if qs[ai[0]].GetBondBetweenAtoms(ai[1], aj[1]) is None:
            reactive.setdefault(ai[0], set()).add(ai[1])
            reactive.setdefault(aj[0], set()).add(aj[1])
            continue
        # 键级变化也要算反应中心：醇→醛、亚砜→砜这类官能团转化，
        # 原子一一对应、只有键级改变；若只比较连接性会全部漏判（实测漏判 62%）。
        qb = qs[ai[0]].GetBondBetweenAtoms(ai[1], aj[1])
        if abs(qb.GetBondTypeAsDouble() - b.GetBondTypeAsDouble()) > 1e-6:
            reactive.setdefault(ai[0], set()).add(ai[1])
            reactive.setdefault(aj[0], set()).add(aj[1])
    return reactive


def _frag_with_dummies(mol: Chem.Mol, cut_bonds: list[tuple[int, int]]):
    if not cut_bonds:
        return [mol]
    rw = Chem.RWMol(mol)
    for i, j in cut_bonds:
        try:
            rw.RemoveBond(i, j)
        except Exception:
            continue
    for i, j in cut_bonds:
        for a in (i, j):
            d = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(a, d, Chem.BondType.SINGLE)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return []
    return list(Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False))


def extract_one(product_smi: str, reactants_smi: str, timeout: float = 1.0,
                min_mapped_atoms: int = 3, min_mapped_ratio: float = 0.34,
                require_reactive: bool = False, min_contrib_ratio: float = 0.2) -> dict:
    p = Chem.MolFromSmiles(product_smi)
    if p is None:
        return {"ok": False, "reason": "bad_product"}

    qs = []
    for s in reactants_smi.split("."):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            qs.append(m)
    if not qs:
        return {"ok": False, "reason": "bad_reactants"}

    assign, per_comp = _assign_global(p, qs, timeout)
    if not assign:
        return {"ok": False, "reason": "no_map"}

    reactive = _reactive_by_component(p, qs, assign)
    n_reactive_total = sum(len(v) for v in reactive.values())

    # 产物原子贡献度：每个组分"拥有"多少个产物原子。
    # 这是无映射条件下最稳的底物判据——试剂（PPh3/CBr4/TEA）只贡献零星原子，
    # 真底物贡献产物骨架的绝大部分。反应中心门控（_reactive_by_component）
    # 受 MCS 对称匹配干扰，暂作辅助信号（见报告 P2_synthon_quality_gate.md）。
    from collections import Counter as _C
    owner = _C(ci for ci, _ in assign.values())
    n_assigned = max(1, len(assign))
    contrib_floor = max(min_mapped_atoms, min_contrib_ratio * n_assigned)

    synthons, lgs, roles = [], [], []
    for ci, q in enumerate(qs):
        if ci not in per_comp:
            roles.append("unmapped")
            continue
        m1, m2, _keep = per_comp[ci]
        mapped = set(m2)
        n_q = q.GetNumAtoms()
        if len(mapped) < min_mapped_atoms or len(mapped) / max(1, n_q) < min_mapped_ratio:
            roles.append("low_coverage")
            continue

        if owner.get(ci, 0) < contrib_floor:
            roles.append("minor_contributor")
            continue

        rc = reactive.get(ci, set())
        if require_reactive and not rc:
            roles.append("no_rc")
            continue

        if len(mapped) == n_q:
            synthons.append(Chem.MolToSmiles(q))
            lgs.append("")
            roles.append("no_lg")
            continue

        cut = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in q.GetBonds()
               if (b.GetBeginAtomIdx() in mapped) != (b.GetEndAtomIdx() in mapped)]
        if not cut:
            roles.append("no_cut")
            continue

        frags = _frag_with_dummies(q, cut)
        if not frags:
            roles.append("sanitize_fail")
            continue

        scored = []
        for f in frags:
            ndummy = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 0)
            scored.append((f.GetNumAtoms() - ndummy, -ndummy, f))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        syn = scored[0][2]
        rest = [x[2] for x in scored[1:]]
        synthons.append(Chem.MolToSmiles(syn))
        lgs.append(".".join(Chem.MolToSmiles(r) for r in rest) if rest else "")
        roles.append("has_lg")

    if not synthons:
        return {"ok": False, "reason": "|".join(sorted(set(roles))) or "no_synthon"}

    return {
        "ok": True,
        "n_synthon": len(synthons),
        "n_lg": sum(1 for x in lgs if x),
        "n_no_lg": roles.count("no_lg"),
        "synthons": ".".join(synthons),
        "lgs": ".".join(x for x in lgs if x),
        "roles": "|".join(roles),
        "attach_sites": sum(s.count("*") for s in synthons),
        "n_reactive": n_reactive_total,
        "n_contrib": int(sum(owner.values())),
    }


def _worker(args):
    idx, prod, react, min_ratio, gate = args
    try:
        r = extract_one(prod, react, min_mapped_ratio=min_ratio, require_reactive=gate)
        r["idx"] = idx
        return r
    except Exception as e:
        return {"idx": idx, "ok": False, "reason": f"exc:{type(e).__name__}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(Path(WORKDIR) / "data" / "processed" / "uspto_unique.parquet"))
    ap.add_argument("--out", default=str(Path(WORKDIR) / "data" / "interim" / "synthons.parquet"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=CFG.runtime.n_workers)
    ap.add_argument("--min-ratio", type=float, default=0.34)
    ap.add_argument("--no-rc-gate", action="store_true",
                    help="关闭反应中心门控（WIP：门控版成功率仅 32%%，根因未定位）")
    a = ap.parse_args()

    ensure_dirs()
    t0 = time.time()
    df = pd.read_parquet(a.input, columns=["rxn_id", "products", "reactants"])
    if a.limit:
        df = df.head(a.limit)
    print(f"[in] {len(df):,} reactions", flush=True)

    rows = []
    gate = not a.no_rc_gate
    gen = ((i, p, q, a.min_ratio, gate) for i, p, q in zip(df["rxn_id"], df["products"], df["reactants"]))
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(_worker, gen, chunksize=256), 1):
            rows.append(r)
            if k % 50000 == 0:
                print(f"  {k:,}/{len(df):,}  {time.time()-t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    ok = out[out["ok"] == True].drop(columns=["ok"])  # noqa: E712
    fail = out[out["ok"] != True]  # noqa: E712
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False, compression="zstd")

    from collections import Counter

    role_c = Counter()
    for r in ok["roles"]:
        role_c.update(str(r).split("|"))

    stats = {
        "input_rows": int(len(df)),
        "ok": int(len(ok)),
        "ok_rate": round(len(ok) / max(1, len(df)), 4),
        "fail": int(len(fail)),
        "fail_reasons": fail["reason"].value_counts().head(8).to_dict() if len(fail) else {},
        "component_roles": dict(role_c.most_common(10)),
        "n_synthon_dist": ok["n_synthon"].value_counts().head(8).to_dict() if len(ok) else {},
        "has_lg_rate": round(float((ok["n_lg"] > 0).mean()), 4) if len(ok) else 0,
        "attach_sites_mean": round(float(ok["attach_sites"].mean()), 3) if len(ok) else 0,
        "n_reactive_median": float(ok["n_reactive"].median()) if len(ok) else 0,
        "elapsed_sec": round(time.time() - t0, 1),
        "output": a.out,
    }
    sp = Path(WORKDIR) / "reports" / "P2_synthon_extract.json"
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
