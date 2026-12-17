# -*- coding: utf-8 -*-
"""P1-T1：RC-Dis v0.2 库化（无原子映射的组分锚定断键，CWA）。

来源：`analysis/rcdis.py`（作者原有实现，v0.2）。本文件为**自包含副本**，
原因：训练要在 Kaggle/云机上跑，不能依赖工作区内 `analysis/` 目录；
同时保留 `src/test_s3_regression.py` 对旧实现的逐条回归比对，防止两版漂移。

核心思想（不依赖 atom mapping）：
- 对每个底物组分分别与产物做 MCS 对齐；
- 按"能保住的产物键数"贪心分配产物原子（避免溶剂如乙醚抢走片段制造假断键）；
- 跨组分的产物键 = 断键；同组分内产物有、底物无的键也算断键。

对外接口：
    disconnections(product, precursors, ...) -> (breaks, coverage)
    disconnections_from_smiles(prod_smi, prec_smis) -> (breaks, coverage)
    batch_disconnect(rows, n_workers) -> list[dict]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.*")

__all__ = [
    "disconnections",
    "disconnections_from_smiles",
    "batch_disconnect",
    "parse_precursors",
]


def _mcs_map(a, b, timeout=1, min_atoms=2, bond_compare=None):
    """返回 (a 原子索引列表, b 原子索引列表, 匹配原子数)。

    bond_compare=CompareAny 时只比较连接性，键级变化（硝基/羧酸根/互变）不算断键。
    """
    if bond_compare is None:
        bond_compare = rdFMCS.BondCompare.CompareAny
    res = rdFMCS.FindMCS(
        [a, b],
        maximizeBonds=True,
        threshold=1.0,
        timeout=int(timeout),
        verbose=False,
        matchValences=False,
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
        matchChiralTag=False,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=bond_compare,
        ringCompare=rdFMCS.RingCompare.IgnoreRingFusion,
    )
    if res.canceled or res.numAtoms < min_atoms:
        return None, None, 0
    q = Chem.MolFromSmarts(res.smartsString)
    if q is None:
        return None, None, 0
    m1 = a.GetSubstructMatch(q)
    m2 = b.GetSubstructMatch(q)
    if not m1 or not m2 or len(m1) != len(m2):
        return None, None, 0
    return list(m1), list(m2), len(m1)


def disconnections(product, precursors, timeout=1, return_detail=False, return_index=False):
    """主体断键函数（与 v0.2 完全一致）。

    product    : RDKit Mol（目标分子，不需要原子映射）
    precursors : [Mol, ...]（底物组分，不需要原子映射）
    return_index=True 时断键用产物原子索引表示（供画图/人工评审），
    否则用规范轨道对（跨分子可比，供指标计算）。
    返回 (断键集合, 覆盖率)；覆盖率 = 可归属到某个组分的产物原子比例。
    """
    if not precursors:
        return (set(), 0.0) if not return_detail else (set(), 0.0, {})

    pbonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in product.GetBonds()]
    cands = []
    for qi, q in enumerate(precursors):
        m1, m2, k = _mcs_map(product, q, timeout)
        if not m1:
            continue
        pos = {a: idx for idx, a in enumerate(m1)}
        keep = 0
        for i, j in pbonds:
            if i in pos and j in pos and q.GetBondBetweenAtoms(m2[pos[i]], m2[pos[j]]) is not None:
                keep += 1
        cands.append((keep, k, qi, m1, m2))
    cands.sort(reverse=True, key=lambda x: (x[0], x[1]))

    assign = {}
    for keep, k, qi, m1, m2 in cands:
        for pa, qa in zip(m1, m2):
            if pa not in assign:
                assign[pa] = (qi, qa)

    if return_index:
        key = lambda i, j: (min(i, j), max(i, j))  # noqa: E731
    else:
        rank = list(Chem.CanonicalRankAtoms(product, breakTies=False))
        key = lambda i, j: (min(rank[i], rank[j]), max(rank[i], rank[j]))  # noqa: E731

    breaks = set()
    for bd in product.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        ai, aj = assign.get(i), assign.get(j)
        if ai is None or aj is None:
            breaks.add(key(i, j))
            continue
        hit = False
        if ai[0] == aj[0] and precursors[ai[0]].GetBondBetweenAtoms(ai[1], aj[1]) is not None:
            hit = True
        if not hit:
            breaks.add(key(i, j))

    cov = len(assign) / max(1, product.GetNumAtoms())
    if return_detail:
        return breaks, cov, assign
    return breaks, cov


# ---------------------------------------------------------------- 便捷封装

def parse_precursors(smiles: str) -> list:
    """把 'A.B.C' 形式的底物串解析为 Mol 列表（跳过无法解析的组分）。"""
    out = []
    for s in smiles.split("."):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.append(m)
    return out


def disconnections_from_smiles(prod_smi: str, prec_smis: str, **kw):
    """SMILES 版本；任一侧无法解析时返回 (set(), 0.0) 并标记 parse_ok=False。"""
    p = Chem.MolFromSmiles(prod_smi)
    precs = parse_precursors(prec_smis)
    if p is None or not precs:
        res = (set(), 0.0) if not kw.get("return_detail") else (set(), 0.0, {})
        return res
    return disconnections(p, precs, **kw)


def _worker(args):
    idx, prod, prec = args
    try:
        breaks, cov = disconnections_from_smiles(prod, prec)
        return {"idx": idx, "n_break": len(breaks), "coverage": round(cov, 4), "ok": True}
    except Exception as e:  # 单条失败不拖垮整批
        return {"idx": idx, "n_break": -1, "coverage": 0.0, "ok": False, "err": str(e)[:120]}


def batch_disconnect(rows: Iterable[tuple], n_workers: int = 4) -> list[dict]:
    """rows: [(idx, product_smiles, precursor_smiles), ...]"""
    from multiprocessing import Pool

    rows = list(rows)
    with Pool(n_workers) as pool:
        return pool.map(_worker, rows, chunksize=64)


if __name__ == "__main__":  # 简易自检
    demo = ("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)OC(C)=O.O=C(O)c1ccccc1O")
    print(disconnections_from_smiles(*demo))
