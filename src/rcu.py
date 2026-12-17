# -*- coding: utf-8 -*-
"""P2-T1e：RCU（反应中心单元）定义 C —— 官能团优先 + 拓扑兜底。

定义（用户 2026-12-12 拍板）
--------------------------
对每个 synthon（带 `*` 连接点）：
1. 取连接点的重原子邻居 = **反应中心原子** c。
2. 按优先级在预定义官能团 SMARTS 中查找"包含 c 的匹配"：
   命中 → token = `[FG:<类别>@<c的元素>]`，RCU 子图 = 该官能团匹配 + c 的其余邻居。
3. 未命中 → token = `[SIG:<c的元素(度)>-<r=2 邻域原子(度)>...]`，
   RCU 子图 = c 的 2 层邻域（含 dummy，便于标注连接点）。

为什么这样分工（见 docs/RCU方案对比_A拓扑vsB官能团.md）
- 纯官能团：仅命中 33.7%，其余塌缩为 `[EL:C|C]`，异丙基与乙基不可分；
- 纯拓扑：307 类，但不可命名；
- C：1/3 可命名 + 2/3 保分辨率，词表 201（N≥3），覆盖 93.7%。

用法
----
    from synthon_token.src.rcu import rcu_of
    tok, mol = rcu_of("*C(=O)N(C)C")
"""
from __future__ import annotations

from rdkit import Chem

# 官能团优先级：越具体的放前面（酰胺先于胺，酯先于醚）
FG_ORDER = [
    "amide", "ester", "carboxyl", "ketone", "aldehyde", "nitro", "nitrile",
    "sulfonamide", "sulfonyl", "boronic", "triflate", "mesyl", "tosyl",
    "aniline", "amine_1", "amine_2", "amine_3", "hydroxyl", "ether",
    "alkene", "alkyne", "aryl", "hetaryl", "F", "Cl", "Br", "I",
]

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
_PATTS = {k: Chem.MolFromSmarts(FG_SMARTS[k]) for k in FG_ORDER}
_PATTS = {k: v for k, v in _PATTS.items() if v is not None}


def _center_atom(mol: Chem.Mol) -> int | None:
    """连接点（dummy）的重原子邻居；多连接点时取第一个。"""
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            for nb in a.GetNeighbors():
                if nb.GetAtomicNum() != 0:
                    return nb.GetIdx()
    return None


def _neighbor_orig(mol: Chem.Mol, i: int) -> list[int]:
    return [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]


def _with_all_dummies(mol: Chem.Mol, keep: set[int]) -> set[int]:
    """把所有连接点（dummy）及其一层邻居并入子图。

    否则像"单底物双连接"（分子内环化）只会保留一个 R，图上丢失另一个连接点，
    判读时会被当成"抓漏了一处"。
    """
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        return keep
    out = set(keep) | set(dummies)
    for d in dummies:
        for nb in mol.GetAtomWithIdx(d).GetNeighbors():
            out.add(nb.GetIdx())
    return out


def _subgraph(mol: Chem.Mol, keep: set[int]) -> Chem.Mol | None:
    """按原子集合取子图（保留它们之间的键）。"""
    em = Chem.RWMol()
    idx: dict[int, int] = {}
    for i in sorted(keep):
        src = mol.GetAtomWithIdx(i)
        a = Chem.Atom(src)
        if a.GetAtomicNum() != 0:
            # 断键后价态不足会被 RDKit 判成自由基（绘制出一个小黑点，看起来像多一个原子）。
            # 这里让非 dummy 原子恢复隐式氢：片段按"加氢饱和"的合理结构展示。
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
            a.SetNumRadicalElectrons(0)
        else:
            a.SetNoImplicit(True)
        idx[i] = em.AddAtom(a)
    # 断键会把部分杂原子变成"孤立负离子"（如胺的 N-），化学上不合理：
    # 若该负电荷没有相邻正电荷配对（排除硝基/氮氧化物这类真实电荷分离），
    # 就清零电荷，交给 sanitize 补氢（N- → NH）。
    for i in list(idx):
        a = em.GetAtomWithIdx(idx[i])
        q = a.GetFormalCharge()
        if q != 0 and a.GetSymbol() in ("N", "O", "S"):
            # 只处理"孤立"电荷：邻居里存在反号电荷才视为真实电荷分离（硝基 N+/O-、N-氧化物）
            paired = any(em.GetAtomWithIdx(idx[j]).GetFormalCharge() * q < 0
                         for j in _neighbor_orig(mol, i) if j in idx)
            if not paired:
                a.SetFormalCharge(0)
                a.SetNoImplicit(False)

    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in idx and v in idx:
            em.AddBond(idx[u], idx[v], b.GetBondType())
    try:
        m = em.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def _ring_atoms(mol: Chem.Mol, c: int) -> set[int]:
    """c 所在的所有环的原子集合（单原子芳基匹配会把环丢掉，必须补回）。"""
    out: set[int] = set()
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if c in ring:
            out |= set(ring)
    return out


def _r2(mol: Chem.Mol, c: int) -> set[int]:
    keep = {c}
    frontier = {c}
    for _ in range(2):
        nxt: set[int] = set()
        for i in frontier:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() not in keep:
                    nxt.add(nb.GetIdx())
        keep |= nxt
        frontier = nxt
    return keep


def _sig(mol: Chem.Mol, c: int, keep: set[int]) -> str:
    def lab(i: int) -> str:
        a = mol.GetAtomWithIdx(i)
        if a.GetAtomicNum() == 0:
            return "*"
        return f"{a.GetSymbol()}{a.GetDegree()}"

    # 中心在前，其余按元素+度排序，保证确定性
    others = sorted(k for k in keep if k != c)
    return f"[SIG:{lab(c)}-{'-'.join(lab(k) for k in others)}]"


def rcu_of(synthon_smi: str) -> tuple[str | None, Chem.Mol | None, dict]:
    """返回 (token, RCU 子图 Mol, 诊断信息)。"""
    m = Chem.MolFromSmiles(synthon_smi)
    if m is None:
        return None, None, {"reason": "bad_smiles"}
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)  # 映射号会污染 token 身份

    c = _center_atom(m)
    if c is None:
        return None, None, {"reason": "no_attachment"}

    for name in FG_ORDER:
        p = _PATTS.get(name)
        if p is None:
            continue
        for match in m.GetSubstructMatches(p):
            if c in match:
                keep = set(match)
                # 单原子匹配（如芳基 `a`）会丢掉整个环 → 必须把环补上
                keep |= _ring_atoms(m, c)
                # 连接点 dummy 也纳入，便于可视化标注与重建
                keep |= {a.GetIdx() for a in m.GetAtomWithIdx(c).GetNeighbors()
                         if a.GetAtomicNum() == 0}
                keep = _with_all_dummies(m, keep)
                sub = _subgraph(m, keep)
                tok = f"[FG:{name}@{m.GetAtomWithIdx(c).GetSymbol()}]"
                return tok, sub, {"reason": "fg", "fg": name, "keep": len(keep), "mol_atoms": m.GetNumAtoms()}

    keep = _with_all_dummies(m, _r2(m, c) | _ring_atoms(m, c))
    sub = _subgraph(m, keep)
    return _sig(m, c, keep), sub, {"reason": "sig", "keep": len(keep), "mol_atoms": m.GetNumAtoms()}


def rcu_svg_mol(synthon_smi: str) -> Chem.Mol | None:
    """取可绘制的 RCU 子图；若子图失败则退回原分子。"""
    _, sub, _ = rcu_of(synthon_smi)
    return sub if sub is not None else Chem.MolFromSmiles(synthon_smi)


if __name__ == "__main__":
    for s in ["*C(=O)N(C)C", "*c1ccccc1", "*CC(C)C", "*B(O)O", "*C(=O)OCC"]:
        tok, _, info = rcu_of(s)
        print(f"{s:14s} -> {tok}   {info}")
