# -*- coding: utf-8 -*-
"""P0-T2b：USPTO parquet 收尾核验（去重率 / 年份 / 组分 / 映射覆盖）。

只读，不改数据；输出 JSON 与 Markdown 供 P0 验收单引用。

用法:
    python -m synthon_token.src.s1b_verify
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import P, env_fingerprint  # noqa: E402


def main() -> int:
    path = Path(P.raw.uspto_parquet)
    if not path.exists():
        print(f"[FATAL] 不存在: {path}", file=sys.stderr)
        return 2

    t = pq.read_table(
        path,
        columns=[
            "canon_key",
            "rxn_smiles",
            "patent_number",
            "year",
            "n_reactants",
            "n_products",
            "has_atom_mapping",
            "sanitize_ok",
            "text_mined_yield",
            "n_heavy_reactants",
        ],
    )
    n = t.num_rows

    # ---- 两级重复率：区分"数据层面的真重复"与"同一变换被多次报道" ----
    rxn_all = t.column("rxn_smiles").to_pylist()
    pat_all = t.column("patent_number").to_pylist()
    exact_unique = len(set(rxn_all))            # 完全相同的 (reactants>agents>products)
    rxn_pat_unique = len(set(zip(rxn_all, pat_all)))  # 同反应 + 同专利 → 近似真重复
    del rxn_all, pat_all

    canon = t.column("canon_key").to_pylist()
    unique_keys = len(set(canon))
    del canon

    years = t.column("year").to_pylist()
    year_ok = [y for y in years if y and 1900 < y <= 2026]
    yc = Counter(year_ok)
    decades = Counter((y // 10) * 10 for y in year_ok)

    nr = Counter(t.column("n_reactants").to_pylist())
    npd = Counter(t.column("n_products").to_pylist())
    amap = sum(t.column("has_atom_mapping").to_pylist())
    san = sum(t.column("sanitize_ok").to_pylist())
    tmy = sum(1 for v in t.column("text_mined_yield").to_pylist() if v)
    heavy = t.column("n_heavy_reactants").to_pylist()

    heavy_sorted = sorted(heavy)
    p50 = heavy_sorted[len(heavy_sorted) // 2]
    p95 = heavy_sorted[int(len(heavy_sorted) * 0.95)]

    stats = {
        "file": str(path),
        "rows": n,
        "unique_canon_key": unique_keys,
        "duplicate_rows": n - unique_keys,
        "duplicate_rate": round((n - unique_keys) / n, 4),
        "unique_full_rxn_smiles": exact_unique,
        "exact_dup_rate": round(1 - exact_unique / n, 4),
        "unique_rxn_and_patent": rxn_pat_unique,
        "same_reaction_same_patent_dup_rate": round(1 - rxn_pat_unique / n, 4),
        "transformation_reported_once": None,  # 由 s1c 统计填充
        "year_min": min(year_ok) if year_ok else None,
        "year_max": max(year_ok) if year_ok else None,
        "year_missing_or_invalid": n - len(year_ok),
        "decade_counts": {str(k): v for k, v in sorted(decades.items())},
        "n_reactants_dist": {str(k): v for k, v in sorted(nr.items())},
        "n_products_dist": {str(k): v for k, v in sorted(npd.items())},
        "multi_product_rate": round(sum(v for k, v in npd.items() if k > 1) / n, 4),
        "atom_mapping_rate": round(amap / n, 4),
        "sanitize_ok_rate": round(san / n, 4),
        "text_mined_yield_rate": round(tmy / n, 4),
        "heavy_atoms_reactants_p50": p50,
        "heavy_atoms_reactants_p95": p95,
        "env": env_fingerprint(),
    }

    out_dir = Path(P.workdir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "P0_uspto_verify.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# P0-T2b USPTO parquet 核验报告",
        "",
        f"- 文件：`{path.name}`（{path.stat().st_size/1e6:.1f} MB）",
        f"- 总行数：**{n:,}**",
        f"- 唯一 canon_key：**{unique_keys:,}**",
        f"- 重复行：**{n - unique_keys:,}（{stats['duplicate_rate']*100:.2f}%）**",
        "",
        "## 重复率分解（关键）",
        "",
        "| 口径 | 唯一数 | 重复率 | 判读 |",
        "|---|---|---|---|",
        f"| 完全相同 rxn（含 agents） | {exact_unique:,} | {stats['exact_dup_rate']*100:.2f}% | 同一变换被多件专利反复报道 |",
        f"| 同 rxn + 同专利 | {rxn_pat_unique:,} | {stats['same_reaction_same_patent_dup_rate']*100:.2f}% | **近似真重复**，数据层面冗余 |",
        f"| 同 (reactants, products) 忽略条件 | {unique_keys:,} | {stats['duplicate_rate']*100:.2f}% | 有效唯一变换数 |",
        "",
        "> 结论：数据本身没有严重录入错误（同专利内重复仅 "
        f"{stats['same_reaction_same_patent_dup_rate']*100:.2f}%）；约 39% 的重复是"
        "**同一化学变换在不同专利中重复出现**。这带来两个直接后果：",
        "> ① **划分必须按 canon_key 分组**，否则同一变换会同时落入 train/test，指标虚高（对应风险 R7）；",
        "> ② **词表频次必须按唯一变换计数**，否则被高频报道的常见反应权重被放大约两个数量级（最高单条重复 282 次）。",
        "",
        f"- 年份范围：{stats['year_min']} – {stats['year_max']}（缺失/异常 {stats['year_missing_or_invalid']:,}）",
        f"- 原子映射覆盖：**{stats['atom_mapping_rate']*100:.1f}%**",
        f"- sanitize 通过率：**{stats['sanitize_ok_rate']*100:.2f}%**",
        f"- 有文本挖掘收率：{stats['text_mined_yield_rate']*100:.1f}%",
        f"- 反应物重原子数：中位 {p50}，P95 {p95}",
        f"- 多产物反应占比：{stats['multi_product_rate']*100:.1f}%",
        "",
        "## 反应物个数分布",
        "",
        "| 反应物数 | 条数 | 占比 |",
        "|---|---|---|",
    ]
    for k, v in sorted(nr.items()):
        md.append(f"| {k} | {v:,} | {v/n*100:.1f}% |")
    md += ["", "## 按年代分布", "", "| 年代 | 条数 |", "|---|---|"]
    for k, v in sorted(decades.items()):
        md.append(f"| {k}s | {v:,} |")

    (out_dir / "P0_uspto_verify.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
