# -*- coding: utf-8 -*-
"""P0-T6c-2：从 ORD 全量中抽"非专利来源"反应，并**按来源类型分类**。

关键教训（实测发现）：
    单纯用 `provenance.patent` 为空判定"非专利"是**不可靠**的。
    ORD 中最大的一块（409,035 条）来自 doi:10.1039/C8SC04228D，
    是文献/Reaxys 授权数据——它没有 patent 字段，但**并非原创于非专利实验**，
    且**许可受限**（Reaxys 商业数据），不能当"开放非专利池"用。

因此本脚本产出三分类 source_class：
    patent      —— provenance.patent 非空，或数据集名匹配 uspto-grants*
    reaxys_like —— 数据集名/描述含 doi:10.1039/C8SC04228D
    literature  —— 其余（真正的学术文献/企业 ELN 来源）

输出：
    data/raw/ord_reactions.parquet      全量（含 source_class）
    data/processed/nonuspto_pool.parquet  仅 literature 类（默认的"非专利开放池"）
    reports/P0_ord_filter.json          各数据集统计

用法:
    python -m synthon_token.src.s0_ord_filter --workers 8
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from ord_schema.proto import reaction_pb2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR  # noqa: E402

ORD_DIR = Path(WORKDIR) / "data" / "raw" / "ord"
OUT_ALL = Path(WORKDIR) / "data" / "raw" / "ord_reactions.parquet"
OUT_POOL = Path(WORKDIR) / "data" / "processed" / "nonuspto_pool.parquet"

REACTANT = reaction_pb2.ReactionRole.REACTANT
REACTOR_ROLES = {REACTANT}
REAXYS_DOI = "10.1039/c8sc04228d"


def _smiles_of(comp) -> str | None:
    for ident in comp.identifiers:
        if ident.type == reaction_pb2.CompoundIdentifier.SMILES and ident.value:
            return ident.value
    return None


def parse_file(path: str) -> tuple[list[dict], dict]:
    """解析单个 ord_dataset parquet，返回 (rows, dataset_meta)。"""
    t = pq.read_table(path)
    md = t.schema.metadata or {}
    ds_name = (md.get(b"ord.name") or b"").decode("utf-8", "ignore")
    ds_desc = (md.get(b"ord.description") or b"").decode("utf-8", "ignore")
    ds_id = (md.get(b"ord.dataset_id") or b"").decode("utf-8", "ignore")

    low = (ds_name + " " + ds_desc).lower()
    if REAXYS_DOI in low:
        ds_class = "reaxys_like"
    elif "uspto" in low or "patent" in low:
        ds_class = "patent"
    else:
        ds_class = None  # 逐条判断

    rows = []
    col = t.column("reaction")
    for i in range(t.num_rows):
        r = reaction_pb2.Reaction()
        try:
            r.ParseFromString(col[i].as_py())
        except Exception:
            continue

        reactants, reagents = [], []
        for _, inp in r.inputs.items():
            for c in inp.components:
                s = _smiles_of(c)
                if not s:
                    continue
                if c.reaction_role == REACTANT or c.reaction_role == 0:
                    reactants.append(s)
                else:
                    reagents.append(s)

        products = []
        for oc in r.outcomes:
            for p in oc.products:
                s = _smiles_of(p)
                if s:
                    products.append(s)

        if not reactants or not products:
            continue

        patent = (r.provenance.patent or "").strip()
        doi = ""
        try:
            doi = (r.provenance.doi or "").strip()
        except Exception:
            pass

        if ds_class:
            cls = ds_class
        else:
            cls = "patent" if patent else "literature"

        rows.append(
            {
                "dataset_id": ds_id,
                "dataset_name": ds_name[:120],
                "source_class": cls,
                "reaction_id": r.reaction_id,
                "reactants": ".".join(reactants),
                "reagents": ".".join(reagents) if reagents else "",
                "products": ".".join(products),
                "n_reactants": len(reactants),
                "n_products": len(products),
                "patent": patent,
                "doi": doi,
            }
        )
    return rows, {"dataset_id": ds_id, "name": ds_name[:120], "class": ds_class or "mixed",
                  "n_rows": t.num_rows, "n_kept": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    files = sorted(str(p) for p in ORD_DIR.glob("*.parquet"))
    if not files:
        print(f"[FATAL] 未找到 ORD 文件: {ORD_DIR}", file=sys.stderr)
        return 2
    print(f"[ord] {len(files)} files", flush=True)

    from multiprocessing import Pool

    all_rows: list[dict] = []
    metas: list[dict] = []
    with Pool(a.workers) as pool:
        for k, (rows, meta) in enumerate(pool.imap_unordered(parse_file, files), 1):
            all_rows.extend(rows)
            metas.append(meta)
            if k % 15 == 0:
                print(f"[{k}/{len(files)}] rows={len(all_rows):,}", flush=True)

    df = pd.DataFrame(all_rows)
    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_ALL, index=False, compression="zstd")

    pool_df = df[df["source_class"] == "literature"].reset_index(drop=True)
    OUT_POOL.parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_parquet(OUT_POOL, index=False, compression="zstd")

    stats = {
        "ord_files": len(files),
        "rows_total_kept": int(len(df)),
        "by_class": {k: int(v) for k, v in df["source_class"].value_counts().items()},
        "by_class_unique_rxn": {
            k: int(df[df["source_class"] == k][["reactants", "products"]].drop_duplicates().shape[0])
            for k in df["source_class"].unique()
        },
        "pool_rows": int(len(pool_df)),
        "pool_unique_rxn": int(pool_df[["reactants", "products"]].drop_duplicates().shape[0]),
        "pool_report_count_max": (
            int(pool_df.groupby(["reactants", "products"]).size().max()) if len(pool_df) else 0
        ),
        "datasets": sorted(metas, key=lambda m: -m["n_kept"])[:12],
        "outputs": {"all": str(OUT_ALL), "pool": str(OUT_POOL)},
    }
    sp = Path(WORKDIR) / "reports" / "P0_ord_filter.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
