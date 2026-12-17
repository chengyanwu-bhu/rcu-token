# -*- coding: utf-8 -*-
"""P0-T2c：按 canon_key 去重，生成"唯一变换表"。

为什么必须做这一步（P0-T2b 的结论）：
- USPTO 全量 1,808,937 行中，同一化学变换被多件专利反复报道，唯一变换仅 1,090,333。
- 若按行统计词表频次，高频常见反应的权重会被放大（最高单条重复 282 次），
  导致合成子词表分布严重偏斜，G2 的"覆盖率≥95%"门禁失真。
- 因此：**词表频次、主训练集、数据划分一律基于本表**；需要条件多样性时回溯全量表。

代表行选择策略：
1. 优先保留 agents（试剂/溶剂）非空且字段最长的行 —— 信息量最大；
2. 其次取年份最早的一行（首发文献）；
3. 记录 report_count = 该变换在全量中的出现次数（保留"被反复验证"这一信号）。

用法:
    python -m synthon_token.src.s1c_unique
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import P, WORKDIR, ensure_dirs, env_fingerprint  # noqa: E402

COLS = [
    "rxn_id",
    "rxn_smiles",
    "reactants",
    "agents",
    "products",
    "year",
    "patent_number",
    "canon_key",
    "n_reactants",
    "n_products",
    "n_heavy_reactants",
    "sanitize_ok",
    "text_mined_yield",
]


def main() -> int:
    ensure_dirs()
    src = Path(P.raw.uspto_parquet)
    out = Path(P.processed).parent / "processed" / "uspto_unique.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = pd.read_parquet(src, columns=COLS)
    n_raw = len(df)
    print(f"[read] {n_raw:,} rows in {time.time()-t0:.1f}s", flush=True)

    # report_count：该变换在全量中被报道的次数
    freq = df["canon_key"].value_counts()
    df["report_count"] = df["canon_key"].map(freq).astype("int32")

    # 代表行：agents 长度降序 → 年份升序
    df["_agent_len"] = df["agents"].fillna("").str.len()
    df = df.sort_values(
        ["canon_key", "_agent_len", "year"], ascending=[True, False, True], kind="mergesort"
    )
    uniq = df.drop_duplicates(subset="canon_key", keep="first").drop(columns=["_agent_len"])
    uniq = uniq.reset_index(drop=True)

    uniq.to_parquet(out, index=False, compression="zstd")

    stats = {
        "input": str(src),
        "output": str(out),
        "rows_in": n_raw,
        "rows_out": len(uniq),
        "removed": n_raw - len(uniq),
        "elapsed_sec": round(time.time() - t0, 1),
        "report_count": {
            "min": int(uniq["report_count"].min()),
            "median": float(uniq["report_count"].median()),
            "max": int(uniq["report_count"].max()),
            "once": int((uniq["report_count"] == 1).sum()),
            "ge2": int((uniq["report_count"] >= 2).sum()),
            "ge10": int((uniq["report_count"] >= 10).sum()),
        },
        "agents_nonempty_rate": round(float((uniq["agents"].fillna("") != "").mean()), 4),
        "output_bytes": out.stat().st_size,
        "env": env_fingerprint(),
    }
    sp = WORKDIR / "reports" / "P0_unique_stats.json"
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
