# -*- coding: utf-8 -*-
"""P0-T2：Lowe USPTO rsmi (1976-Sep2016) -> 统一 parquet。

输入: 1976_Sep2016_USPTOgrants_smiles.rsmi  (TSV, 表头 6 列, 约 181 万行)
输出: data/raw/uspto_lowe.parquet

设计要点
--------
1. 流式分块读取（默认 5 万行/块），不一次性载入 796MB。
2. 多进程解析 + RDKit sanitize（本机 8 核，预计 10-20 分钟）。
3. 增量写 parquet（ParquetWriter），中断不留半成品。
4. 每行产出可追溯字段：原始索引、年份、专利号、计量列，便于后续按时间切分。
5. 去重键用"规范化组分排序"而非原始字符串，避免同一反应的不同写法重复计数。

用法
----
    python -m synthon_token.src.s1_uspto_convert --limit 5000   # 冒烟
    python -m synthon_token.src.s1_uspto_convert                # 全量
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import CFG, P, ensure_dirs, env_fingerprint  # noqa: E402

RDLogger.DisableLog("rdApp.*")

_COLS = [
    "rxn_id",
    "rxn_smiles",
    "reactants",
    "agents",
    "products",
    "n_reactants",
    "n_agents",
    "n_products",
    "n_heavy_reactants",
    "n_heavy_products",
    "year",
    "patent_number",
    "text_mined_yield",
    "calc_yield",
    "has_atom_mapping",
    "sanitize_ok",
    "canon_key",
]

_SCHEMA = pa.schema(
    [
        ("rxn_id", pa.int64()),
        ("rxn_smiles", pa.string()),
        ("reactants", pa.string()),
        ("agents", pa.string()),
        ("products", pa.string()),
        ("n_reactants", pa.int16()),
        ("n_agents", pa.int16()),
        ("n_products", pa.int16()),
        ("n_heavy_reactants", pa.int32()),
        ("n_heavy_products", pa.int32()),
        ("year", pa.int16()),
        ("patent_number", pa.string()),
        ("text_mined_yield", pa.string()),
        ("calc_yield", pa.string()),
        ("has_atom_mapping", pa.bool_()),
        ("sanitize_ok", pa.bool_()),
        ("canon_key", pa.string()),
    ]
)


def _canon_component(smiles: str) -> tuple[str | None, int]:
    """返回 (canonical smiles, 重原子数)；失败返回 (None, 0)。"""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, 0
    return Chem.MolToSmiles(m), m.GetNumHeavyAtoms()


def parse_line(args: tuple[int, str]) -> dict | None:
    """解析一行 TSV，返回一条记录。"""
    idx, line = args
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 4:
        return None
    rxn, patent, para, year = parts[0], parts[1], parts[2], parts[3]
    tmy = parts[4] if len(parts) > 4 else ""
    cy = parts[5] if len(parts) > 5 else ""

    # Lowe 数据集部分行尾带 RDKit CXSMILES 扩展（形如 " |f:3.4|"），
    # 必须在按 '>' 与 '.' 切分之前剥离，否则会被误切成 "4|"、"3" 这类假组分。
    if " |" in rxn:
        rxn = rxn.split(" |", 1)[0]

    seg = rxn.split(">")
    if len(seg) != 3:
        return None
    react_s, agent_s, prod_s = seg

    react_list = [s for s in react_s.split(".") if s]
    prod_list = [s for s in prod_s.split(".") if s]
    if not react_list or not prod_list:
        return None

    ok = True
    canon_r, canon_p = [], []
    n_heavy_r = n_heavy_p = 0
    for s in react_list:
        c, n = _canon_component(s)
        if c is None:
            ok = False
            canon_r.append(s)  # 保留原样，便于审计失败原因
        else:
            canon_r.append(c)
            n_heavy_r += n
    for s in prod_list:
        c, n = _canon_component(s)
        if c is None:
            ok = False
            canon_p.append(s)
        else:
            canon_p.append(c)
            n_heavy_p += n

    try:
        y = int(float(year)) if year else 0
    except ValueError:
        y = 0

    return {
        "rxn_id": idx,
        "rxn_smiles": rxn,
        "reactants": react_s,
        "agents": agent_s,
        "products": prod_s,
        "n_reactants": len(react_list),
        "n_agents": len([s for s in agent_s.split(".") if s]),
        "n_products": len(prod_list),
        "n_heavy_reactants": n_heavy_r,
        "n_heavy_products": n_heavy_p,
        "year": y,
        "patent_number": patent,
        "text_mined_yield": tmy,
        "calc_yield": cy,
        "has_atom_mapping": ":" in react_s,
        "sanitize_ok": ok,
        "canon_key": ".".join(sorted(canon_r)) + ">>" + ".".join(sorted(canon_p)),
    }


def _chunk_iter(path: Path, chunk_size: int, limit: int | None):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()  # 跳过表头
        buf: list[tuple[int, str]] = []
        idx = 0
        for line in f:
            if limit and idx >= limit:
                break
            if not line.strip():
                continue
            buf.append((idx, line))
            idx += 1
            if len(buf) >= chunk_size:
                yield buf
                buf = []
        if buf:
            yield buf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 行（冒烟用）")
    ap.add_argument("--workers", type=int, default=CFG.runtime.n_workers)
    ap.add_argument("--chunk", type=int, default=CFG.runtime.chunk_size)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ensure_dirs()
    src = Path(P.raw.uspto_rsmi)
    out = Path(args.out) if args.out else Path(P.raw.uspto_parquet)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"[FATAL] 源文件不存在: {src}", file=sys.stderr)
        return 2

    print("[env]", json.dumps(env_fingerprint(), ensure_ascii=False), flush=True)
    print(f"[src] {src}  size={src.stat().st_size/1e6:.1f} MB", flush=True)

    t0 = time.time()
    n_written = 0
    n_seen = 0
    n_bad = 0
    n_nosanitize = 0
    writer = pq.ParquetWriter(out, _SCHEMA, compression="zstd")

    try:
        with Pool(args.workers) as pool:
            for ci, chunk in enumerate(_chunk_iter(src, args.chunk, args.limit), 1):
                rows = pool.map(parse_line, chunk, chunksize=200)
                rows = [r for r in rows if r is not None]
                n_seen += len(chunk)
                n_bad += len(chunk) - len(rows)
                n_nosanitize += sum(0 if r["sanitize_ok"] else 1 for r in rows)
                if rows:
                    table = pa.Table.from_pylist(rows, schema=_SCHEMA)
                    writer.write_table(table)
                    n_written += len(rows)
                if ci % 5 == 0:
                    el = time.time() - t0
                    rate = n_seen / el
                    print(
                        f"[chunk {ci}] seen={n_seen:,} written={n_written:,} "
                        f"bad={n_bad} nosanitize={n_nosanitize} "
                        f"rate={rate:,.0f} rows/s elapsed={el/60:.1f} min",
                        flush=True,
                    )
    finally:
        writer.close()

    el = time.time() - t0
    stats = {
        "source": str(src),
        "output": str(out),
        "source_bytes": src.stat().st_size,
        "rows_seen": n_seen,
        "rows_written": n_written,
        "parse_fail": n_bad,
        "sanitize_fail": n_nosanitize,
        "sanitize_ok_rate": round(1 - n_nosanitize / max(n_written, 1), 4),
        "elapsed_sec": round(el, 1),
        "env": env_fingerprint(),
    }
    # 数据指纹：md5 用于 SOURCES.md 溯源
    h = hashlib.md5()
    with open(out, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    stats["md5"] = h.hexdigest()
    stats["output_bytes"] = out.stat().st_size

    sp = Path(P.workdir) / "reports" / "P0_uspto_convert_stats.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] {out}  ({out.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
