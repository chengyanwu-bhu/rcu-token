"""反应级序列化：产物 → 「反应中心序列」。

为什么需要单独的配对逻辑：
`extract_mapped()` 里 `small_transfer` 只写了 lgs、没写 synthons，导致两个字段长度不一致。
因此序列化时**按 roles 逐组分重放**，而不是按位置 zip：

    roles = reagent | small_transfer | has_lg | no_lg | reagent
    has_lg         → 消耗一个 synthon + 一个 lg（配对）
    small_transfer → 只消耗一个 lg（小基团转移，无 RCU）
    no_lg          → 只消耗一个 synthon（整体保留，LG 为空）

输出每条反应：
    seq      = "[RCU:...][LG:...] <sep> [RCU:...][LG:...]"
    rcu_seq  = 仅 RCU token（用于复用率指标）
    n_center = 反应中心数
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT))
from synthon_token.src.rcu import rcu_of                    # noqa: E402
from synthon_token.src.tokenizer import encode_synthon      # noqa: E402

SEP = "<sep>"


def lg_token(lg_smi: str) -> str:
    """离去基团 token：元素计数 + 重原子数（不枚举结构，避免又长出长尾词表）。"""
    if not lg_smi:
        return "[LG:none]"
    elems: Counter = Counter()
    heavy = 0
    for f in str(lg_smi).split("."):
        if not f:
            continue
        m = Chem.MolFromSmiles(f)
        if m is None:
            return "[LG:?]"
        for a in m.GetAtoms():
            if a.GetAtomicNum() == 0:
                continue
            heavy += 1
            if a.GetAtomicNum() != 6:
                elems[a.GetSymbol()] += 1
    if heavy == 0:
        return "[LG:?]"
    body = "".join(f"{k}{v}" for k, v in sorted(elems.items())) or "C"
    # 重原子数必须分档：用精确值会让词表涨到 2.4 万（每个片段大小都是一个新类型）
    bucket = ("XS" if heavy <= 1 else "S" if heavy <= 3 else
              "M" if heavy <= 8 else "L" if heavy <= 20 else "XL")
    return f"[LG:{body}-{bucket}]"


def _rcu(smi: str) -> str:
    try:
        t, _sub, _info = rcu_of(smi)
    except Exception:
        return "[RCU:?]"
    if not t:
        return "[RCU:?]"
    return f"[RCU:{t.strip('[]')}]" if t.startswith("[") else f"[RCU:{t}]"


def build_one(args) -> dict | None:
    idx, synthons, lgs, roles = args
    syn = [x for x in str(synthons).split(".") if x]
    lg = [x for x in str(lgs).split(".") if x]
    rl = [x for x in str(roles).split("|") if x]

    si = li = 0
    parts, rcus = [], []
    for role in rl:
        if role == "has_lg":
            if si >= len(syn) or li >= len(lg):
                break
            t = _rcu(syn[si]); si += 1
            g = lg_token(lg[li]); li += 1
            parts.append(t + g)
            rcus.append(t)
        elif role == "small_transfer":
            if li >= len(lg):
                break
            li += 1                        # 小基团转移：有 LG 无 RCU
        elif role == "no_lg":
            if si >= len(syn):
                break
            # 整分子路径（该底物全部原子进入产物）：用 Murcko 骨架编码，
            # 不能走 rcu_of（无连接点 → 无中心原子 → token 为空）
            _m = Chem.MolFromSmiles(syn[si])
            if _m is not None:
                for _a in _m.GetAtoms():
                    _a.SetAtomMapNum(0)      # 映射号会让同一骨架被当成不同 token
            enc = encode_synthon(Chem.MolToSmiles(_m)) if _m is not None else None
            si += 1
            if not enc:
                continue
            t = f"[MOL:{enc['SCAF']}]"
            parts.append(t + "[LG:none]")
            rcus.append(t)
    if not parts:
        return None
    return {
        "idx": int(idx),
        "seq": SEP.join(parts),
        "rcu_seq": SEP.join(rcus),
        "n_center": len(parts),
        "n_tok": sum(1 for _ in parts) * 2 + (len(parts) - 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "synthon_token/data/interim/synthons_mapped_v2.parquet"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/data/processed/seq_v2.parquet"))
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", default=str(ROOT / "synthon_token/reports/P3_serialize.json"))
    a = ap.parse_args()

    d = pd.read_parquet(a.src, columns=["idx", "ok", "confidence", "synthons", "lgs", "roles"])
    d = d[d.ok == True]                                          # noqa: E712
    d["confidence"] = pd.to_numeric(d["confidence"], errors="coerce")
    d = d[d.confidence >= a.min_conf]
    print(f"[input] {len(d):,} 条高置信反应", flush=True)

    gen = ((r.idx, r.synthons, r.lgs, r.roles) for r in d.itertuples())
    with Pool(a.workers) as pool:
        rows = [x for x in pool.imap(build_one, gen, chunksize=512) if x]

    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)

    tok = Counter()
    for s in out["seq"]:
        tok.update(t for t in str(s).split(SEP))
    rep = {
        "n_reactions": int(len(out)),
        "n_center_dist": out["n_center"].value_counts().sort_index().to_dict(),
        "seq_token_len_mean": round(float(out["n_tok"].mean()), 3),
        "seq_token_len_p95": float(out["n_tok"].quantile(0.95)),
        "unique_seq_tokens": int(len(tok)),
        "top_seq_tokens": [{"t": t, "n": n} for t, n in tok.most_common(10)],
        "rcu_vocab": int(len({t for s in out["rcu_seq"] for t in str(s).split(SEP) if t})),
        "lv_token_vocab": int(len({t for s in out["seq"] for t in str(s).split(SEP) if "LG" in t})),
    }
    Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[out] {out.shape[0]:,} 行 -> {a.out}")
    print(f"[center] {rep['n_center_dist']}")
    print(f"[len] mean {rep['seq_token_len_mean']} tok / p95 {rep['seq_token_len_p95']:.0f}")
    print(f"[vocab] RCU {rep['rcu_vocab']:,} | LG {rep['lv_token_vocab']:,} | unique pair-token {rep['unique_seq_tokens']:,}")
    print("[top]", [x["t"] for x in rep["top_seq_tokens"][:6]])


if __name__ == "__main__":
    main()
