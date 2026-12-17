"""打包 Kaggle 训练数据：产物 SMILES（字符级）→ 反应中心序列。

三条硬约束（都来自前期教训）：
1. **产物必须清原子映射号**，否则同一分子因编号不同被当成不同输入；
2. **输出词表只能用 train split 建**（R9），否则 OOV 率被系统性低估；
3. 低频 token 折叠为「类型化 unk」（`<unk_rcu>` / `<unk_mol>`），保留"这是哪一类"的信息，
   而不是一律 `<unk>` —— 这样评测里的"复用率"才有意义。

产出（可直接作为 Kaggle Dataset 上传）：
    kaggle_data/train.parquet  val.parquet  test.parquet  vocab.json  README.txt
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT))
from synthon_token.src.seqio import SEP, seq_to_tokens, token_kind   # noqa: E402

PAD, BOS, EOS = "<pad>", "<sos>", "<eos>"
UNK_RCU, UNK_MOL, UNK_LG, UNK_CHAR = "<unk_rcu>", "<unk_mol>", "<unk_lg>", "<unk>"


def clean_product(smi: str) -> str | None:
    """产物 → 去映射号的标准 SMILES（多组分按字典序拼接，保证可复现）。"""
    if not isinstance(smi, str) or not smi:
        return None
    parts = []
    for s in smi.split("."):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        parts.append(Chem.MolToSmiles(m))
    if not parts:
        return None
    return ".".join(sorted(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(ROOT / "synthon_token/data/processed/splits_v2.parquet"))
    ap.add_argument("--meta", default=str(ROOT / "synthon_token/data/processed/uspto_unique.parquet"))
    ap.add_argument("--out", default=str(ROOT / "synthon_token/deliver/kaggle_data"))
    ap.add_argument("--rcu-min", type=int, default=3, help="RCU token 的最低训练频次")
    ap.add_argument("--mol-min", type=int, default=5, help="MOL 骨架的最低训练频次")
    ap.add_argument("--lg-min", type=int, default=2, help="LG token 的最低训练频次")
    a = ap.parse_args()

    sp = pd.read_parquet(a.splits)
    meta = pd.read_parquet(a.meta, columns=["rxn_id", "products"])
    d = sp.merge(meta, left_on="idx", right_on="rxn_id", how="left")
    print(f"[input] {len(d):,} 行", flush=True)

    d["prod"] = [clean_product(x) for x in d["products"]]
    before = len(d)
    d = d[d["prod"].notna()].copy()
    print(f"[clean] 产物可解析 {len(d):,}（丢弃 {before - len(d):,}）", flush=True)

    tr = d[d.split_random == "train"]
    print(f"[train] {len(tr):,}", flush=True)

    # ---- 输出词表：只用 train 建 ----
    cnt = Counter()
    for s in tr["seq"]:
        cnt.update(seq_to_tokens(s))
    keep = []
    for t, n in cnt.items():
        k = token_kind(t)
        thr = {"rcu": a.rcu_min, "mol": a.mol_min, "lg": a.lg_min}.get(k, 1)
        if n >= thr:
            keep.append(t)
    rcu_n = sum(1 for t in keep if t.startswith("[RCU:"))
    mol_n = sum(1 for t in keep if t.startswith("[MOL:"))
    lg_n = sum(1 for t in keep if t.startswith("[LG:"))
    print(f"[vocab] 保留 RCU {rcu_n:,} / MOL {mol_n:,} / LG {lg_n:,}", flush=True)

    out_tokens = [PAD, BOS, EOS, SEP, UNK_RCU, UNK_MOL, UNK_LG] + sorted(keep)

    # ---- 输入字符表：只用 train 建 ----
    chars = Counter()
    for p in tr["prod"]:
        chars.update(p)
    in_chars = [PAD, UNK_CHAR] + sorted(chars)
    print(f"[vocab] 输入字符 {len(in_chars)}", flush=True)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps({
        "input_chars": in_chars,
        "output_tokens": out_tokens,
        "sep": SEP,
        "meta": {"n_train": int(len(tr)), "rcu_min": a.rcu_min,
                 "mol_min": a.mol_min, "lg_min": a.lg_min,
                 "n_rcu": rcu_n, "n_mol": mol_n, "n_lg": lg_n},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    cols = ["idx", "prod", "seq", "n_center", "n_tok", "canon_key", "scaffold", "year"]
    for name in ("train", "val", "test"):
        sub = d[d.split_random == name][cols]
        sub.to_parquet(out_dir / f"{name}.parquet", index=False)
        print(f"  {name}: {len(sub):,}", flush=True)

    (out_dir / "README.txt").write_text(
        "RCU retrosynthesis dataset\n"
        "==========================\n"
        "每条样本：产物 SMILES（已去原子映射号） → 反应中心序列\n\n"
        "seq 用 '<sep>' 分隔多个反应中心，每个中心形如\n"
        "  [RCU:<token>][LG:<token>]   或   [MOL:<骨架>][LG:none]\n\n"
        "划分：splits_v2 的 split_random（按 canon_key 分组，跨集重叠 = 0）\n"
        "词表：vocab.json，仅用 train 构建（R9）\n",
        encoding="utf-8")

    tot = sum((out_dir / f).stat().st_size for f in ("train.parquet", "val.parquet", "test.parquet"))
    print(f"[out] {out_dir} | parquet 合计 {tot/1e6:.1f} MB")


if __name__ == "__main__":
    main()
