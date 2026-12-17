"""U2：学习型 tokenizer 基线 `bpe`（同一 RCU 子图 SMILES 上训练的 BPE）。

为什么需要：审稿人必问“为什么不用 BPE/SentencePiece 这类学习型分词器？”
本脚本在**与 char/atom/frag/rcu/attr 完全相同的对象**（RCU 子图 SMILES）+ 相同训练集（161,755 条
纯 has_lg，去 [MOL:] 行）上训练 BPE（merges=4,000 量级），并沿用 g4c 同一套预算规则：
中心 token top-4,000、LG 共享（频次≥2）、max_out 取 p99。

产出：
  data/processed/g4/bpe/{train,val,test}.parquet   原始 BPE 序列（列 idx, prod, seq）
  data/processed/g4/bpe/tokenizer.json
  data/processed/g4c/bpe/{train,val,test}.parquet + vocab.json（g4c 格式，可直接交给 train.py）
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent.parent
SPECIAL = ["<pad>", "<sos>", "<eos>", "<sep>", "<unk_rcu>", "<unk_mol>", "<unk_lg>"]
MERGES = 4000
CENTER_K = 4000
LG_MIN = 2


def parse_centers(seq: str):
    """把 char 变体的 seq 解析成 [(center_smiles, lg_token), ...]（已去 MOL 行）。"""
    out = []
    for seg in seq.split("<sep>"):
        toks = seg.split()
        lg = [t for t in toks if t.startswith("[LG:")]
        if not lg:
            continue
        cen = [t for t in toks if not t.startswith("[LG:")]
        out.append(("".join(cen), lg[0]))
    return out


def main() -> None:
    src = ROOT / "synthon_token/data/processed/g4/char"
    out_raw = ROOT / "synthon_token/data/processed/g4/bpe"
    out_g4c = ROOT / "synthon_token/data/processed/g4c/bpe"
    out_raw.mkdir(parents=True, exist_ok=True)
    out_g4c.mkdir(parents=True, exist_ok=True)

    parts = {}
    for sp in ("train", "val", "test"):
        d = pd.read_parquet(src / f"{sp}.parquet")
        d = d[~d.seq.str.contains(r"\[MOL:", regex=True)].reset_index(drop=True)
        parts[sp] = d
    print({k: len(v) for k, v in parts.items()}, flush=True)

    # 训练 BPE（只用 train 中心 SMILES）
    corpus = []
    for s in parts["train"].seq.tolist():
        for smi, _ in parse_centers(s):
            corpus.append(smi)
    alphabet = sorted(set("".join(corpus)))
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tr = trainers.BpeTrainer(
        vocab_size=len(alphabet) + MERGES + 6, min_frequency=2,
        initial_alphabet=alphabet,
        special_tokens=["<pad>", "<unk>", "<sos>", "<eos>", "<sep>"],
        show_progress=False)
    tok.train_from_iterator(corpus, trainer=tr)
    tok.save(str(out_raw / "tokenizer.json"))
    print(f"[bpe] corpus {len(corpus):,} alphabet {len(alphabet)} vocab {tok.get_vocab_size()}", flush=True)

    def encode_row(seq: str) -> str:
        toks = []
        for i, (smi, lg) in enumerate(parse_centers(seq)):
            if i:
                toks.append("<sep>")
            toks += tok.encode(smi).tokens + [lg]
        return " ".join(toks)

    bpe_parts = {}
    for sp, d in parts.items():
        seqs = [encode_row(s) for s in d.seq.tolist()]
        nd = pd.DataFrame({"idx": d["idx"].values, "prod": d["prod"].values, "seq": seqs})
        bpe_parts[sp] = nd
        print(f"[encode] {sp} n {len(nd):,} mean_len {nd.seq.str.split().str.len().mean():.2f}", flush=True)

    # g4c 预算：top-K 中心 token + LG 共享
    trd = bpe_parts["train"]
    c_cnt, lg_cnt = Counter(), Counter()
    for s in trd.seq:
        for t in s.split():
            if t.startswith("[LG:"):
                lg_cnt[t] += 1
            elif t not in SPECIAL and t != "<sep>":
                c_cnt[t] += 1
    center = [t for t, _ in c_cnt.most_common(CENTER_K)]
    lg_tok = [t for t, c in lg_cnt.most_common() if c >= LG_MIN]
    out_tokens = SPECIAL + center + lg_tok
    vset = set(out_tokens)

    for sp, nd in bpe_parts.items():
        nd.to_parquet(out_g4c / f"{sp}.parquet", index=False)

    def cov(d: pd.DataFrame) -> dict:
        tok_in = tok_all = seq_ok = 0
        for s in d.seq:
            ok = True
            for t in s.split():
                tok_all += 1
                if t in vset:
                    tok_in += 1
                else:
                    ok = False
            seq_ok += int(ok)
        return {"tok_cov": round(tok_in / max(1, tok_all), 4),
                "seq_cov": round(seq_ok / max(1, len(d)), 4)}

    # 输入字符表与 rcu 完全一致（同一批 prod）
    rcu_vocab = json.loads((ROOT / "synthon_token/data/processed/g4c/rcu/vocab.json").read_text(encoding="utf-8"))
    in_chars = rcu_vocab["input_chars"]
    lens = trd.seq.str.split().str.len()
    meta = {
        "variant": "bpe",
        "input_chars": in_chars,
        "output_tokens": out_tokens,
        "sep": "<sep>",
        "meta": {
            "n_train": int(len(trd)),
            "n_val": int(len(bpe_parts["val"])),
            "n_test": int(len(bpe_parts["test"])),
            "n_out_tokens": len(out_tokens),
            "n_center_vocab": len(center),
            "n_lg_vocab": len(lg_tok),
            "center_unique_train": int(len(c_cnt)),
            "center_instances_train": int(sum(c_cnt.values())),
            "seq_len_mean": round(float(lens.mean()), 2),
            "seq_len_p95": int(lens.quantile(0.95)),
            "seq_len_p99": int(lens.quantile(0.99)),
            "seq_len_max": int(lens.max()),
            "coverage": {sp: cov(bpe_parts[sp]) for sp in ("train", "val", "test")},
            "bpe": {"merges": MERGES, "vocab": int(tok.get_vocab_size()), "alphabet": len(alphabet)},
        },
    }
    (out_g4c / "vocab.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    m = meta["meta"]
    print(json.dumps({k: m[k] for k in ("n_train", "n_out_tokens", "seq_len_mean", "seq_len_p95",
                                        "seq_len_p99", "coverage")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
