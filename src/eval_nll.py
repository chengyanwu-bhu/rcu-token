"""U1：G4 的 likelihood / 信息量分析（长度混淆控制）。

动机：exact match 天然偏向短目标序列（rcu 2.62 token vs atom 14.4 token）。
若 RCU 的“更可学”只是“目标更短”，那么每个 token 上它并不更优；
若 RCU 在每个 token 上也更好（更低的 NLL/token、更高的每 token 正确率），
则优势不只是长度 artifact。本脚本在 test 划分上计算：

  - nll_nats / seq, bits / seq = sum CE over 参考 token（含 EOS，不含 PAD）
  - nll_nats / token, bits / token
  - unigram baseline: bits/token under train 上的 token 频率（先验）
  - excess_bits / token = bits/token(模型) − bits/token(训练集 unigram)
  - 按参考长度分层的 exact（L=1,2,3,...）
  - teacher-forced 每 token 正确率（不受贪心漂移影响）

用法：
  python -m synthon_token.src.eval_nll --data synthon_token/data/processed/g4c/rcu \
      --ckpt runs/g4_remote/g4/main/rcu/seed42/ckpt/best.pt --split test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import synthon_token.src.train as T  # noqa: E402


def strip_ids(ids, eos):
    out = []
    for x in ids:
        if x in (0, eos):
            break
        out.append(x)
    return out


@torch.no_grad()
def nll_metrics(model, loader, out_itos, unigram_logp, decode=True, device="cpu"):
    model.eval()
    eos = out_itos.index(T.EOS)
    crit = nn.CrossEntropyLoss(reduction="none", ignore_index=0)
    n = 0
    sum_nll = 0.0
    sum_tok = 0
    sum_uni = 0.0
    tok_ok = tok_tot = 0
    exact_len = defaultdict(lambda: [0, 0])   # L -> [exact, total]
    nonunk = pred_tot = 0
    seq_lens = []
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        ce = crit(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).reshape(tgt.size(0), -1)
        mask = tgt[:, 1:].ne(0)
        per_seq = (ce * mask).sum(1)
        sum_nll += per_seq.sum().item()
        sum_tok += int(mask.sum().item())
        pred = logits.argmax(-1)
        tok_ok += int((pred.eq(tgt[:, 1:]) & mask).sum().item())
        tok_tot += int(mask.sum().item())
        # unigram prior NLL（逐 token）
        for i in range(tgt.size(0)):
            toks = tgt[i, 1:][mask[i]].tolist()
            sum_uni += sum(-unigram_logp.get(t, unigram_logp["__other__"]) for t in toks)
        if not decode:
            for i in range(tgt.size(0)):
                ti = strip_ids(tgt[i, 1:].tolist(), eos)
                L = len(ti)
                exact_len[L][1] += 1
                seq_lens.append(L)
            n += tgt.size(0)
            continue
        # 贪心解码（与 eval_final 同口径）
        ys = torch.full((src.size(0), 1), out_itos.index(T.BOS), dtype=torch.long, device=device)
        for _ in range(tgt.size(1) + 2):
            lg = model(src, ys)[:, -1]
            nxt = lg.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == eos).all():
                break
        pr = ys[:, 1:]
        t = tgt[:, 1:]
        for i in range(pr.size(0)):
            pi = strip_ids(pr[i].tolist(), eos)
            ti = strip_ids(t[i].tolist(), eos)
            L = len(ti)
            n += 1
            exact_len[L][1] += 1
            exact_len[L][0] += int(pi == ti)
            pred_tot += len(pi)
            nonunk += sum(1 for x in pi if x != out_itos.index("<unk_rcu>"))
            seq_lens.append(L)
    tot_exact = sum(v[0] for v in exact_len.values())
    if not decode:
        for v in exact_len.values():
            v[0] = -1
    return {
        "n": n,
        "nll_nats_per_seq": round(sum_nll / n, 4),
        "bits_per_seq": round(sum_nll / n / math.log(2), 4),
        "nll_nats_per_token": round(sum_nll / max(1, sum_tok), 4),
        "bits_per_token": round(sum_nll / max(1, sum_tok) / math.log(2), 4),
        "uni_bits_per_token": round(sum_uni / max(1, sum_tok) / math.log(2), 4),
        "excess_bits_per_token": round((sum_nll - sum_uni) / max(1, sum_tok) / math.log(2), 4),
        "mean_ref_len": round(sum(seq_lens) / n, 3),
        "teacher_tok_acc": round(tok_ok / max(1, tok_tot), 4),
        "greedy_exact": (round(tot_exact / n, 4) if decode else None),
        "reuse": round(nonunk / max(1, pred_tot), 4),
        "exact_by_len": {str(k): {"exact": (round(v[0] / v[1], 4) if decode else None), "n": v[1]}
                         for k, v in sorted(exact_len.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    d = Path(a.data)
    if not d.is_absolute():
        d = ROOT / d
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    in_itos, out_itos = vocab["input_chars"], vocab["output_tokens"]
    in_stoi = {t: i for i, t in enumerate(in_itos)}
    out_stoi = {t: i for i, t in enumerate(out_itos)}
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = st.get("args", {})
    mo = args.get("max_out", 40)
    model = T.Seq2Seq(len(in_itos), len(out_itos), d=args.get("d", 256),
                      enc=args.get("layers", 3), dec=args.get("layers", 3))
    model.load_state_dict(st["model"])
    dev = torch.device(a.device)
    model = model.to(dev)
    model.eval()

    tr = pd.read_parquet(d / "train.parquet", columns=["seq"])
    eos_id = out_itos.index(T.EOS)
    cnt = Counter()
    for sq in tr.seq.tolist():
        for t in T.seq_to_tokens(sq):
            cnt[out_stoi.get(t, out_stoi["<unk_rcu>"])] += 1
        cnt[eos_id] += 1
    total = sum(cnt.values())
    unigram_logp = {t: math.log(c / total) for t, c in cnt.items()}
    unigram_logp["__other__"] = math.log(1e-9)
    del tr

    df = pd.read_parquet(d / f"{a.split}.parquet")
    if a.n and len(df) > a.n:
        df = df.sample(n=a.n, random_state=0).reset_index(drop=True)
    ds = T.PairDataset(df, in_stoi, out_stoi, max_out=mo)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=T.collate)
    res = nll_metrics(model, dl, out_itos, unigram_logp, decode=not a.skip_decode, device=dev)
    res.update({"ckpt": str(a.ckpt), "data": str(d), "split": a.split})
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
