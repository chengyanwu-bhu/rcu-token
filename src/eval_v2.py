"""评测 v2：加载 best.pt，在 test 上按反应型分层统计，并查"是否被平凡序列主导"。

为什么必须分层：
  `exact` 是整条序列完全匹配，短序列（`[MOL:c1ccccc1][LG:none]`）天然容易对，
  高频平凡样本会把总体 exact 抬高。分层看 T1..T4b 才看得出模型到底学到了什么。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT))
from synthon_token.src.train import Seq2Seq, BOS, EOS     # noqa: E402
from synthon_token.src.seqio import seq_to_tokens          # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "synthon_token/deliver/out_train2/ckpt/best.pt"))
    ap.add_argument("--test", default=str(ROOT / "synthon_token/deliver/kaggle_data/test.parquet"))
    ap.add_argument("--reactype", default=str(ROOT / "synthon_token/data/processed/reactype_v2.parquet"))
    ap.add_argument("--per-type", type=int, default=150)
    ap.add_argument("--out", default=str(ROOT / "synthon_token/reports/P4_eval_v2.json"))
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()

    dev = torch.device("cpu")
    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    vocab = st["vocab"]
    in_itos, out_itos = vocab["input_chars"], vocab["output_tokens"]
    in_stoi = {t: i for i, t in enumerate(in_itos)}
    out_stoi = {t: i for i, t in enumerate(out_itos)}
    args = st.get("args") or {}
    model = Seq2Seq(len(in_itos), len(out_itos), d=args.get("d", 256),
                    enc=args.get("layers", 3), dec=args.get("layers", 3))
    model.load_state_dict(st["model"])
    model.eval()
    new_tok_model = Seq2Seq(len(in_itos), len(out_itos), d=args.get("d", 256),
                            enc=args.get("layers", 3), dec=args.get("layers", 3))
    new_tok_model.load_state_dict(st["model"]); new_tok_model.eval()
    model = new_tok_model

    te = pd.read_parquet(a.test)
    rt = pd.read_parquet(a.reactype, columns=["idx", "reactype"])
    te = te.merge(rt, on="idx", how="left")
    te["reactype"] = te["reactype"].fillna("UNK")

    pick = []
    for t, g in te.groupby("reactype"):
        pick.append(g.head(a.per_type) if len(g) <= a.per_type else g.sample(a.per_type, random_state=0))
    d = pd.concat(pick).reset_index(drop=True)
    print(f"[eval] {len(d):,} 条（每型最多 {a.per_type}）| 型: {d.reactype.value_counts().to_dict()}", flush=True)

    def enc_prod(p):
        return [in_stoi.get(c, in_stoi["<unk>"]) for c in p][:220]

    srcs = [enc_prod(p) for p in d["prod"]]
    tgt_ids = [[out_stoi.get(t, out_stoi["<unk_rcu>"]) for t in seq_to_tokens(s)][:40]
               for s in d["seq"]]
    bos, eos, unk = out_stoi[BOS], out_stoi[EOS], out_stoi["<unk_rcu>"]

    preds: list[list[int]] = []
    for i in range(0, len(d), a.bs):
        batch = srcs[i:i + a.bs]
        src = torch.full((len(batch), max(map(len, batch))), 0, dtype=torch.long)
        for j, s in enumerate(batch):
            src[j, :len(s)] = torch.tensor(s)
        ys = torch.full((len(batch), 1), bos, dtype=torch.long)
        for _ in range(34):
            nxt = model(src, ys)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == eos).all():
                break
        preds += [r[1:].tolist() for r in ys]
        if (i // a.bs) % 4 == 0:
            print(f"  decoded {i + len(batch):>5}/{len(d)}", flush=True)

    def to_seq(ids: list[int]) -> list[str]:
        out = []
        for t in ids:
            if t in (eos, 0):
                break
            out.append(out_itos[t])
        return out

    rows = []
    for k, (pid, tid) in enumerate(zip(preds, tgt_ids)):
        ps, ts = to_seq(pid), [out_itos[t] for t in tid]
        n = min(len(ps), len(ts))
        tok_ok = sum(1 for x, y in zip(ps[:n], ts[:n]) if x == y)
        rows.append({
            "idx": int(d["idx"].iloc[k]), "reactype": d["reactype"].iloc[k],
            "pred": "".join(ps), "gold": "".join(ts),
            "exact": int(ps == ts), "tok_acc": tok_ok / max(1, max(len(ps), len(ts))),
            "len_pred": len(ps), "len_gold": len(ts),
            "nonunk": sum(1 for x in ps if x != "<unk_rcu>") / max(1, len(ps)),
        })
    r = pd.DataFrame(rows)

    def summ(g):
        return {"n": int(len(g)), "exact": round(float(g.exact.mean()), 4),
                "tok_acc": round(float(g.tok_acc.mean()), 4),
                "reuse": round(float(g.nonunk.mean()), 4)}

    rep = {"overall": summ(r),
           "by_type": {k: summ(g) for k, g in r.groupby("reactype")},
           "pred_top10": Counter(r.pred).most_common(10),
           "gold_top10": Counter(r.gold).most_common(10),
           "exact_by_len": {int(k): round(float(g.exact.mean()), 4)
                            for k, g in r.groupby("len_gold")},
           "len_pred_mean": round(float(r.len_pred.mean()), 2),
           "len_gold_mean": round(float(r.len_gold.mean()), 2)}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[overall]", rep["overall"])
    print("[by_type]")
    for k, v in rep["by_type"].items():
        print(f"  {k:18s} n={v['n']:>3} exact={v['exact']:.3f} tok_acc={v['tok_acc']:.3f} reuse={v['reuse']:.3f}")
    print("[pred top5]", [(x[0][:60], x[1]) for x in rep["pred_top10"][:5]])
    print("[gold top5]", [(x[0][:60], x[1]) for x in rep["gold_top10"][:5]])
    print("[exact by len]", rep["exact_by_len"])
    r.to_parquet(ROOT / "synthon_token/reports/P4_eval_v2_rows.parquet", index=False)


if __name__ == "__main__":
    main()
