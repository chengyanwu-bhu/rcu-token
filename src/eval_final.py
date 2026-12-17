"""最终干净评测：在 test 划分上评 best.pt（test 从未参与 best 选择）。

修正 `train.py::evaluate` 里 tok_acc 的口径问题：
原实现把 pred / tgt 的原始张量逐位比较，短序列在 EOS 后被 PAD(0) 填充而长序列
继续生成垃圾 token → 错配被计入分母 → tok_acc 被系统性压低
（实测出现 tok_acc 0.346 < exact 0.392 的矛盾）。
这里改为**按 EOS/PAD 截断后对参考 token 计分**：
  tok_acc = Σ 对齐且相同的预测 token / Σ 参考序列长度（pred 短于参考时缺位计错）
  reuse   = 预测 token 中非 <unk_rcu> 比例（截断后）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import synthon_token.src.train as T   # noqa: E402


def strip_ids(ids, eos):
    out = []
    for x in ids:
        if x in (0, eos):
            break
        out.append(x)
    return out


@torch.no_grad()
def evaluate_clean(model, loader, out_itos, device, max_new):
    model.eval()
    eos = out_itos.index(T.EOS)
    unk = out_itos.index("<unk_rcu>")
    n_exact = n_seq = 0
    matched = ref_len = 0
    nonunk = pred_len = 0
    pred_lens = []
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        ys = torch.full((src.size(0), 1), out_itos.index(T.BOS), dtype=torch.long, device=device)
        for _ in range(max_new):
            logits = model(src, ys)[:, -1]
            nxt = logits.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == eos).all():
                break
        pred = ys[:, 1:]
        t = tgt[:, 1:]
        for i in range(pred.size(0)):
            pi = strip_ids(pred[i].tolist(), eos)
            ti = strip_ids(t[i].tolist(), eos)
            n_seq += 1
            n_exact += int(pi == ti)
            ref_len += len(ti)
            matched += sum(1 for a, b in zip(pi, ti) if a == b)
            pred_len += len(pi)
            nonunk += sum(1 for x in pi if x != unk)
            pred_lens.append(len(pi))
    return {
        "n": n_seq,
        "exact": round(n_exact / max(1, n_seq), 4),
        "tok_acc": round(matched / max(1, ref_len), 4),
        "reuse": round(nonunk / max(1, pred_len), 4),
        "pred_len_mean": round(sum(pred_lens) / max(1, len(pred_lens)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="变体数据目录（含 vocab.json 与 test.parquet）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=0, help="0 = 全量该 split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = Path(a.data)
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

    df = pd.read_parquet(d / f"{a.split}.parquet")
    if a.n and len(df) > a.n:
        df = df.sample(n=a.n, random_state=a.seed).reset_index(drop=True)
    ds = T.PairDataset(df, in_stoi, out_stoi, max_out=mo)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=T.collate)
    met = evaluate_clean(model, dl, out_itos, dev, max_new=mo + 2)
    res = {"data": str(d), "ckpt": str(a.ckpt), "split": a.split, **met}
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
