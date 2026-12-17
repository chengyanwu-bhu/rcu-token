"""OOD 评测：用 g4c_scaf（scaffold 划分）训练出的 best.pt，在 scaffold-test / time-test 上评测。

用法：
  python -m synthon_token.src.eval_ood --data synthon_token/data/processed/g4c_scaf/rcu \
      --ckpt synthon_token/runs/g4/ood/rcu/seed42/ckpt/best.pt --split test --n 4000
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="某变体的数据目录（含 vocab.json 与 *_test.parquet）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-out", type=int, default=0, help="0 则用 ckpt 里的 args.max_out")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = Path(a.data)
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    in_itos, out_itos = vocab["input_chars"], vocab["output_tokens"]
    in_stoi = {t: i for i, t in enumerate(in_itos)}
    out_stoi = {t: i for i, t in enumerate(out_itos)}

    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = st.get("args", {})
    mo = a.max_out or args.get("max_out", 40)
    model = T.Seq2Seq(len(in_itos), len(out_itos), d=args.get("d", 256),
                      enc=args.get("layers", 3), dec=args.get("layers", 3))
    model.load_state_dict(st["model"])
    dev = torch.device(a.device)
    model = model.to(dev)

    df = pd.read_parquet(d / f"{a.split}.parquet")
    if len(df) > a.n:
        df = df.sample(n=a.n, random_state=0).reset_index(drop=True)
    ds = T.PairDataset(df, in_stoi, out_stoi, max_out=mo)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=T.collate)
    met = T.evaluate(model, dl, out_itos, dev, max_new=mo + 2)
    res = {"data": str(d), "ckpt": str(a.ckpt), "split": a.split, "n": len(df), **met}
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
