"""产物 SMILES → 反应中心序列（Transformer seq2seq）。

设计要点（针对 Kaggle 免费额度）：
- 模型压到 ~12M 参数、序列极短（输出均值 3.8 token），单 epoch 在 T4 上约 8–15 分钟；
- 每 `--ckpt-every` 步落一次 checkpoint（含 optimizer / epoch / step / best），
  配合 `--resume` 可在 12 小时会话上限处断开续训；
- 评测三件套：整条序列 exact match、token 级 accuracy、**复用率**（输出里非 unk 的比例）。

用法（Kaggle notebook 内）：
    !python train.py --data /kaggle/input/rcu-reaction --out /kaggle/working --epochs 15
    !python train.py --data ... --resume            # 断点续训
    !python train.py --data ... --smoke             # 100 步冒烟
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, "/kaggle/working")
try:
    from synthon_token.src.seqio import seq_to_tokens
except Exception:                                    # Kaggle 上是扁平脚本
    import re as _re
    _TOK = _re.compile(r"\[(?:RCU|MOL|LG):[^\]]*\]")
    def seq_to_tokens(seq):                          # noqa: D103
        s = str(seq)
        if " " in s:
            return s.split()
        out = []
        for i, c in enumerate(s.split("<sep>")):
            if i:
                out.append("<sep>")
            out.extend(_TOK.findall(c))
        return out

PAD, BOS, EOS = "<pad>", "<sos>", "<eos>"
_EOS_ID = 2


class PairDataset(Dataset):
    """预编码为 id 列表。

    为什么不用 __getitem__ 里现算：433k 条逐样本做字符串处理，在 `workers=0` 时
    会变成纯 CPU 瓶颈（实测一个 epoch 26 分钟）。预编码只做一次，之后只搬 tensor。

    另一个必须的修正：目标侧要用 `seq_to_tokens()` 拆成**token**，
    直接迭代字符串会逐**字符**映射，全部落到 <unk_rcu> —— 这就是上一轮
    `exact 0.63` 但 `reuse 0.0015` 的真实原因（预测和目标都是"一串 unk"，碰巧对上）。
    """

    def __init__(self, df: pd.DataFrame, in_stoi: dict, out_stoi: dict,
                 max_in: int = 220, max_out: int = 40):
        self.in_stoi, self.out_stoi = in_stoi, out_stoi
        self.max_in, self.max_out = max_in, max_out
        self.in_unk = in_stoi.get("<unk>", 1)
        self.out_unk = out_stoi["<unk_rcu>"]
        self.bos, self.eos = out_stoi[BOS], out_stoi[EOS]
        self.data: list[tuple[list[int], list[int]]] = []
        for p, sq in zip(df["prod"].tolist(), df["seq"].tolist()):
            src = [in_stoi.get(c, self.in_unk) for c in p][: self.max_in]
            tgt = [out_stoi.get(t, self.out_unk) for t in seq_to_tokens(sq)][: self.max_out]
            self.data.append((src, [self.bos] + tgt + [self.eos]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        src, tgt = self.data[i]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate(batch):
    srcs, tgts = zip(*batch)
    src = nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=0)
    tgt = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=0)
    return src, tgt


class Seq2Seq(nn.Module):
    def __init__(self, n_in: int, n_out: int, d=256, heads=8, enc=3, dec=3, ff=1024, drop=0.1):
        super().__init__()
        self.src_emb = nn.Embedding(n_in, d, padding_idx=0)
        self.tgt_emb = nn.Embedding(n_out, d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        el = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)
        dl = nn.TransformerDecoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(el, enc)
        self.decoder = nn.TransformerDecoder(dl, dec)
        self.out = nn.Linear(d, n_out)

    def forward(self, src, tgt):
        bs, ls = src.shape
        lt = tgt.shape[1]
        sp = self.pos(torch.arange(ls, device=src.device)).unsqueeze(0)
        tp = self.pos(torch.arange(lt, device=tgt.device)).unsqueeze(0)
        smask = src.eq(0)
        mem = self.encoder(self.src_emb(src) + sp, src_key_padding_mask=smask)
        mask = nn.Transformer.generate_square_subsequent_mask(lt, device=tgt.device)
        h = self.decoder(self.tgt_emb(tgt) + tp, mem, tgt_mask=mask,
                         tgt_key_padding_mask=tgt.eq(0), memory_key_padding_mask=smask)
        return self.out(h)


def _strip(ids: list[int]) -> list[int]:
    out = []
    for x in ids:
        if x in (0, _EOS_ID):
            break
        out.append(x)
    return out


@torch.no_grad()
def evaluate(model, loader, out_itos, device, max_new=40):
    model.eval()
    exact = tok_ok = tok_tot = nonunk = out_tot = 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        ys = torch.full((src.size(0), 1), out_itos.index(BOS), dtype=torch.long, device=device)
        for _ in range(max_new):
            logits = model(src, ys)[:, -1]
            nxt = logits.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == out_itos.index(EOS)).all():
                break
        pred = ys[:, 1:]
        t = tgt[:, 1:]
        n = min(pred.size(1), t.size(1))
        pred, t = pred[:, :n], t[:, :n]
        same = pred.eq(t)
        tok_ok += same.sum().item()
        tok_tot += same.numel()
        nonunk += pred.ne(out_itos.index("<unk_rcu>")).sum().item()
        out_tot += pred.numel()
        for i in range(pred.size(0)):
            # 必须以"遇 EOS 或 PAD 即止"截断两侧。
            # 原来只 pop 尾部连续 EOS：batch 内较短的样本被 PAD(0) 填到最长，
            # 预测侧 EOS 后仍生成干扰 token → t 里那串 PAD 导致 pi != ti，
            # 结果 val exact 被系统性低估约一半（0.129 vs 实际 0.25）。
            pi = _strip(pred[i].tolist())
            ti = _strip(t[i].tolist())
            exact += int(pi == ti)
    return {"exact": exact / max(1, len(loader.dataset)),
            "tok_acc": tok_ok / max(1, tok_tot),
            "reuse": nonunk / max(1, out_tot)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input/rcu-reaction")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=12000, help="val 评测抽样条数（greedy 解码慢）")
    ap.add_argument("--max-hours", type=float, default=10.0,
                    help="超过则主动收尾保存（Kaggle 会话硬上限 12h）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="只跑 100 步")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时到步数即停（调试用）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-out", type=int, default=40, help="目标序列最大长度（按变体给）")
    ap.add_argument("--max-in", type=int, default=220)
    ap.add_argument("--subset", default="", help="只取该 parquet 里 idx 的训练子集（数据效率曲线用）")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    import numpy as _np
    _np.random.seed(a.seed)

    data = Path(a.data)
    out = Path(a.out)
    ck = out / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((data / "vocab.json").read_text(encoding="utf-8"))
    in_itos = vocab["input_chars"]
    out_itos = vocab["output_tokens"]
    in_stoi = {t: i for i, t in enumerate(in_itos)}
    out_stoi = {t: i for i, t in enumerate(out_itos)}
    print(f"[vocab] in {len(in_itos)} | out {len(out_itos)}", flush=True)

    tr = pd.read_parquet(data / "train.parquet")
    va = pd.read_parquet(data / "val.parquet")
    if a.subset:
        ids = set(pd.read_parquet(a.subset)["idx"].tolist())
        tr = tr[tr["idx"].isin(ids)].reset_index(drop=True)
        print(f"[subset] {a.subset} -> {len(tr):,} train", flush=True)
    if len(va) > a.eval_n:
        va = va.sample(n=a.eval_n, random_state=0).reset_index(drop=True)  # 固定评测子集（三个 seed 可比）
    if a.smoke:
        tr, va = tr.head(4000), va.head(800)
    ds_tr = PairDataset(tr, in_stoi, out_stoi, max_in=a.max_in, max_out=a.max_out)
    ds_va = PairDataset(va, in_stoi, out_stoi, max_in=a.max_in, max_out=a.max_out)
    dl_tr = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, collate_fn=collate,
                       num_workers=a.workers, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=a.bs, shuffle=False, collate_fn=collate,
                       num_workers=a.workers)
    print(f"[data] train {len(ds_tr):,} | val {len(ds_va):,} | bs {a.bs}", flush=True)

    dev = torch.device(a.device)
    model = Seq2Seq(len(in_itos), len(out_itos), d=a.d, enc=a.layers, dec=a.layers).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_par/1e6:.1f}M params | device {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps_per_epoch = len(dl_tr)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / 2000, 0.5 * (1 + math.cos(math.pi * min(s / total, 1)))))
    lossf = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)

    gstep, start_ep, best = 0, 0, 0.0
    latest = ck / "latest.pt"
    if a.resume and latest.exists():
        st = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gstep, start_ep, best = st["step"], st["epoch"], st["best"]
        print(f"[resume] epoch {start_ep} step {gstep} best {best:.4f}", flush=True)

    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    t0 = time.time()
    for ep in range(start_ep, a.epochs):
        if (time.time() - t0) / 3600.0 > a.max_hours:
            print(f"[stop] 已用 {(time.time()-t0)/3600:.1f}h > --max-hours {a.max_hours}，主动收尾", flush=True)
            break
        model.train()
        run = 0.0
        for src, tgt in dl_tr:
            src, tgt = src.to(dev), tgt.to(dev)
            logits = model(src, tgt[:, :-1])
            loss = lossf(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            gstep += 1; run += loss.item()
            if gstep % a.log_every == 0:
                print(f"  ep{ep} step{gstep} loss {run/a.log_every:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
                run = 0.0
            if gstep % a.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "step": gstep, "epoch": ep,
                            "best": best}, latest)
            if (a.smoke and gstep >= 100) or (a.max_steps and gstep >= a.max_steps):
                break
        met = evaluate(model, dl_va, out_itos, dev, max_new=a.max_out + 2)
        print(f"[eval] ep{ep} exact {met['exact']:.4f} tok_acc {met['tok_acc']:.4f} "
              f"reuse {met['reuse']:.4f}", flush=True)
        log.write(json.dumps({"epoch": ep, "step": gstep,
                              "elapsed_min": round((time.time()-t0)/60, 1), **met}) + "\n")
        log.flush()
        if met["exact"] > best:
            best = met["exact"]
            torch.save({"model": model.state_dict(), "vocab": vocab, "metrics": met,
                        "args": vars(a)}, ck / "best.pt")
            print(f"  [best] {best:.4f} saved", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": gstep, "epoch": ep + 1,
                    "best": best}, latest)
        if a.smoke or a.max_steps:
            break
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
