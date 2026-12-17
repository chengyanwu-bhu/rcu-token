"""U6 端到端：产物 SMILES → 反应物 SMILES（char-level seq2seq），三臂对照

  base   : 标准 template-free 基线 (product chars → reactant chars)
  aux    : 同模型 + 共享 encoder 的辅助 decoder 预测 RCU/LG token 序列（多任务，λ=1.0）
  prefix : decoder 先输出 RCU/LG token 序列 + <sep2> 再输出反应物字符（RCU 引导生成）

同一数据、同一模型规模 (d=256, 3+3 层)、同一训练预算（epochs/bs/lr/seed）。
数据：data/processed/u6/{train,val,test}.parquet（idx, prod, react, aux, n_react）。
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

ROOT = Path(__file__).resolve().parent.parent.parent
PAD, BOS, EOS, UNK, SEP2 = "<pad>", "<sos>", "<eos>", "<unk>", "<sep2>"


class U6Dataset(Dataset):
    def __init__(self, df, in_stoi, main_stoi, aux_stoi=None, mode="base",
                 max_in=180, max_out=120, max_aux=12):
        self.in_stoi, self.main_stoi, self.aux_stoi, self.mode = in_stoi, main_stoi, aux_stoi, mode
        self.max_in, self.max_out, self.max_aux = max_in, max_out, max_aux
        self.unk_in = in_stoi.get(UNK, 1)
        self.unk_main = main_stoi.get(UNK, 1)
        self.data = []
        for p, r, ax in zip(df["prod"].tolist(), df["react"].tolist(), df["aux"].tolist()):
            src = [in_stoi.get(c, self.unk_in) for c in p][:max_in]
            if mode == "prefix":
                pre = [main_stoi.get(t, self.unk_main) for t in str(ax).split()][:max_aux]
                tgt = [main_stoi[BOS]] + pre + [main_stoi[SEP2]] + \
                      [main_stoi.get(c, self.unk_main) for c in r][:max_out] + [main_stoi[EOS]]
                self.data.append((src, tgt, None))
            elif mode == "aux":
                tgt = [main_stoi[BOS]] + [main_stoi.get(c, self.unk_main) for c in r][:max_out] + [main_stoi[EOS]]
                at = [aux_stoi[BOS]] + [aux_stoi.get(t, aux_stoi["<unk_rcu>"]) for t in str(ax).split()][:max_aux] + [aux_stoi[EOS]]
                self.data.append((src, tgt, at))
            else:
                tgt = [main_stoi[BOS]] + [main_stoi.get(c, self.unk_main) for c in r][:max_out] + [main_stoi[EOS]]
                self.data.append((src, tgt, None))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        src, tgt, aux = self.data[i]
        t = [torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)]
        t.append(torch.tensor(aux, dtype=torch.long) if aux is not None else torch.tensor([0]))
        return t


def collate(batch):
    src = nn.utils.rnn.pad_sequence([b[0] for b in batch], batch_first=True, padding_value=0)
    tgt = nn.utils.rnn.pad_sequence([b[1] for b in batch], batch_first=True, padding_value=0)
    aux = nn.utils.rnn.pad_sequence([b[2] for b in batch], batch_first=True, padding_value=0)
    return src, tgt, aux


def make_layer(d, heads, ff, drop):
    return nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)


def make_dlayer(d, heads, ff, drop):
    return nn.TransformerDecoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)


class U6Model(nn.Module):
    def __init__(self, n_in, n_main, n_aux=0, d=256, heads=8, enc=3, dec=3, ff=1024, drop=0.1):
        super().__init__()
        self.d = d
        self.src_emb = nn.Embedding(n_in, d, padding_idx=0)
        self.main_emb = nn.Embedding(n_main, d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.encoder = nn.TransformerEncoder(make_layer(d, heads, ff, drop), enc)
        self.dec_main = nn.TransformerDecoder(make_dlayer(d, heads, ff, drop), dec)
        self.out_main = nn.Linear(d, n_main)
        self.has_aux = n_aux > 0
        if self.has_aux:
            self.aux_emb = nn.Embedding(n_aux, d, padding_idx=0)
            self.dec_aux = nn.TransformerDecoder(make_dlayer(d, heads, ff, drop), 2)
            self.out_aux = nn.Linear(d, n_aux)

    def encode(self, src):
        ls = src.shape[1]
        sp = self.pos(torch.arange(ls, device=src.device)).unsqueeze(0)
        return self.encoder(self.src_emb(src) + sp, src_key_padding_mask=src.eq(0))

    def _dec(self, emb, dec, out, tgt, mem, smask):
        lt = tgt.shape[1]
        tp = self.pos(torch.arange(lt, device=tgt.device)).unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(lt, device=tgt.device)
        h = dec(emb(tgt) + tp, mem, tgt_mask=mask, tgt_key_padding_mask=tgt.eq(0),
                memory_key_padding_mask=smask)
        return out(h)

    def forward_main(self, src, tgt, mem=None, smask=None):
        if mem is None:
            mem = self.encode(src)
            smask = src.eq(0)
        return self._dec(self.main_emb, self.dec_main, self.out_main, tgt, mem, smask)

    def forward_aux(self, src, tgt, mem=None, smask=None):
        if mem is None:
            mem = self.encode(src)
            smask = src.eq(0)
        return self._dec(self.aux_emb, self.dec_aux, self.out_aux, tgt, mem, smask)


@torch.no_grad()
def greedy_exact(model, loader, main_itos, aux_itos, mode, device):
    """teacher-forced-free 贪心解码，返回 exact（react 字符完全一致，不规范化）。"""
    model.eval()
    eos, bos = main_itos.index(EOS), main_itos.index(BOS)
    ok = n = 0
    for src, tgt, _aux in loader:
        src = src.to(device)
        mem = model.encode(src); smask = src.eq(0)
        ys = torch.full((src.size(0), 1), bos, dtype=torch.long, device=device)
        for _ in range(125):
            lg = model.forward_main(src, ys, mem, smask)[:, -1]
            nxt = lg.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == eos).all():
                break
        pr = ys[:, 1:]
        t = tgt[:, 1:]
        for i in range(pr.size(0)):
            pi = _strip(pr[i].tolist(), eos)
            ti = _strip(t[i].tolist(), eos)
            if mode == "prefix":
                # 去掉前缀（直到 sep2）
                sid = main_itos.index(SEP2)
                if sid in pi:
                    pi = pi[pi.index(sid) + 1:]
                else:
                    pi = []
            ok += int(pi == ti); n += 1
    return ok / max(1, n)


def _strip(ids, eos):
    out = []
    for x in ids:
        if x in (0, eos):
            break
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "synthon_token/data/processed/u6"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["base", "aux", "prefix"], default="base")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--eval-n", type=int, default=2000)
    ap.add_argument("--max-in", type=int, default=180)
    ap.add_argument("--max-out", type=int, default=120)
    ap.add_argument("--aux-w", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    data, out = Path(a.data), Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)

    rcu_vocab = json.loads((ROOT / "synthon_token/data/processed/g4c/rcu/vocab.json").read_text(encoding="utf-8"))
    aux_tokens = rcu_vocab["output_tokens"]          # 4329 tokens（含 special）
    tr = pd.read_parquet(data / "train.parquet")
    va = pd.read_parquet(data / "val.parquet")
    te = pd.read_parquet(data / "test.parquet")
    if a.train_n and len(tr) > a.train_n:
        tr = tr.sample(n=a.train_n, random_state=42).reset_index(drop=True)
    if len(va) > a.eval_n:
        va = va.sample(n=a.eval_n, random_state=0).reset_index(drop=True)
    in_chars = [PAD, UNK] + sorted(set("".join(tr["prod"].tolist())))
    main_chars = [PAD, BOS, EOS, UNK] + sorted(set("".join(tr["react"].tolist())))
    if a.mode == "prefix":
        main_chars = main_chars + [SEP2] + [t for t in aux_tokens if t not in set(main_chars)]
    in_stoi = {t: i for i, t in enumerate(in_chars)}
    main_stoi = {t: i for i, t in enumerate(main_chars)}
    aux_stoi = {t: i for i, t in enumerate(aux_tokens)} if a.mode == "aux" else None

    ds_tr = U6Dataset(tr, in_stoi, main_stoi, aux_stoi, a.mode, a.max_in, a.max_out)
    ds_va = U6Dataset(va, in_stoi, main_stoi, aux_stoi, a.mode, a.max_in, a.max_out)
    dl_tr = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, collate_fn=collate, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    dev = torch.device(a.device)
    model = U6Model(len(in_chars), len(main_chars), len(aux_tokens) if a.mode == "aux" else 0,
                    d=a.d, enc=a.layers, dec=a.layers).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[u6] mode {a.mode} train {len(ds_tr):,} val {len(ds_va):,} | inV {len(in_chars)} mainV {len(main_chars)} | {npar/1e6:.1f}M | {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    total = (len(dl_tr)) * a.epochs
    # 修正：warmup 必须按总步数比例（原来固定 2000 步；60k×10ep 总步数仅 2340，85% 训练都在 warmup → 欠训练）
    warm = max(50, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / total, 1)))))
    print(f"[u6] steps/epoch {len(dl_tr)} total {total} warmup {warm}", flush=True)
    ce = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)
    best = 0.0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); run = 0.0; nb = 0
        for src, tgt, aux in dl_tr:
            src, tgt, aux = src.to(dev), tgt.to(dev), aux.to(dev)
            mem = model.encode(src); smask = src.eq(0)
            lm = model.forward_main(src, tgt[:, :-1], mem, smask)
            loss = ce(lm.reshape(-1, lm.size(-1)), tgt[:, 1:].reshape(-1))
            if a.mode == "aux":
                la = model.forward_aux(src, aux[:, :-1], mem, smask)
                loss = loss + a.aux_w * ce(la.reshape(-1, la.size(-1)), aux[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            run += loss.item(); nb += 1
        ex = greedy_exact(model, dl_va, main_chars, aux_tokens, a.mode, dev)
        print(f"[u6] ep{ep} loss {run/max(1,nb):.4f} val_exact(no-canon) {ex:.4f} {time.time()-t0:.0f}s", flush=True)
        if ex >= best or ep == 0:
            best = ex
            torch.save({"model": model.state_dict(), "mode": a.mode, "d": a.d, "layers": a.layers,
                        "in_chars": in_chars, "main_chars": main_chars, "aux_tokens": aux_tokens,
                        "best_val_exact": ex}, out / "ckpt/best.pt")
        if ep == a.epochs - 1:
            torch.save({"model": model.state_dict(), "mode": a.mode, "d": a.d, "layers": a.layers,
                        "in_chars": in_chars, "main_chars": main_chars, "aux_tokens": aux_tokens,
                        "best_val_exact": ex}, out / "ckpt/last.pt")
    (out / "train_summary.json").write_text(json.dumps({
        "mode": a.mode, "args": vars(a), "best_val_exact": best}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
