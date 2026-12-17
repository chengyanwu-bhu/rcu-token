"""U6 评测：beam search top-1/3/5 exact（反应物 canonical SMILES 集合完全一致）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from synthon_token.src.u6_train import U6Model, U6Dataset, collate, _strip, PAD, BOS, EOS, UNK, SEP2  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def canon_react(s: str) -> str | None:
    if not s:
        return None
    parts = []
    for x in s.split("."):
        if not x:
            return None
        m = Chem.MolFromSmiles(x)
        if m is None:
            return None
        parts.append(Chem.MolToSmiles(m))
    return ".".join(sorted(set(parts)))


@torch.no_grad()
def beam_search(model, src, bos, eos, pad, beam, max_len, device):
    B = src.size(0)
    mem = model.encode(src)
    smask = src.eq(0)
    mem_e = mem.repeat_interleave(beam, dim=0)
    sm_e = smask.repeat_interleave(beam, dim=0)
    ys = torch.full((B * beam, 1), bos, dtype=torch.long, device=device)
    scores = torch.full((B, beam), -1e9, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros(B, beam, dtype=torch.bool, device=device)
    for _ in range(max_len):
        lg = model.forward_main(None, ys, mem_e, sm_e)[:, -1]
        logp = F.log_softmax(lg, -1)
        logp[:, pad] = -1e9
        fin = finished.reshape(-1)
        if fin.any():
            logp[fin, :] = -1e9
            logp[fin, eos] = 0.0
        vocab = logp.size(-1)
        cand = (scores.reshape(-1, 1) + logp).view(B, beam * vocab)
        topv, topi = cand.topk(beam, dim=-1)
        prev = topi // vocab
        nxt = topi % vocab
        row_base = (torch.arange(B, device=device) * beam).unsqueeze(1)
        idx = (row_base + prev).reshape(-1)
        ys = torch.cat([ys[idx], nxt.reshape(-1, 1)], dim=1)
        finished = (finished.reshape(-1)[idx] | (nxt.reshape(-1) == eos)).view(B, beam)
        scores = topv
        if finished.all():
            break
    return ys.view(B, beam, -1)


@torch.no_grad()
def evaluate(ckpt_path, data_path, split, n, beam, bs, device, max_out):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mode = st["mode"]
    in_chars, main_chars, aux_tokens = st["in_chars"], st["main_chars"], st["aux_tokens"]
    in_stoi = {t: i for i, t in enumerate(in_chars)}
    main_stoi = {t: i for i, t in enumerate(main_chars)}
    df = pd.read_parquet(Path(data_path) / f"{split}.parquet")
    if n and len(df) > n:
        df = df.sample(n=n, random_state=0).reset_index(drop=True)
    ds = U6Dataset(df, in_stoi, main_stoi, None if mode != "aux" else {t: i for i, t in enumerate(aux_tokens)},
                   mode, 180, max_out)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    dev = torch.device(device)
    model = U6Model(len(in_chars), len(main_chars), 0, d=st.get("d", 256), enc=st.get("layers", 3), dec=st.get("layers", 3)).to(dev)
    model.load_state_dict(st["model"])
    model.eval()
    bos, eos, pad = main_stoi[BOS], main_stoi[EOS], main_stoi[PAD]
    sep2 = main_stoi.get(SEP2, None)
    top1 = top3 = top5 = 0
    n_tot = 0
    for src, tgt, _aux in dl:
        src = src.to(dev)
        ys = beam_search(model, src, bos, eos, pad, beam, max_out + 20, dev)
        for i in range(ys.size(0)):
            gold = _strip(tgt[i, 1:].tolist(), eos)
            gold_smi = canon_react("".join(main_chars[t] for t in gold))
            cands = []
            for b in range(ys.size(1)):
                ids = _strip(ys[i, b, 1:].tolist(), eos)
                if mode == "prefix":
                    if sep2 is None or sep2 not in ids:
                        continue
                    ids = ids[len(ids) - 1 - ids[::-1].index(sep2) + 1:]
                s = "".join(main_chars[t] for t in ids)
                cs = canon_react(s)
                if cs is not None and cs not in cands:
                    cands.append(cs)
            n_tot += 1
            if gold_smi is not None and len(cands) > 0:
                top1 += int(cands[0] == gold_smi)
                top3 += int(gold_smi in cands[:3])
                top5 += int(gold_smi in cands[:5])
    return {"mode": mode, "n": n_tot, "top1": round(top1 / n_tot, 4),
            "top3": round(top3 / n_tot, 4), "top5": round(top5 / n_tot, 4), "ckpt": str(ckpt_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(ROOT / "synthon_token/data/processed/u6"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-out", type=int, default=120)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = evaluate(a.ckpt, a.data, a.split, a.n, a.beam, a.bs, a.device, a.max_out)
    print(json.dumps(r, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
