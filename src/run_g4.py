"""G4 主对照 + 数据效率曲线的实验编排器。

三条队列（可分开跑，均带 --resume，可中断续跑）：

  main   : 5 变体 × 3 seed，满数据（161,755 条）→ runs/g4/main/
  eff    : 5 变体 × 5 子集（1/5/10/25/50%）× 1 seed  → runs/g4/eff/
  ood    : 5 变体 × 1 seed，在 **scaffold 划分**（g4c_scaf）上重训 → runs/g4/ood/
           （评测用 src/eval_ood.py --split test）

用法（本地或租用机）：
  python -m synthon_token.src.run_g4 --mode main --device cuda
  python -m synthon_token.src.run_g4 --mode eff  --device cuda
  python -m synthon_token.src.run_g4 --variants rcu,char --seeds 42 --epochs 2 --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# 每个变体的目标序列上限（取训练集 p99 向上取整，保证 <1% 被截断）
MAX_OUT = {"rcu": 12, "char": 70, "atom": 40, "frag": 16, "attr": 24, "bpe": 40}
VARIANTS = ["rcu", "char", "atom", "frag", "attr"]
SEEDS = [42, 43, 44]


def run_one(data_dir: Path, out_dir: Path, max_out: int, epochs: int, bs: int,
            lr: float, device: str, seed: int, subset: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    done = out_dir / "DONE"
    if done.exists():
        return {"skipped": True, "out": str(out_dir)}
    cmd = [sys.executable, "-m", "synthon_token.src.train",
           "--data", str(data_dir), "--out", str(out_dir),
           "--epochs", str(epochs), "--bs", str(bs), "--lr", str(lr),
           "--max-out", str(max_out), "--seed", str(seed),
           "--workers", "0", "--log-every", "200", "--ckpt-every", "200",
           "--eval-n", "4000", "--max-hours", "11", "--device", device]
    if subset:
        cmd += ["--subset", subset]
    t0 = time.time()
    print("[run]", " ".join(cmd[-8:]), flush=True)
    with open(out_dir / "stdout.log", "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    secs = round(time.time() - t0, 1)
    best = None
    if log_path.exists():
        rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if rows:
            best = max(rows, key=lambda r: r.get("exact", 0))
    done.write_text(json.dumps({"rc": rc, "secs": secs, "best": best}), encoding="utf-8")
    return {"rc": rc, "secs": secs, "best": best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "eff", "ood"], default="main")
    ap.add_argument("--root", default="")
    ap.add_argument("--out", default=str(ROOT / "synthon_token/runs/g4"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eff-epochs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not a.root:
        a.root = str(ROOT / "synthon_token/data/processed" / ("g4c_scaf" if a.mode == "ood" else "g4c"))
    root, out = Path(a.root), Path(a.out)
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    results = []

    if a.mode in ("main", "ood"):
        subdir = "main" if a.mode == "main" else "ood"
        for v in variants:
            for sd in seeds:
                od = out / subdir / v / f"seed{sd}"
                if a.dry_run:
                    print(f"[dry] {v} seed{sd} max_out {MAX_OUT[v]} epochs {a.epochs}")
                    continue
                r = run_one(root / v, od, MAX_OUT[v], a.epochs, a.bs, a.lr, a.device, sd)
                print(f"[done] {v} seed{sd} rc={r.get('rc')} secs={r.get('secs')} best={r.get('best')}", flush=True)
                results.append({"variant": v, "seed": sd, **r})
    else:
        for v in variants:
            for frac in (1, 5, 10, 25, 50):
                sub = root / "subsets" / f"frac_{frac:02d}.parquet"
                od = out / "eff" / v / f"frac{frac:02d}"
                if a.dry_run:
                    print(f"[dry] eff {v} frac{frac} epochs {a.eff_epochs}")
                    continue
                r = run_one(root / v, od, MAX_OUT[v], a.eff_epochs, a.bs, a.lr,
                            a.device, 42, subset=str(sub))
                print(f"[done] eff {v} frac{frac} rc={r.get('rc')} best={r.get('best')}", flush=True)
                results.append({"variant": v, "frac": frac, **r})

    if results:
        p = Path(out) / f"summary_{a.mode}.json"
        p.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print("written", p)


if __name__ == "__main__":
    main()
