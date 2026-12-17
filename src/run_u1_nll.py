"""U1 批处理：15 个 main run 的 teacher-forcing NLL 指标（CPU 并行 4 进程）。"""
from __future__ import annotations
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
VAR = ["rcu", "attr", "atom", "frag", "char"]
SEEDS = [42, 43, 44]
OUT = ROOT / "synthon_token/reports/U1_nll"
OUT.mkdir(parents=True, exist_ok=True)

def one(job):
    v, s = job
    out = OUT / f"main_{v}_s{s}.json"
    if out.exists():
        return f"skip {v} s{s}"
    ckpt = ROOT / f"synthon_token/runs/g4_remote/g4/main/{v}/seed{s}/ckpt/best.pt"
    cmd = [PY, "-m", "synthon_token.src.eval_nll",
           "--data", f"synthon_token/data/processed/g4c/{v}",
           "--ckpt", str(ckpt), "--split", "test", "--threads", "2",
           "--bs", "512", "--skip-decode", "--out", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return f"{v} s{s} rc={r.returncode} {r.stdout.strip()[:200]}"

jobs = [(v, s) for v in VAR for s in SEEDS]
with ThreadPoolExecutor(max_workers=3) as ex:
    for msg in ex.map(one, jobs):
        print(msg, flush=True)
