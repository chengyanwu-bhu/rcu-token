# -*- coding: utf-8 -*-
"""s0_fetch_ord：从 GitHub 拉取 Open Reaction Database 全量 parquet（带重试 + 增量校验）。

背景（实测）：
- 本机 HTTPS 走代理 http://127.0.0.1:64594；raw.githubusercontent.com 与 huggingface.co 被挡。
- codeload.github.com 可用但会随机 ChunkedEncodingError 中断，且**不支持 Range 续传**。
- 仓库 `open-reaction-database/ord-data` 的 parquet 为普通文件（非 LFS），
  1.26 GB tarball 内含 94 个 ord_dataset-*.parquet。

策略：整包下载 → 失败即重试（最多 N 次，每次重下）→ 成功后校验 gzip 完整性 → 仅解出 data/**/*.parquet。

用法:
    python -m synthon_token.src.s0_fetch_ord              # 下载并解包
    python -m synthon_token.src.s0_fetch_ord --tries 8
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from synthon_token.src.config import WORKDIR  # noqa: E402

URL = "https://codeload.github.com/open-reaction-database/ord-data/tar.gz/refs/heads/main"
SCRATCH = Path(WORKDIR).parent / "scratch"
TGZ = SCRATCH / "ord_data.tar.gz"
DEST = Path(WORKDIR) / "data" / "raw" / "ord"


def download(tries: int = 6) -> bool:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        t0 = time.time()
        try:
            with requests.get(URL, timeout=1800, stream=True) as r:
                r.raise_for_status()
                got = 0
                with open(TGZ, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
            print(f"[try {attempt}] {got/1e6:.0f} MB in {time.time()-t0:.0f}s", flush=True)
            if got < 200e6:
                raise IOError(f"suspiciously small: {got}")
            return True
        except Exception as e:
            print(f"[try {attempt}] FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)
            if TGZ.exists():
                TGZ.unlink()
            time.sleep(5 * attempt)
    return False


def extract() -> dict:
    DEST.mkdir(parents=True, exist_ok=True)
    n = 0
    total = 0
    with tarfile.open(TGZ, "r:gz") as t:
        members = [m for m in t.getmembers() if m.name.endswith(".parquet") and "/data/" in m.name]
        for m in members:
            f = t.extractfile(m)
            if f is None:
                continue
            out = DEST / Path(m.name).name
            with open(out, "wb") as g:
                shutil.copyfileobj(f, g)
            n += 1
            total += out.stat().st_size
    return {"files": n, "bytes": total}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()

    if not a.skip_download:
        if not download(a.tries):
            print("[FATAL] 多次重试仍失败", file=sys.stderr)
            return 1

    info = extract()
    info["tarball_bytes"] = TGZ.stat().st_size
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    sp = Path(WORKDIR) / "reports" / "P0_ord_fetch.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
