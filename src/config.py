# -*- coding: utf-8 -*-
"""全局配置加载：统一读取 config/paths.yaml，解析相对路径为绝对路径。

用法:
    from synthon_token.src.config import CFG, P
    P.raw.uspto_parquet   # -> Path 绝对路径
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class _Node:
    """把 dict 递归包装成点号访问对象。"""

    def __init__(self, d: dict[str, Any]):
        for k, v in d.items():
            setattr(self, k, _Node(v) if isinstance(v, dict) else v)

    def __repr__(self) -> str:  # pragma: no cover
        return f"_Node({self.__dict__})"


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_HERE = Path(__file__).resolve().parent.parent  # synthon_token/
_CFG_PATH = _HERE / "config" / "paths.yaml"
_RAW = _load(_CFG_PATH)

WORKDIR = Path(_RAW["workdir"])
ROOT = Path(_RAW["project_root"])


def _resolve(p: str) -> Path:
    """相对路径按 workdir 解析；绝对路径原样返回。"""
    q = Path(p)
    return q if q.is_absolute() else (WORKDIR / q)


class _Paths(_Node):
    def __init__(self, d: dict[str, Any]):
        super().__init__(d)

        def _fix(obj: Any) -> None:
            for kk, vv in list(obj.__dict__.items()):
                if isinstance(vv, _Node):
                    _fix(vv)
                elif isinstance(vv, str) and (
                    "/" in vv or vv.endswith((".parquet", ".rsmi", ".md", ".yaml"))
                ):
                    setattr(obj, kk, _resolve(vv))

        _fix(self)


CFG = _Node(_RAW)
P = _Paths(_RAW)


def ensure_dirs() -> None:
    """创建所有输出目录（幂等）。"""
    for p in [
        P.raw.uspto_parquet.parent,
        WORKDIR / _RAW["interim"],
        WORKDIR / _RAW["processed"],
        WORKDIR / _RAW["runs"],
        WORKDIR / _RAW["reports"],
        WORKDIR / "deliver",
    ]:
        Path(p).mkdir(parents=True, exist_ok=True)


def env_fingerprint() -> dict:
    """环境指纹：写入每个 run 的日志，保证可复现。"""
    import platform
    import sys

    import numpy as np
    import pandas as pd
    import rdkit

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "rdkit": rdkit.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cwd": os.getcwd(),
    }


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(env_fingerprint(), ensure_ascii=False, indent=2))
    print("workdir:", WORKDIR)
    print("uspto_parquet:", P.raw.uspto_parquet)
