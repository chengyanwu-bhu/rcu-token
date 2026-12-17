"""序列 token 的拆分与重组（pack / train 共用，避免两边各写一套）。

序列字符串形如：
    [RCU:FG:aryl@C][LG:Cl1-XS] <sep> [MOL:c1ccccc1][LG:none]

注意：一个"反应中心"是**两个 token 紧挨着**（RCU 或 MOL + LG）。
如果直接按 <sep> 切得到的仍是 `[RCU:...][LG:...]` 这样的复合串，
把它当单个 token 会让词表退化成「(RCU, LG) 组合表」，规模爆炸。
所以必须再按 `][` 拆成基本 token。
"""
from __future__ import annotations

import re

SEP = "<sep>"
_TOKEN_RE = re.compile(r"\[(?:RCU|MOL|LG):[^\]]*\]")


def seq_to_tokens(seq: str) -> list[str]:
    """把一条反应序列展开成基本 token 列表（中心之间保留 <sep>）。

    两种格式都支持：
      - **空格分隔**（G4 对照变体：char / atom / frag / attr 新写入的格式）
      - **紧凑格式**（v2 的 `[RCU:...][LG:...]<sep>...`，无空格）
    """
    s = str(seq)
    if " " in s:
        return s.split()
    out: list[str] = []
    for i, center in enumerate(s.split(SEP)):
        if i:
            out.append(SEP)
        out.extend(_TOKEN_RE.findall(center))
    return out


def token_kind(t: str) -> str:
    if t.startswith("[RCU:"):
        return "rcu"
    if t.startswith("[MOL:"):
        return "mol"
    if t.startswith("[LG:"):
        return "lg"
    if t == SEP:
        return "sep"
    return "other"


def tokens_to_seq(tokens: list[str]) -> str:
    """还原成可读序列（训练输出解码用）。"""
    return "".join("<sep>" if t == SEP else t for t in tokens)
