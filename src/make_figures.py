"""Generate Chemical Science submission figures (600 dpi PNG/TIFF + vector PDF).

Outputs to submission/chemical_science/figures/:
  Figure1_RCU_workflow   (schematic; RDKit structures + matplotlib layout)
  Figure2_tradeoff       (exact vs decision-chain length; exact vs bits/seq)
  Figure3_efficiency     (data efficiency curves)
  Figure4_robustness     (OOD retention + model-size scaling)
"""
from __future__ import annotations
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent.parent
REP = ROOT / "synthon_token/reports"
OUT = ROOT / "submission/chemical_science/figures"
OUT.mkdir(parents=True, exist_ok=True)

W2 = 6.732  # 17.1 cm double column
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.6,
    "text.color": "#0F172A",
    "axes.labelcolor": "#0F172A",
    "axes.edgecolor": "#94A3B8",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PAL = {  # bright, print-safe palette
    "rcu":  "#FF6B35",
    "attr": "#F2A900",
    "atom": "#1B9AAA",
    "frag": "#7B2CBF",
    "char": "#3A86FF",
    "bpe":  "#E8368F",
}
ORDER = ["rcu", "attr", "atom", "frag", "char", "bpe"]
NICE = {"rcu": "RCU", "attr": "RCU + attr", "atom": "atom", "frag": "BRICS", "char": "char", "bpe": "BPE (learned)"}


def save_fig(fig, stem: str, tight=False):
    png = OUT / f"{stem}.png"
    if tight:
        fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    else:
        fig.savefig(png, dpi=600)
        fig.savefig(OUT / f"{stem}.pdf")
    im = Image.open(png).convert("RGB")
    im.save(OUT / f"{stem}.tif", format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print("saved", stem, im.size)


# ---------------------------------------------------------------- data helpers
def load_main():
    ev = pd.read_csv(REP / "P4_G4_final_eval_all.csv")
    out = {}
    for v, g in ev[ev.kind == "main"].groupby("variant"):
        out[v] = dict(exact=g.exact.mean(), exact_sd=g.exact.std(ddof=1),
                      tok=g.tok_acc.mean(), pred_len=g.pred_len.mean())
    b = [json.load(open(REP / f"U1U2_remote/main_bpe_s{s}.json")) for s in (42, 43, 44)]
    out["bpe"] = dict(exact=float(np.mean([x["exact"] for x in b])),
                      exact_sd=float(np.std([x["exact"] for x in b], ddof=1)),
                      tok=float(np.mean([x["tok_acc"] for x in b])),
                      pred_len=float(np.mean([x["pred_len_mean"] for x in b])))
    return out


def load_nll():
    u = pd.read_csv(REP / "U1_nll/U1_summary.csv").set_index("variant").to_dict("index")
    bl = [json.load(open(REP / f"U1U2_remote/nll_bpe_s{s}.json")) for s in (42, 43, 44)]
    u["bpe"] = dict(
        mean_ref_len=float(np.mean([x["mean_ref_len"] for x in bl])),
        bits_per_seq=float(np.mean([x["bits_per_seq"] for x in bl])),
        bits_per_seq_sd=float(np.std([x["bits_per_seq"] for x in bl], ddof=1)),
        bits_per_token=float(np.mean([x["bits_per_token"] for x in bl])),
    )
    return u


# ---------------------------------------------------------------- RDKit images
def mol_png(smi, w=520, h=340, dummy_label="R", hl_atoms=None, hl_bonds=None,
            hl_atom_col="#FFD6BA", hl_bond_col="#FFB088", lw=2.4, pad=0.10):
    mol = Chem.MolFromSmiles(smi)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
        if a.GetAtomicNum() == 0 and dummy_label:
            a.SetProp("atomLabel", dummy_label)
    rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.bondLineWidth = lw
    o.minFontSize = 15
    o.maxFontSize = 21
    o.padding = pad
    o.clearBackground = True
    o.backgroundColour = (1.0, 1.0, 1.0)
    try:
        o.highlightRadius = 0.30
    except Exception:
        pass
    def _rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    kw = {}
    if hl_atoms:
        kw["highlightAtoms"] = hl_atoms
        kw["highlightAtomColors"] = {i: _rgb(hl_atom_col) for i in hl_atoms}
        kw["highlightAtomRadii"] = {i: 0.30 for i in hl_atoms}
    if hl_bonds:
        kw["highlightBonds"] = hl_bonds
        kw["highlightBondColors"] = {i: _rgb(hl_bond_col) for i in hl_bonds}
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, **kw)
    d.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB"))


def interring_bond(mol):
    """index of the single bond joining two aromatic rings."""
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if (a1.GetIsAromatic() and a2.GetIsAromatic() and b.GetBondTypeAsDouble() == 1.0):
            return b.GetIdx()
    return None


def card(ax, x0, y0, w, h, fc="#FFFFFF", ec="#E2E8F0", lw=0.9, r=1.3):
    p = FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=1)
    ax.add_patch(p)


def chip(ax, x, y, text, fc, ec, tc="#0F172A", fs=8.0, weight="bold", pad=0.45, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, fontweight=weight, color=tc,
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle=f"round,pad={pad}", fc=fc, ec=ec, lw=0.9), zorder=5)


# ---------------------------------------------------------------- Figure 1
def figure1():
    fig = plt.figure(figsize=(W2, 3.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    ORANGE = "#FF6B35"; TEAL = "#1B9AAA"; INK = "#0F172A"; MUT = "#64748B"
    # ---------- top band : one disconnection
    card(ax, 1.0, 31.5, 21.0, 26.0)
    ax.text(3.0, 54.8, "Product", fontsize=7.6, fontweight="bold", color=INK, va="center")
    prod_smi = "Cc1ccc(-c2ccccc2)cc1"
    pm = Chem.MolFromSmiles(prod_smi)
    ib = interring_bond(pm)
    img = mol_png(prod_smi, 560, 330, hl_bonds=[ib])
    ax.imshow(img, extent=(1.8, 21.2, 35.8, 52.2), aspect="auto", zorder=2)
    ax.text(11.5, 33.5, "4-methylbiphenyl", ha="center", va="center", fontsize=6.4, color=MUT, style="italic")

    arrow_style = dict(arrowstyle="-|>", color="#334155", lw=1.1, mutation_scale=8, shrinkA=0, shrinkB=0)
    ax.add_patch(FancyArrowPatch((22.6, 44.5), (25.6, 44.5), **arrow_style))
    ax.text(24.1, 46.8, "disconnect\nC–C bond", ha="center", va="bottom", fontsize=6.2, color=MUT, linespacing=1.15)

    card(ax, 26.0, 31.5, 22.0, 26.0)
    ax.text(28.0, 54.8, "Synthon + leaving group", fontsize=7.6, fontweight="bold", color=INK, va="center")
    syn_img = mol_png("*c1ccc(C)cc1", 520, 310, dummy_label="R")
    ax.imshow(syn_img, extent=(26.8, 42.8, 37.2, 52.5), aspect="auto", zorder=2)
    ax.text(43.6, 44.2, "+", fontsize=10, ha="center", va="center", color=MUT)
    ax.text(43.6, 40.4, "Br", fontsize=11, ha="center", va="center", color=INK, fontweight="bold")
    ax.text(37.2, 34.0, "R: attachment point to the rest of the molecule", ha="center",
            fontsize=5.3, color=MUT, style="italic")

    ax.add_patch(FancyArrowPatch((48.6, 44.5), (51.6, 44.5), **arrow_style))
    ax.text(50.1, 46.8, "extract\nRCU", ha="center", va="bottom", fontsize=6.2, color=MUT, linespacing=1.15)

    card(ax, 52.0, 31.5, 21.0, 26.0)
    ax.text(54.0, 54.8, "RCU subgraph", fontsize=7.6, fontweight="bold", color=INK, va="center")
    sub_img = mol_png("*c1ccccc1", 520, 310, dummy_label="R")
    ax.imshow(sub_img, extent=(53.2, 71.8, 37.2, 52.5), aspect="auto", zorder=2)
    ax.text(62.5, 34.0, "aromatic ring kept in full", ha="center", fontsize=5.9, color=MUT, style="italic")

    ax.add_patch(FancyArrowPatch((73.6, 44.5), (76.6, 44.5), **arrow_style))
    ax.text(75.1, 46.8, "type\nlabel", ha="center", va="bottom", fontsize=6.2, color=MUT, linespacing=1.15)

    card(ax, 77.0, 31.5, 22.0, 26.0)
    ax.text(79.0, 54.8, "Token pair", fontsize=7.6, fontweight="bold", color=INK, va="center")
    chip(ax, 88.0, 47.6, "[FG:aryl@C]", "#FFF1E8", ORANGE, fs=7.8, pad=0.45)
    ax.text(88.0, 43.2, "+", ha="center", va="center", fontsize=8, color=MUT)
    chip(ax, 88.0, 38.8, "[LG:Br1-XS]", "#E6F6F8", TEAL, fs=7.8, pad=0.45)
    ax.text(88.0, 34.0, "2 tokens (from 27 SMILES characters)", ha="center", fontsize=5.5, color=MUT, style="italic")

    # ---------- bottom band : rules and statistics
    card(ax, 1.0, 5.0, 31.0, 23.5, fc="#FFFFFF")
    ax.text(2.8, 25.6, "Functional-group hit", fontsize=7.5, fontweight="bold", color=INK, va="center")
    ax.text(2.8, 23.1, "centre matches one of 27 SMARTS (in fixed order)", fontsize=5.9, color=MUT, va="center")
    amide_img = mol_png("*C(=O)N(C)C", 460, 260, dummy_label="R")
    ax.imshow(amide_img, extent=(1.8, 17.0, 7.4, 21.8), aspect="auto", zorder=2)
    chip(ax, 24.0, 15.2, "[FG:amide@C]", "#FFF1E8", ORANGE, fs=6.9, pad=0.40)
    ax.text(24.0, 9.4, "41.0% of instances", ha="center", fontsize=6.0, color=MUT)

    card(ax, 34.0, 5.0, 31.0, 23.5, fc="#FFFFFF")
    ax.text(35.8, 25.6, "Topology fallback", fontsize=7.5, fontweight="bold", color=INK, va="center")
    ax.text(35.8, 23.1, "no SMARTS hit: radius-2 neighbourhood signature", fontsize=5.9, color=MUT, va="center")
    sig_img = mol_png("*CC(C)C", 460, 260, dummy_label="R")
    ax.imshow(sig_img, extent=(34.8, 50.0, 7.4, 21.8), aspect="auto", zorder=2)
    chip(ax, 57.0, 15.2, "[SIG:C2-*-C3-C1-C1]", "#F3EDFF", "#7B2CBF", fs=6.9, pad=0.40)
    ax.text(57.0, 9.4, "59.0% of instances", ha="center", fontsize=6.0, color=MUT)

    card(ax, 67.0, 5.0, 32.0, 23.5, fc="#F8FAFC")
    ax.text(68.8, 25.6, "Vocabulary at a glance", fontsize=7.5, fontweight="bold", color=INK, va="center")
    rows = [("1,090,333", "unique reactions analysed", ORANGE),
            ("3,852", "types cover 98.2% of instances", TEAL),
            ("28.6 : 1", "synthons merged per type (mean)", "#7B2CBF")]
    for i, (num, lab, col) in enumerate(rows):
        yy = 21.0 - i * 6.1
        ax.text(68.8, yy, num, fontsize=10.0, fontweight="bold", color=col, va="center")
        ax.text(80.0, yy, lab, fontsize=5.7, color=INK, va="center")
    fig.savefig(OUT / "_fig1_preview.png", dpi=170)
    save_fig(fig, "Figure1_RCU_workflow")


# ---------------------------------------------------------------- Figure 2
def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color="#E8EEF5", lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, pad=2)


def figure2():
    main = load_main(); nll = load_nll()
    fig = plt.figure(figsize=(W2, 2.55))
    ax1 = fig.add_axes([0.075, 0.23, 0.40, 0.66])
    ax2 = fig.add_axes([0.575, 0.23, 0.40, 0.66])
    for ax in (ax1, ax2):
        _style(ax)

    # (a) exact vs mean reference length (log scale)
    ax = ax1
    fig.text(0.075, 0.925, "(a)", fontsize=8.5, fontweight="bold")
    fig.text(0.108, 0.925, "Shorter decision chains, higher exact match", fontsize=7.6)
    for v in ORDER:
        x = nll[v]["mean_ref_len"]; y = main[v]["exact"] * 100; e = main[v]["exact_sd"] * 100
        ax.errorbar(x, y, yerr=e, fmt="o", ms=6.2, color=PAL[v], mec="white", mew=0.8,
                    ecolor=PAL[v], elinewidth=0.9, capsize=1.8, zorder=4)
    offs = {"rcu": (0.08, 1.2), "attr": (0.10, 1.8), "atom": (0.0, 2.2), "frag": (0.10, 1.2),
            "char": (0.08, 1.9), "bpe": (0.10, 1.1)}
    for v in ORDER:
        x = nll[v]["mean_ref_len"]; y = main[v]["exact"] * 100
        dx, dy = offs[v]
        ax.annotate(NICE[v], (x, y), xytext=(x * (1 + dx), y + dy), fontsize=6.5,
                    color=PAL[v], fontweight="bold", ha="left")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 38)
    from matplotlib.ticker import NullLocator, NullFormatter
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 4, 8, 16, 24])
    ax.set_xticklabels(["2", "4", "8", "16", "24"])
    ax.set_xlabel("reference sequence length, $L$ (tokens, log scale)", labelpad=2)
    ax.set_ylabel("whole-sequence exact match (%)", labelpad=2)
    ax.set_ylim(17, 46)
    ax.text(0.02, 0.035, "same model · same data · 3 seeds · test n = 20,011", transform=ax.transAxes,
            fontsize=5.5, color="#64748B")

    # (b) exact vs bits per sequence
    ax = ax2
    fig.text(0.575, 0.925, "(b)", fontsize=8.5, fontweight="bold")
    fig.text(0.608, 0.925, "Less residual information, higher exact match", fontsize=7.6)
    for v in ORDER:
        x = nll[v]["bits_per_seq"]; xs = nll[v].get("bits_per_seq_sd", 0.0)
        y = main[v]["exact"] * 100; e = main[v]["exact_sd"] * 100
        ax.errorbar(x, y, xerr=xs, yerr=e, fmt="o", ms=6.2, color=PAL[v], mec="white", mew=0.8,
                    ecolor=PAL[v], elinewidth=0.9, capsize=1.8, zorder=4)
    offs2 = {"rcu": (-0.18, 2.2), "attr": (0.22, 1.5), "atom": (-0.25, 2.2), "frag": (0.22, -2.4),
             "char": (0.22, 1.9), "bpe": (-0.25, -2.6)}
    halign = {"rcu": "right", "attr": "left", "atom": "right", "frag": "left", "char": "left", "bpe": "right"}
    for v in ORDER:
        x = nll[v]["bits_per_seq"]; y = main[v]["exact"] * 100
        dx, dy = offs2[v]
        ax.annotate(NICE[v], (x, y), xytext=(x + dx, y + dy), fontsize=6.5,
                    color=PAL[v], fontweight="bold", ha=halign[v])
    ax.set_xlabel("teacher-forced NLL per sequence (bits)", labelpad=2)
    ax.set_ylabel("whole-sequence exact match (%)", labelpad=2)
    ax.set_xlim(4.3, 14.6); ax.set_ylim(17, 46)
    ax.text(0.02, 0.035, "bits counted over reference tokens incl. <eos>; 3 seeds", transform=ax.transAxes,
            fontsize=5.5, color="#64748B")
    fig.savefig(OUT / "_fig2_preview.png", dpi=180)
    save_fig(fig, "Figure2_tradeoff")


# ---------------------------------------------------------------- Figure 3
def figure3():
    ev = pd.read_csv(REP / "P4_G4_final_eval_all.csv")
    eff = ev[ev.kind == "eff"]
    fig = plt.figure(figsize=(W2, 2.55))
    ax = fig.add_axes([0.075, 0.22, 0.86, 0.66])
    _style(ax)
    xs = [5, 10, 25, 50]
    for v in ["rcu", "attr", "frag", "atom", "char"]:
        g = eff[eff.variant == v].set_index("frac")
        ys = [g.loc[f, "exact"] * 100 for f in (5, 10, 25, 50)]
        ax.plot(xs, ys, "-o", color=PAL[v], lw=1.5, ms=4.4, mec="white", mew=0.7, zorder=4)
    ends = {v: eff[(eff.variant == v) & (eff.frac == 50)]["exact"].iloc[0] * 100
            for v in ["rcu", "attr", "frag", "atom", "char"]}
    # direct labels positioned to avoid the two nearly tied curves
    lab = {"rcu": ("RCU", ends["rcu"] + 0.2, "left"), "attr": ("RCU + attr", ends["attr"] - 0.1, "left"),
           "frag": ("BRICS", ends["frag"] + 0.4, "left"), "atom": ("atom", ends["atom"] + 1.3, "left"),
           "char": ("char", ends["char"] - 1.4, "left")}
    for v, (txt, yy, ha) in lab.items():
        ax.text(53.0, yy, f"{txt}  {ends[v]:.1f}%", fontsize=6.5, color=PAL[v], fontweight="bold", va="center")
    # callout for the 5% point
    ax.annotate("9.4% with only 5% of the data\n(8,087 of 161,755 reactions)",
                xy=(5, 9.4), xytext=(5.9, 15.6), fontsize=6.2, color=PAL["rcu"],
                arrowprops=dict(arrowstyle="-", color=PAL["rcu"], lw=0.8, shrinkA=1, shrinkB=2),
                va="bottom", ha="left", linespacing=1.25)
    ax.set_xscale("log")
    from matplotlib.ticker import NullLocator, NullFormatter
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xs); ax.set_xticklabels([f"{x}%" for x in xs])
    ax.set_xlabel("share of the training split used (log scale)", labelpad=2)
    ax.set_ylabel("test exact match (%)", labelpad=2)
    ax.set_xlim(4.3, 92); ax.set_ylim(0, 24.5)
    fig.text(0.075, 0.925, "Data efficiency: 5% RCU data rivals 50% of other representations",
             fontsize=7.8)
    fig.text(0.075, 0.875, "8 epochs · seed 42 · test n ≤ 8,000 · 1% (1,617 reactions) gives 0 for all variants",
             fontsize=5.6, color="#64748B")
    fig.savefig(OUT / "_fig3_preview.png", dpi=180)
    save_fig(fig, "Figure3_efficiency")


# ---------------------------------------------------------------- Figure 4
def figure4():
    fig = plt.figure(figsize=(W2, 2.55))
    ax1 = fig.add_axes([0.075, 0.22, 0.40, 0.67])
    ax2 = fig.add_axes([0.575, 0.22, 0.40, 0.67])
    for ax in (ax1, ax2):
        _style(ax)
    V5 = ["rcu", "attr", "atom", "frag", "char"]
    ood_sc = {"rcu": 0.2858, "attr": 0.2724, "atom": 0.1908, "frag": 0.1719, "char": 0.1807}
    ood_tm = {"rcu": 0.2668, "attr": 0.2567, "atom": 0.1648, "frag": 0.1274, "char": 0.1660}
    # (a) OOD bars
    ax = ax1
    fig.text(0.075, 0.925, "(a)", fontsize=8.5, fontweight="bold")
    fig.text(0.108, 0.925, "Unseen scaffolds and later reaction years", fontsize=7.6)
    x = np.arange(len(V5)); w = 0.36
    for i, (d, hatch, alpha) in enumerate([(ood_sc, "", 1.0), (ood_tm, "///", 0.50)]):
        vals = [d[v] * 100 for v in V5]
        cols = [PAL[v] for v in V5]
        ax.bar(x + (i - 0.5) * w, vals, width=w * 0.92, color=cols, alpha=alpha,
               edgecolor="white", linewidth=0.7, hatch=hatch, zorder=3)
    for i, v in enumerate(V5):
        ax.text(x[i] - w / 2, ood_sc[v] * 100 + 0.6, f"{ood_sc[v]*100:.1f}", ha="center", fontsize=5.2, color="#334155")
        ax.text(x[i] + w / 2, ood_tm[v] * 100 + 0.6, f"{ood_tm[v]*100:.1f}", ha="center", fontsize=5.2, color="#334155")
    ax.set_xticks(x); ax.set_xticklabels([NICE[v] for v in V5], fontsize=6.0)
    ax.set_ylabel("test exact match (%)", labelpad=2)
    ax.set_ylim(0, 36)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#64748B", alpha=1.0, label="scaffold split (n = 19,242)"),
                       Patch(facecolor="#64748B", alpha=0.50, hatch="///", label="time split (n = 45,758)")],
              frameon=False, loc="upper right", handlelength=1.1, borderpad=0.1, fontsize=5.8,
              labelspacing=0.35)
    # (b) scaling
    ax = ax2
    fig.text(0.575, 0.925, "(b)", fontsize=8.5, fontweight="bold")
    fig.text(0.608, 0.925, "Model size: ranking preserved from 3.4M to 20.5M", fontsize=7.6)
    params = [3.36, 7.9, 20.5]
    data = {
        "rcu": [0.2378, 0.3299, 0.4051],
        "attr": [0.2130, 0.3075, 0.3840],
        "atom": [0.0790, 0.1605, 0.2882],
        "frag": [0.1116, 0.1627, 0.2684],
        "char": [0.0712, 0.1542, 0.2788],
    }
    ylab = {"rcu": 1.0, "attr": -1.0, "atom": 1.7, "frag": -1.8, "char": 0.0}
    for v in V5:
        ys = [y * 100 for y in data[v]]
        ax.plot(params, ys, "-o", color=PAL[v], lw=1.5, ms=4.4, mec="white", mew=0.7, zorder=4)
        ax.text(22.2, ys[-1] + ylab[v], NICE[v], fontsize=6.2, color=PAL[v], fontweight="bold", va="center")
    ax.set_xscale("log")
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(params); ax.set_xticklabels(["3.4M", "7.9M", "20.5M"])
    ax.set_xlim(2.8, 36)
    ax.set_xlabel("model parameters (d = 128 / 256 / 512, log scale)", labelpad=2)
    ax.set_ylabel("test exact match (%)", labelpad=2)
    ax.set_ylim(5, 45)
    fig.savefig(OUT / "_fig4_preview.png", dpi=180)
    save_fig(fig, "Figure4_robustness")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"): figure1()
    if which in ("all", "2"): figure2()
    if which in ("all", "3"): figure3()
    if which in ("all", "4"): figure4()
