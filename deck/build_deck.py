"""Build deck/SNH26_CausalTwin.pptx from deck/content.md + results/*.json.

Re-run:  .venv\\Scripts\\python.exe deck\\build_deck.py [--render]
  --render  also exports PDF + PNG per slide through PowerPoint COM (deck/render/).
Figures are drawn with matplotlib into deck/figs/.
Current benchmark numbers come from results/corrected_summary.json.
Anything unmeasured is drawn/typed as a visible [TBD] marker.
"""
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "deck"
FIGS = DECK / "figs"
FIGS.mkdir(exist_ok=True)
OUT = DECK / "SNH26_CausalTwin.pptx"

NAVY, ORANGE, GREY, LIGHT = "#1F3864", "#E07B20", "#6B7280", "#EEF1F6"
GREEN, RED, DARK, MID = "#2E7D4F", "#B83227", "#222B3A", "#C9D1E0"
SHORT_TITLE = "CausalTwin: Robust Decisions"
AUTHOR = "Harshdip Saha"

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["font.size"] = 12


def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ----------------------------------------------------------------------------- figure helpers
def newfig(w, h):
    f = plt.figure(figsize=(w, h))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return f, ax


FSC = 1.14


def box(ax, x, y, w, h, txt="", fc=LIGHT, ec=NAVY, tc=NAVY, fs=12, bold=False, lw=1.6, ls="-", r=0.08, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if txt:
        tx = x + w / 2 if ha == "center" else x + 0.12
        ax.text(tx, y + h / 2, txt, ha=ha, va="center", color=tc, fontsize=fs * FSC,
                fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, color=NAVY, ls="-", lw=2.0, rad=0.0, both=False, ms=16):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=ms, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def tbd(ax, x, y, txt="[TBD]", fs=12, ha="center"):
    ax.text(x, y, txt, ha=ha, va="center", fontsize=fs, color=ORANGE, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec=ORANGE, lw=1.8))


def save(f, name):
    p = FIGS / f"{name}.png"
    f.savefig(p, dpi=200, facecolor="white")
    plt.close(f)
    return p


# ----------------------------------------------------------------------------- data
def load_results():
    res = ROOT / "results"
    current = "signed_summary.json" if (res / "signed_summary.json").exists() else "corrected_summary.json"
    return [json.load(open(res / f)) for f in (current, "real_hydraulic.json", "models.json")]


# ----------------------------------------------------------------------------- figures
def fig_rival_worlds(w=5.9, h=4.7):
    f, ax = newfig(w, h)
    def node(x, y, t, hidden=False):
        box(ax, x, y, 1.45, 0.48, t, fc="white" if hidden else LIGHT, ec=GREY if hidden else NAVY,
            tc=GREY if hidden else NAVY, fs=12, bold=True, ls="--" if hidden else "-", r=0.2)
    xs = [0.2, 2.15, 4.2]
    rows = [(3.95, "World A: the pump drives the sensor"), (2.85, "World B: the sensor drives the pump"),
            (1.75, "World C: hidden weather drives both")]
    for y, lab in rows:
        ax.text(0.2, y + 0.68, lab, fontsize=12.5, color=DARK, fontweight="bold", va="center")
        node(xs[0], y, "Pump"); node(xs[1], y, "Zone sensor"); node(xs[2], y, "Rack temp")
        arrow(ax, (xs[1] + 1.45, y + 0.24), (xs[2], y + 0.24), color=GREY)
    arrow(ax, (xs[0] + 1.45, 3.95 + 0.24), (xs[1], 3.95 + 0.24))
    arrow(ax, (xs[1], 2.85 + 0.24), (xs[0] + 1.45, 2.85 + 0.24), color=ORANGE)
    node(1.35, 0.7, "Weather (hidden)", hidden=True)
    ax.patches[-1].set_width(1.9)
    ax.texts[-1].set_x(1.35 + 0.95)
    arrow(ax, (1.8, 1.18), (xs[0] + 0.7, 1.75), color=GREY, ls="--")
    arrow(ax, (2.8, 1.18), (xs[1] + 0.7, 1.75), color=GREY, ls="--")
    ax.text(w / 2, 0.22, "all three fit the logs equally well", ha="center", fontsize=14, color=ORANGE, fontweight="bold")
    return save(f, "rival_worlds")


def fig_decision_logic(w=12.1, h=4.1):
    f, ax = newfig(w, h)
    box(ax, 0.1, 1.55, 1.6, 0.85, "Plant logs", fs=14, bold=True)
    arrow(ax, (1.7, 1.97), (2.25, 1.97))
    box(ax, 2.25, 1.35, 2.5, 1.25, "Worlds W1..Wn\nwith weights", fs=14, bold=True, fc=NAVY, tc="white")
    box(ax, 2.35, 0.1, 2.3, 0.6, "Technician note", fs=13, ec=ORANGE, tc=ORANGE, fc="white", lw=2)
    arrow(ax, (3.5, 0.7), (3.5, 1.35), color=ORANGE)
    arrow(ax, (4.75, 1.97), (5.35, 1.97))
    ax.add_patch(Polygon([(5.35, 1.97), (6.05, 2.67), (6.75, 1.97), (6.05, 1.27)], closed=True, fc=ORANGE, ec=ORANGE))
    ax.text(6.05, 1.97, "agree?", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    # branches
    box(ax, 7.4, 2.95, 4.6, 0.85, "DECIDE: smallest robust\nsetpoint change", fs=13.5, bold=True, fc=GREEN, ec=GREEN, tc="white")
    arrow(ax, (6.05, 2.67), (7.4, 3.37), rad=-0.15, color=GREEN)
    ax.text(6.35, 3.5, "yes", fontsize=13, color=GREEN, fontweight="bold")
    ax.text(6.95, 2.2, "no", fontsize=13, color=ORANGE, fontweight="bold")
    for i, (x, t) in enumerate([(7.4, "PROBE:\nsmall safe test"), (9.2, "reweight\nworlds"), (10.9, "DECIDE")]):
        ww = 1.45 if i < 2 else 1.1
        box(ax, x, 1.55, ww, 0.85, t, fs=12.5, bold=True, fc=ORANGE if i == 0 else LIGHT, ec=ORANGE,
            tc="white" if i == 0 else NAVY)
    arrow(ax, (8.85, 1.97), (9.2, 1.97), color=ORANGE); arrow(ax, (10.65, 1.97), (10.9, 1.97), color=ORANGE)
    arrow(ax, (6.75, 1.97), (7.4, 1.97), color=ORANGE)
    box(ax, 7.4, 0.1, 4.6, 0.85, "ABSTAIN: no safe test settles it;\nbest guess flagged UNVERIFIED", fs=12.5, bold=True,
        fc="white", ec=RED, tc=RED, lw=2)
    arrow(ax, (6.05, 1.27), (7.4, 0.52), rad=0.15, color=RED)
    ax.text(6.15, 0.55, "no safe\ntest", fontsize=11.5, color=RED, fontweight="bold", va="center")
    return save(f, "decision_logic")


def fig_architecture(w=12.1, h=4.1):
    f, ax = newfig(w, h)
    bw, bh = 2.6, 0.95
    xs = [0.1, 3.3, 6.5, 9.5]
    y1, y2 = 2.2, 0.2
    row1 = [("Logs + site point list\n(P&ID topology)", LIGHT, NAVY), ("PCMCI+ discovery\n(tigramite, ParCorr)", LIGHT, NAVY),
            ("World set: orientations +\nconfounder variants, weights", NAVY, "white"), ("Per-world ridge\nequations, AR(1) noise", LIGHT, NAVY)]
    for x, (t, fc, tc) in zip(xs, row1):
        box(ax, x, y1, bw if x != 9.5 else 2.5, bh, t, fs=10.5, bold=True, fc=fc, tc=tc)
    for i in range(3):
        arrow(ax, (xs[i] + bw, y1 + bh / 2), (xs[i + 1], y1 + bh / 2))
    # side inputs
    box(ax, 5.0, 3.55, 2.75, 0.5, "Maintenance notes (Jev)", fs=11.5, ec=ORANGE, tc=ORANGE, fc="white", lw=2)
    box(ax, 8.1, 3.55, 1.9, 0.5, "Probe results", fs=11.5, ec=ORANGE, tc=ORANGE, fc="white", lw=2)
    arrow(ax, (6.7, 3.55), (7.2, y1 + bh), color=ORANGE)
    arrow(ax, (8.9, 3.55), (8.1, y1 + bh), color=ORANGE)
    # row 2
    box(ax, 0.1, y2, 2.6, bh, "do() Monte Carlo\nrollouts per world", fs=12, bold=True)
    box(ax, 3.3, y2 + 0.5, 2.6, 0.45, "Robust smallest-fix search", fs=11, bold=True, fc="white")
    box(ax, 3.3, y2, 2.6, 0.45, "EVSI probe selection", fs=11, bold=True, fc="white", ec=ORANGE, tc=ORANGE)
    box(ax, 6.5, y2, 2.6, bh, "Jev guard\n(veto only, fails closed)", fs=12, bold=True)
    box(ax, 9.5, y2, 2.5, bh, "Operator:\nDECIDE / PROBE / ABSTAIN", fs=10, bold=True, fc=ORANGE, ec=ORANGE, tc="white")
    ax.plot([10.75, 10.75, 1.4], [y1, 1.7, 1.7], color=GREY, lw=1.8, solid_capstyle="butt")
    arrow(ax, (1.4, 1.7), (1.4, y2 + bh), color=GREY, lw=1.8)
    arrow(ax, (2.7, y2 + bh / 2), (3.3, y2 + bh / 2))
    arrow(ax, (5.9, y2 + bh / 2), (6.5, y2 + bh / 2))
    arrow(ax, (9.1, y2 + bh / 2), (9.5, y2 + bh / 2))
    return save(f, "architecture")


def fig_plant(w=5.9, h=4.7):
    f, ax = newfig(w, h)
    levers = ["Chilled-water\nsetpoint", "Pump dP\nsetpoint", "Air supply\nsetpoint"]
    sens = ["Water temp\nsensor", "Pump dP\nsensor", "Supply-air\nsensor"]
    ys = [2.75, 1.7, 0.65]
    for y, l, s in zip(ys, levers, sens):
        box(ax, 0.1, y, 1.6, 0.8, l, fs=12, bold=True)
        box(ax, 2.2, y, 1.6, 0.8, s, fs=12, bold=True)
        arrow(ax, (1.7, y + 0.4), (2.2, y + 0.4), both=True, color=ORANGE, lw=2.2, ms=14)
        arrow(ax, (3.8, y + 0.4), (4.55, 1.95), color=NAVY)
    ax.text(1.95, 0.25, "orange: supervisor loop, same minute", ha="center", fontsize=11.5, color=ORANGE, fontweight="bold")
    box(ax, 4.55, 1.4, 1.25, 1.1, "Rack\ninlet\ntemp", fs=12.5, bold=True, fc=NAVY, tc="white")
    ax.plot([4.35, 5.95], [2.62, 2.62], color=RED, ls="--", lw=2)
    ax.text(5.9, 2.78, "32 C = failure", ha="right", fontsize=12, color=RED, fontweight="bold", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=5)
    # hidden weather
    ax.add_patch(Ellipse((3.0, 4.38), 2.5, 0.55, fc="white", ec=GREY, ls="--", lw=1.6))
    ax.text(3.0, 4.38, "Weather (hidden)", ha="center", va="center", fontsize=12, color=GREY, fontweight="bold")
    for xx in (2.6, 3.4):
        arrow(ax, (xx, 4.1), (xx, 3.58), color=GREY, ls="--", lw=1.4, ms=10)
    arrow(ax, (4.2, 4.3), (5.0, 2.5), color=GREY, ls="--", lw=1.4, ms=10)
    box(ax, 4.55, 0.4, 1.25, 0.55, "IT load", fs=12, bold=True, fc="white")
    arrow(ax, (5.17, 0.95), (5.17, 1.4))
    return save(f, "plant")


def fig_bench(summ, w=7.3, h=4.7):
    S = summ["summary"]
    order = [("oracle", "Oracle (true plant)"), ("zero_probe_robust", "Robust, no probes"), ("dop", "Decide-or-Probe"),
             ("dop_note_jev", "Decide-or-Probe + Jev notes"), ("random_probes_robust", "Robust + random probes"),
             ("single_map_probes", "Single graph + probes, MAP"), ("single_map", "Best-supported graph (MAP)"), ("single_random", "Random single graph"),
             ("correlational", "Standard ML (gradient boosting)")]
    keys = [k for k, _ in order if k in S][::-1]
    labs = [l for k, l in order if k in S][::-1]
    f = plt.figure(figsize=(w, h))
    title = "Cooling controls v2, frozen seeds 400-499" if summ.get('source','').startswith('signed') else "Corrected v1, frozen seeds 300-399"
    f.text(0.005, 0.965, title, fontsize=12.5, color=ORANGE, fontweight="bold", va="center")
    f.text(0.005, 0.92, f"n = {S['oracle']['n']}; harm = risk >5 percentage points above no action", fontsize=11, color=GREY, va="center")
    metrics = [("success", "Fix success\n(higher better)", 1.0), ("harm", "Harm rate\n(lower better)", 0.3), ("p_fail", "Failure risk\n(lower better)", 0.95)]
    x0, pw, gap = 0.395, 0.165, 0.025
    for i, (m, title, xmax) in enumerate(metrics):
        ax = f.add_axes([x0 + i * (pw + gap), 0.04, pw, 0.77])
        vals = [S[k][m] for k in keys]
        cols = [ORANGE if k == "zero_probe_robust" else (MID if k == "oracle" else NAVY) for k in keys]
        bars = ax.barh(range(len(keys)), vals, color=cols, height=0.7)
        for b, k in zip(bars, keys):
            if k == "dop":
                b.set_edgecolor(ORANGE); b.set_linewidth(2.5)
        for j, v in enumerate(vals):
            ax.text(v + xmax * 0.03, j, f"{v:.2f}", va="center", fontsize=11, color=DARK)
        ax.set_xlim(0, xmax * 1.4)
        ax.set_title(title, fontsize=11, color=NAVY, fontweight="bold", loc="left")
        ax.set_xticks([]); ax.set_ylim(-0.6, len(keys) - 0.4)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(MID); ax.tick_params(axis="y", length=0)
        if i == 0:
            ax.set_yticks(range(len(keys))); ax.set_yticklabels(labs, fontsize=11)
            for t in ax.get_yticklabels():
                if t.get_text() == "Robust, no probes":
                    t.set_color(ORANGE); t.set_fontweight("bold")
        else:
            ax.set_yticks([])
    return save(f, "bench_bars")


def fig_forest(summ, w=7.3, h=4.7):
    P = summ["paired"]
    rows = [("zero_probe_robust - single_random", "p_fail", "Robust vs single graph: risk"),
            ("zero_probe_robust - single_random", "harm", "Robust vs single graph: harm"),
            ("zero_probe_robust - correlational", "p_fail", "Robust vs standard ML: risk"),
            ("zero_probe_robust - correlational", "harm", "Robust vs standard ML: harm"),
            ("dop - zero_probe_robust", "p_fail", "DoP vs no probes: risk"),
            ("dop - zero_probe_robust", "harm", "DoP vs no probes: harm"),
            ("dop - single_map_probes", "harm", "DoP vs single graph + probes: harm"),
            ("dop_note_jev - zero_note_none", "p_fail", "Jev notes vs no notes: risk")]
    f = plt.figure(figsize=(w, h))
    f.text(0.005, 0.965, "Paired differences, 95% bootstrap CI (n = 91)", fontsize=12.5, color=NAVY, fontweight="bold", va="center")
    f.text(0.005, 0.92, "simulated plant, held-out seeds 0-99; negative = better for first-named", fontsize=11, color=GREY, va="center")
    ax = f.add_axes([0.45, 0.1, 0.30, 0.76])
    n = len(rows)
    for j, (pk, m, lab) in enumerate(rows):
        d = P[f"{pk} [{m}]"]
        y = n - 1 - j
        sig = d["lo"] > 0 or d["hi"] < 0
        c = NAVY if sig else GREY
        ax.plot([d["lo"], d["hi"]], [y, y], color=c, lw=3.5, solid_capstyle="butt")
        ax.plot(d["mean"], y, "o", color=ORANGE if sig else GREY, ms=8, zorder=3)
        f.text(0.005, 0.1 + 0.76 * (y + 0.5) / n, lab, fontsize=11, va="center", color=DARK)
        f.text(0.995, 0.1 + 0.76 * (y + 0.5) / n, f"{d['mean']:+.3f}\n[{d['lo']:+.3f}, {d['hi']:+.3f}]", fontsize=9.5, va="center", ha="right", color=DARK, linespacing=1.1)
    ax.axvline(0, color=DARK, lw=1.2)
    ax.set_xlim(-0.72, 0.15); ax.set_ylim(-0.5, n - 0.5); ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10.5, colors=GREY)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MID)
    f.text(0.005, 0.02, "navy line: CI excludes 0 (supported)", fontsize=10.5, color=GREY)
    return save(f, "ci_forest")


def fig_hydraulic(hyd, w=7.3, h=4.7):
    f, ax = newfig(w, h)
    ax.text(0.05, 4.5, "Real rig, 2205 cycles; 21 healthy cycles used for fitting", fontsize=12, color=ORANGE, fontweight="bold")
    comps = ["cooler", "valve", "pump", "accumulator"]
    R = hyd["per_component_recall"]
    a1 = f.add_axes([0.08, 0.47, 0.55, 0.38])
    xs = np.arange(len(comps)); bw = 0.38
    a1.bar(xs - bw / 2, [R[c]["fingerprint_recall"] for c in comps], bw, color=ORANGE, label="mechanism fingerprint")
    a1.bar(xs + bw / 2, [R[c]["raw_recall"] for c in comps], bw, color=NAVY, label="raw sensor shifts")
    for x, c in zip(xs, comps):
        a1.text(x - bw / 2, R[c]["fingerprint_recall"] + 0.02, f"{R[c]['fingerprint_recall']:.2f}", ha="center", fontsize=10.5, color=DARK)
        a1.text(x + bw / 2, R[c]["raw_recall"] + 0.02, f"{R[c]['raw_recall']:.2f}", ha="center", fontsize=10.5, color=DARK)
    a1.axhline(0.25, color=RED, ls="--", lw=1.5, label="chance 0.25")
    a1.set_xticks(xs); a1.set_xticklabels(comps, fontsize=12); a1.set_ylim(0, 1.25); a1.set_yticks([])
    a1.set_title("Per-component recall", fontsize=12, color=NAVY, fontweight="bold", loc="left")
    a1.legend(fontsize=10, frameon=False, loc="upper right", ncol=1, bbox_to_anchor=(1.02, 1.3))
    for sp in ("top", "right", "left"):
        a1.spines[sp].set_visible(False)
    B = hyd["leave_one_severity_out_balanced_accuracy"]
    a2 = f.add_axes([0.72, 0.47, 0.25, 0.38])
    names = ["finger-" + chr(10) + "print", "raw" + chr(10) + "shifts", "chance"]; vals = [B["mechanism_fingerprint"], B["raw_sensor_shifts"], B["chance"]]
    a2.bar(range(3), vals, color=[ORANGE, NAVY, MID], width=0.7)
    for i, v in enumerate(vals):
        a2.text(i, v + 0.02, f"{v:.3f}" if i < 2 else f"{v:.2f}", ha="center", fontsize=11, color=DARK, fontweight="bold")
    a2.set_xticks(range(3)); a2.set_xticklabels(names, fontsize=10, rotation=0); a2.set_ylim(0, 1.0); a2.set_yticks([])
    a2.set_title("Balanced accuracy\n(leave-one-severity-out)", fontsize=11, color=NAVY, fontweight="bold", loc="left")
    for sp in ("top", "right", "left"):
        a2.spines[sp].set_visible(False)
    ax.text(0.05, 1.3, "Top 3 broken equations (sensor) per component", fontsize=12, color=NAVY, fontweight="bold")
    T = hyd["top_broken_equations"]
    for i, c in enumerate(comps):
        y = 0.95 - i * 0.28
        ax.add_patch(Rectangle((0.05, y - 0.13), 7.15, 0.27, fc=LIGHT if i % 2 == 0 else "white", ec="none"))
        ax.text(0.12, y, c, fontsize=11.5, color=NAVY, fontweight="bold", va="center")
        ax.text(1.5, y, ",  ".join(e[0] for e in T[c][:3]), fontsize=11.5, color=DARK, va="center")
        ax.text(7.1, y, f"n={hyd['counts'][c]}", fontsize=10.5, color=GREY, va="center", ha="right")
    return save(f, "real_hydraulic")


def fig_jev(summ, models, w=7.3, h=4.7):
    S = summ["summary"]
    f, ax = newfig(w, h)
    box(ax, 0.05, 3.62, 3.3, 1.03, "", fc="white", ec=GREY)
    ax.text(0.15, 4.57, "Example note (Groq-written, synthetic)", fontsize=10.5, color=GREY, fontweight="bold", va="top")
    ax.text(0.15, 4.3, "Routine maintenance was performed on the cooling\nplant today, including work on the pump impeller,\nseal, drive and differential pressure.", fontsize=9.5, color=DARK, va="top", linespacing=1.15)
    arrow(ax, (3.35, 4.13), (3.7, 4.13), color=ORANGE)
    box(ax, 3.7, 3.82, 0.75, 0.62, "Jev", fs=12, bold=True, fc=NAVY, tc="white")
    arrow(ax, (4.45, 4.13), (4.8, 4.13), color=ORANGE)
    box(ax, 4.8, 3.62, 2.45, 1.03, "", fc=LIGHT)
    ax.text(4.9, 4.57, "typed answer (live call)", fontsize=10.5, color=GREY, fontweight="bold", va="top")
    ax.text(4.9, 4.27, "p(work done)  0.95\npart: pump  100%", fontsize=12, color=NAVY, fontweight="bold", va="top", linespacing=1.35)
    sets = [("handwritten", "Reading accuracy, notes by me, n=%d"), ("groq_written", "Notes by Groq, n=%d")]
    rd = [("keyword", "keyword", MID), ("groq", "Groq", "#8C9BB8"), ("jev", "Jev", ORANGE)]
    a = f.add_axes([0.02, 0.5, 0.96, 0.2]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    for si, (key, lab) in enumerate(sets):
        x0 = 0.02 + si * 0.5
        a.text(x0 + 0.01, 1.08, lab % models[key]["n"], fontsize=10.5, color=GREY, fontweight="bold", va="bottom")
        for ri, (rk, rl, col) in enumerate(rd):
            acc = models[key][rk]["accuracy"]
            y = 0.8 - ri * 0.33
            a.add_patch(Rectangle((x0 + 0.1, y - 0.12), 0.3 * acc, 0.26, fc=col, ec="none"))
            a.text(x0 + 0.095, y, rl, fontsize=10.5, ha="right", va="center", color=DARK)
            a.text(x0 + 0.1 + 0.3 * acc + 0.008, y, f"{acc:.2f}", fontsize=10.5, va="center", color=DARK)
    ax.text(0.05, 2.12, "ALL NOTES SYNTHETIC: no real technician corpus available", fontsize=10.5, color=ORANGE, fontweight="bold")
    ax.text(0.05, 1.85, "Held-out seeds 0-99, n=%d" % S["dop"]["n"], fontsize=11.5, color=NAVY, fontweight="bold")
    cx = [3.55, 4.3, 5.0, 5.7, 6.5]
    for x, t in zip(cx, ["success", "harm", "risk", "cost", "unverif."]):
        ax.text(x, 1.85, t, fontsize=10.5, color=GREY, fontweight="bold", ha="center")
    rows = [("no notes (robust, no probes)", "zero_probe_robust"), ("Decide-or-Probe", "dop"),
            ("DoP + notes read by Jev", "dop_note_jev"), ("DoP + true target given", "dop_note_true")]
    for i, (lab, pol) in enumerate(rows):
        y = 1.55 - i * 0.28
        ax.add_patch(Rectangle((0.05, y - 0.12), 7.2, 0.25, fc=LIGHT if i % 2 == 0 else "white", ec="none"))
        ax.text(0.1, y, lab, fontsize=10.5, color=NAVY, fontweight="bold", va="center")
        v = S[pol]
        for x, t in zip(cx, [f"{v['success']:.2f}", f"{v['harm']:.2f}", f"{v['p_fail']:.2f}", f"{v['total_cost']:.2f}", f"{v['unverified']*100:.0f}%"]):
            ax.text(x, y, t, fontsize=10.5, color=DARK, ha="center", va="center")
    st = models["groq_written"]["jev_by_style"]
    ax.text(0.05, 0.25, "Jev by style (Groq-written): " + ", ".join(f"{k} {v['jev_acc']:.2f}" for k, v in st.items()), fontsize=10, color=DARK)
    return save(f, "jev_note")


def fig_timeline(w=5.9, h=4.7):
    f, ax = newfig(w, h)
    items = [("Plant too easy:\nPCMCI+ right by luck", "Supervisor faster than\nthe log interval"),
             ("Weak sensor-rack links\nmissed", "Site equipment topology\nas background"),
             ("Forecast cooled while\nplant heated", "AR(1) residuals for\nweather")]
    ys = [3.55, 2.35, 1.15]
    ax.text(0.1, 4.55, "what broke", fontsize=12.5, color=RED, fontweight="bold")
    ax.text(3.2, 4.55, "what I changed", fontsize=12.5, color=GREEN, fontweight="bold")
    for i, (y, (a, b)) in enumerate(zip(ys, items)):
        ax.add_patch(plt.Circle((0.15, y + 0.4), 0.17, fc=NAVY, ec="none"))
        ax.text(0.15, y + 0.4, str(i + 1), color="white", ha="center", va="center", fontsize=12, fontweight="bold")
        box(ax, 0.45, y, 2.45, 0.8, a, fs=11.5, fc="white", ec=RED, tc=DARK)
        arrow(ax, (2.9, y + 0.4), (3.2, y + 0.4), color=NAVY, ms=14)
        box(ax, 3.2, y, 2.6, 0.8, b, fs=11.5, fc=LIGHT, ec=GREEN, tc=DARK)
    box(ax, 0.45, 0.1, 5.35, 0.55, "", fc="white", ec=GREY, ls="--")
    ax.text(0.65, 0.37, "Real-data check: UCI Hydraulic rig (slide 24)", fontsize=12.5, color=GREY, va="center")
    return save(f, "incident_timeline")


def fig_demo(w=12.1, h=4.1):
    f, ax = newfig(w, h)
    pw, gap = 2.75, 0.3
    titles = ["1  Incident + risk\nof doing nothing", "2  Worlds, weights\n+ note panel", "3  Decide-or-Probe\ncard", "4  What-if slider,\nfan chart"]
    for i, t in enumerate(titles):
        x = 0.05 + i * (pw + gap)
        box(ax, x, 0.1, pw, 3.1, "", fc="white", ec=NAVY, lw=2)
        ax.text(x + pw / 2, 3.62, t, ha="center", va="center", fontsize=12.5, color=NAVY, fontweight="bold", linespacing=1.15)
        if i == 0:
            xx = np.linspace(0, 1, 60); yy = 0.25 + 0.55 * xx ** 2
            ax.plot(x + 0.25 + xx * 2.3, 0.6 + yy * 1.7, color=NAVY, lw=2.2)
            ax.plot([x + 0.25, x + 2.55], [2.05, 2.05], color=RED, ls="--", lw=1.6)
            ax.text(x + 2.55, 2.2, "32 C", ha="right", fontsize=11, color=RED)
            box(ax, x + 0.25, 0.25, 2.35, 0.35, "P(fail) if nothing done", fs=12, fc=LIGHT, ec=MID)
        elif i == 1:
            for j, wt in enumerate([0.5, 0.3, 0.15, 0.05]):
                ax.text(x + 0.2, 2.55 - j * 0.38, f"W{j+1}", fontsize=11, color=NAVY, va="center")
                ax.add_patch(Rectangle((x + 0.65, 2.45 - j * 0.38), 1.9 * wt / 0.5, 0.2, fc=ORANGE if j == 0 else MID, ec="none"))
            box(ax, x + 0.2, 0.3, 2.45, 0.75, "technician note\n+ Jev bars", fs=11, fc=LIGHT, ec=MID)
        elif i == 2:
            box(ax, x + 0.25, 1.5, 2.35, 0.7, "PROBE", fs=15, bold=True, fc=ORANGE, ec=ORANGE, tc="white")
            ax.text(x + 0.25, 1.15, "reason: worlds disagree;\nsmall safe test splits them", fontsize=12, color=GREY, va="top")
            box(ax, x + 0.25, 0.25, 2.35, 0.35, "guard: ALLOW", fs=12, fc=LIGHT, ec=MID)
        else:
            xx = np.linspace(0, 1, 40)
            for k, c in zip([0.5, 0.3, 0.15], [MID, "#9FB0CF", NAVY]):
                ax.fill_between(x + 0.25 + xx * 2.3, 1.1 + 0.5 * xx - k * xx, 1.1 + 0.5 * xx + k * xx * 0.9, color=c, alpha=0.5, lw=0)
            ax.add_patch(Rectangle((x + 0.25, 0.35), 2.35, 0.08, fc=MID, ec="none"))
            ax.add_patch(plt.Circle((x + 1.5, 0.39), 0.11, fc=ORANGE, ec="none"))
            ax.text(x + 0.25, 0.6, "setpoint slider", fontsize=10.5, color=GREY)
    return save(f, "demo_panels")


def fig_repro(w=5.9, h=4.7):
    f, ax = newfig(w, h)
    ax.add_patch(Rectangle((0.3, 2.2), 2.2, 2.2, fc="white", ec=NAVY, lw=2.5))
    for dx, dy in [(0.45, 3.85), (1.8, 3.85), (0.45, 2.35)]:
        ax.add_patch(Rectangle((0.3 + dx - 0.3, dy - 0.0), 0.35, 0.35, fc="white", ec=GREY, lw=1.5, ls="--"))
    tbd(ax, 1.4, 3.3, "[TBD]\nrepo QR", fs=14)
    ax.text(2.85, 3.3, "GitHub repo\n(link + QR)", fontsize=14, color=NAVY, fontweight="bold", va="center")
    box(ax, 0.1, 0.25, 5.7, 1.5, "", fc="#1B2230", ec="#1B2230")
    ax.text(0.3, 1.45, "$ ", fontsize=13, color=ORANGE, fontfamily="monospace", va="center", fontweight="bold")
    tbd(ax, 1.75, 1.45, "[TBD] repro command", fs=12)
    ax.text(0.3, 0.75, "CPU only. Cached LLM answers replay offline.", fontsize=11.5, color="#C9D1E0", va="center")
    return save(f, "repro")


def fig_workflow(w=12.1, h=4.1):
    f, ax = newfig(w, h)
    labels = ["Logs + events\nsite topology", "PCMCI+\ncandidate graphs", "Rival worlds\nridge + AR noise", "Intervention\nrollouts", "Validate final\naction or flag"]
    for i, label in enumerate(labels):
        x = .1 + i * 2.42
        box(ax, x, 2.1, 2.2, 1.05, label, fs=12, bold=True)
        if i < 4:
            arrow(ax, (x + 2.2, 2.62), (x + 2.42, 2.62))
    ax.text(.1, 1.55, "Weighted risk: every world. Worst-risk / no-harm: worlds weighted >=5%.", fontsize=13, color=NAVY)
    ax.text(.1, 1.05, "Optional margin increase must pass the same checks. Otherwise retain the validated action.", fontsize=12, color=DARK)
    ax.text(.1, .55, "DECIDE = model checks passed; UNVERIFIED = best guess; ABSTAIN = no action.", fontsize=12, color=ORANGE)
    return save(f, "workflow")


def make_figures():
    summ, hyd, models = load_results()
    builders = {
        "rival_worlds": (fig_rival_worlds, (5.9, 4.7)),
        "workflow": (fig_workflow, (12.1, 4.1)),
        "plant": (fig_plant, (5.9, 4.7)),
        "bench_bars": (lambda: fig_bench(summ), (7.3, 4.7)),
        "real_hydraulic": (lambda: fig_hydraulic(hyd), (7.3, 4.7)),
        "demo_panels": (fig_demo, (12.1, 4.1)),
    }
    needed = {s["fig"]["name"] for s in parse_content() if s["fig"] and s["fig"]["name"] != "none"}
    figs = {name: (builders[name][0](), builders[name][1]) for name in needed}
    live = FIGS / "app_live.png"
    if live.exists():  # real Streamlit screenshot replaces the wireframe
        from PIL import Image
        iw, ih = Image.open(live).size
        sc = min(7.35 / iw, 4.7 / ih)
        figs["demo_panels"] = (live, (iw * sc, ih * sc))
    return figs


# ----------------------------------------------------------------------------- content parser
def parse_content():
    txt = (DECK / "content.md").read_text(encoding="utf-8")
    slides = []
    for blk in re.split(r"(?m)^## Slide ", txt)[1:]:
        head, *rest = blk.split("\n")
        blk_end = "\n".join(rest)
        blk_end = re.split(r"\n---\n", blk_end)[0]
        parts = [p.strip() for p in head.split("|", 2)]
        num, layout, title = int(parts[0]), parts[1], parts[2]
        s = dict(num=num, layout=layout, title=title, bullets=[], fig=None, figspec="", notes="")
        mode = None
        for ln in blk_end.split("\n"):
            if ln.startswith("- "):
                s["bullets"].append(ln[2:].strip()); mode = None
            elif ln.startswith("FIG:"):
                p = [x.strip() for x in ln[4:].split("|")]
                s["fig"] = dict(name=p[0], caption=p[1] if len(p) > 1 else "", source=p[2] if len(p) > 2 else "")
                mode = None
            elif ln.startswith("FIGSPEC:"):
                mode = None
            elif ln.startswith("NOTES:"):
                s["notes"] = ln[6:].strip(); mode = "n"
            elif mode == "n" and ln.strip():
                s["notes"] += " " + ln.strip()
        slides.append(s)
    return slides


# ----------------------------------------------------------------------------- pptx helpers
TOKEN = re.compile(r"(\*\*.+?\*\*|==.+?==|\[(?:TBD|Project ID)[^\]]*\])")


def add_runs(p, text, size, color=DARK, bold=False, italic=False):
    text = re.sub(r"(?<![\w\]\)])-(?=\d)", "−", text)
    for part in TOKEN.split(text):
        if not part:
            continue
        r = p.add_run()
        f = r.font
        f.size = Pt(size); f.name = "Calibri"; f.italic = italic
        f.color.rgb = rgb(color); f.bold = bold
        if part.startswith("**"):
            r.text = part[2:-2]; f.bold = True
        elif part.startswith("=="):
            r.text = part[2:-2]; f.color.rgb = rgb(ORANGE); f.bold = True
        elif part.startswith("[TBD") or part.startswith("[Project"):
            r.text = part; f.bold = True; f.color.rgb = rgb("#9A4A00")
            rPr = r._r.get_or_add_rPr()
            hl = etree.SubElement(rPr, qn("a:highlight"))
            c = etree.SubElement(hl, qn("a:srgbClr")); c.set("val", "FFE08A")
            # highlight must come after fill but before latin; move
            lat = rPr.find(qn("a:latin"))
            if lat is not None:
                rPr.remove(hl); lat.addprevious(hl)
        else:
            r.text = part


def tri_bullet(p, color=ORANGE):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "342900"); pPr.set("indent", "-342900")
    for tag, attrs in (("a:buClr", None), ("a:buSzPct", {"val": "75000"}), ("a:buFont", {"typeface": "Arial"}), ("a:buChar", {"char": "▶"})):
        el = etree.SubElement(pPr, qn(tag))
        if tag == "a:buClr":
            c = etree.SubElement(el, qn("a:srgbClr")); c.set("val", color.lstrip("#"))
        else:
            for k, v in attrs.items():
                el.set(k, v)


def tb(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    return s, tf


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, lw=1.5, dash=False):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line); s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = 4
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


W, H = 13.333, 7.5


def chrome(slide, title, num):
    rect(slide, 0, 0, W, 1.0, NAVY)
    rect(slide, 0, 1.0, W, 0.05, ORANGE)
    _, tf = tb(slide, 0.6, 0.0, 12.1, 1.0, MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    add_runs(p, title, 30, "#FFFFFF", bold=True)
    footer(slide, num)


def footer(slide, num):
    y, h = 7.12, 0.38
    rect(slide, 0, y, 3.6, h, NAVY)
    rect(slide, 3.6, y, W - 3.6 - 1.0, h, LIGHT)
    rect(slide, W - 1.0, y, 1.0, h, NAVY)
    for (x, w, text, col, al) in ((0, 3.6, AUTHOR, "#FFFFFF", PP_ALIGN.LEFT), (3.6, W - 4.6, SHORT_TITLE, NAVY, PP_ALIGN.CENTER),
                                  (W - 1.0, 1.0, str(num), "#FFFFFF", PP_ALIGN.CENTER)):
        _, tf = tb(slide, x + 0.1, y, w - 0.2, h, MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]; p.alignment = al
        add_runs(p, text, 13, col)


def bullets(slide, items, x, y, w, h, size=20, lead=False):
    _, tf = tb(slide, x, y, w, h)
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(14)
        add_runs(p, t, size, DARK)
        tri_bullet(p)
    return tf


def add_figure(slide, figs, fg, x, y, w, h, cap=True):
    from PIL import Image
    path, _ = figs[fg["name"]]
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px = x + (w - pw) / 2
    s = slide.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(pw), Inches(ph))
    s.name = fg["name"]
    if fg["name"] == "demo_panels" and str(path).endswith("app_live.png"):
        s.line.color.rgb = rgb(MID); s.line.width = Pt(1.5)
    s._element.nvPicPr.cNvPr.set("descr", fg["caption"])
    cy = y + ph + 0.03
    if fg["caption"]:
        _, tf = tb(slide, x, cy, w, 0.4)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        add_runs(p, fg["caption"], 12.5, GREY)
    if fg["source"] and fg["source"].lower() not in ("none", "no data file"):
        _, tf = tb(slide, 4.5, 6.82, 8.23, 0.28)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
        add_runs(p, "Source: " + fg["source"], 10.5, GREY)


def sldnotes(slide, s):
    if s["notes"]:
        slide.notes_slide.notes_text_frame.text = s["notes"]


# ----------------------------------------------------------------------------- slide builders
def build_title(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    rect(sl, 0, 0, W, 1.45, NAVY); rect(sl, 0, 1.45, W, 0.06, ORANGE)
    _, tf = tb(sl, 0.6, 0.15, 12.1, 1.15, MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, "SpectoV National Hackathon (SNH'26)", 32, "#FFFFFF", bold=True)
    p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
    add_runs(p, "AI Track  ·  Challenge SNH-AI-01", 22, "#FFFFFF")
    b = list(s["bullets"])
    DY = 0.6
    first = s["num"] == 1
    _, tf = tb(sl, 0.8, 2.3 + DY, 11.7, 1.2, MSO_ANCHOR.MIDDLE); p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, s["title"], 56, NAVY, bold=True)
    _, tf = tb(sl, 0.8, 3.55 + DY, 11.7, 0.7); p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, b[0], 30, ORANGE)
    y = 4.35 + DY
    if first:
        rows = b[2:]
    else:
        mid = [r for r in b[1:-1]]
        for r in mid:
            _, tf = tb(sl, 0.8, y, 11.7, 0.5); p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            if r.lower().startswith("questions"):
                add_runs(p, r, 36, NAVY, bold=True); y += 0.75
            else:
                add_runs(p, r, 22, GREY); y += 0.5
        rows = b[-1:]
        y += 0.2
    tw = 8.2; tx = (W - tw) / 2; ty = y + 0.2
    tbl = sl.shapes.add_table(len(rows), 1, Inches(tx), Inches(ty), Inches(tw), Inches(0.55 * len(rows))).table
    tbl.first_row = False; tbl.horz_banding = False
    tbl.columns[0].width = Inches(tw)
    for i, r in enumerate(rows):
        c = tbl.cell(i, 0); c.fill.background()
        c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        add_runs(c.text_frame.paragraphs[0], r, 20, DARK)
        tbl.rows[i].height = Inches(0.55)
    sid = tbl._tbl.tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    rect(sl, tx, ty - 0.03, tw, 0.025, NAVY)
    rect(sl, tx, ty + 0.55 * len(rows) + 0.03, tw, 0.025, NAVY)
    sldnotes(sl, s)
    return sl


def build_section(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    rect(sl, W / 2 - 1.5, 2.55, 3.0, 0.08, ORANGE)
    _, tf = tb(sl, 0.8, 2.8, 11.7, 1.3, MSO_ANCHOR.MIDDLE); p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, s["title"], 48, NAVY, bold=True)
    _, tf = tb(sl, 0.8, 4.15, 11.7, 0.6); p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    add_runs(p, s["bullets"][0] if s["bullets"] else "", 22, GREY)
    footer(sl, s["num"])
    sldnotes(sl, s)
    return sl


def build_bullets(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(sl, s["title"], s["num"])
    fg = s["fig"]
    n = len(s["bullets"])
    size = 22 if n <= 5 and not fg else 20
    if fg:
        fw, fh = figs[fg["name"]][1]
        add_figure(sl, figs, fg, 12.73 - fw, 1.4, fw, fh)
        bullets(sl, s["bullets"], 0.6, 1.5, 12.73 - fw - 0.6 - 0.3, 5.1, size=20 if fw < 6.5 else 19)
    else:
        bullets(sl, s["bullets"], 1.4, 1.7, 10.5, 5.0, size=30)
        # decorative number-free side marker: none; outline slide only
    sldnotes(sl, s)
    return sl


def build_figure(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(sl, s["title"], s["num"])
    fg = s["fig"]; fw, fh = figs[fg["name"]][1]
    b = s["bullets"]
    if fw > 10:  # wide figure: lead line above
        r = rect(sl, 0.6, 1.3, 12.13, 0.8, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        r.adjustments[0] = 0.15
        _, tf = tb(sl, 0.8, 1.3, 11.8, 0.8, MSO_ANCHOR.MIDDLE); p = tf.paragraphs[0]
        add_runs(p, " ".join(b), 19, NAVY, italic=False)
        add_figure(sl, figs, fg, 0.6, 2.2, 12.13, fh * 12.13 / 12.1)
    else:
        add_figure(sl, figs, fg, 12.73 - fw, 1.45, fw, fh)
        bullets(sl, b, 0.6, 1.5, 12.73 - fw - 0.6 - 0.3, 5.1, size=17 if (fw >= 7 and len(b) >= 5) else 19)
    sldnotes(sl, s)
    return sl


def build_cards(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(sl, s["title"], s["num"])
    cards = [b.split("::", 1) for b in s["bullets"]]
    n = len(cards)
    if n == 4:
        cols, rows_ = 2, 2
    elif n in (5, 6):
        cols, rows_ = 3, 2
    else:
        cols, rows_ = n, 1
    gx, gy = 0.35, 0.35
    cw = (12.13 - gx * (cols - 1)) / cols
    ch = (5.3 - gy * (rows_ - 1)) / rows_ if rows_ > 1 else 3.9
    for i, (t, body) in enumerate(cards):
        r_, c_ = divmod(i, cols)
        x, y = 0.6 + c_ * (cw + gx), (1.45 if rows_ > 1 else 1.9) + r_ * (ch + gy)
        rr = rect(sl, x, y, cw, ch, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE); rr.adjustments[0] = 0.05
        _, tf = tb(sl, x + 0.25, y + 0.2, cw - 0.5, ch - 0.4)
        p = tf.paragraphs[0]; p.space_after = Pt(8)
        add_runs(p, t.strip(), 18 if rows_ > 1 else 22, ORANGE if n == 4 else NAVY, bold=True)
        p = tf.add_paragraph()
        body = body.strip()
        big = rows_ > 1 and len(body) < 40
        add_runs(p, body, 30 if big else 22 if rows_ > 1 else 22, NAVY if big else DARK, bold=big)
    sldnotes(sl, s)
    return sl


def build_table(prs, s, figs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(sl, s["title"], s["num"])
    rows = [[c.strip() for c in b.split("|")] for b in s["bullets"]]
    ncol = len(rows[0])
    rows = [(r + [""] * ncol)[:ncol] for r in rows]
    fs = 17 if ncol >= 5 else (20 if s["layout"] == "table" else 17)
    if s["layout"] == "checklist" and len(rows) > 7:
        fs = 16.5
    widths = {2: [3.6, 8.53], 3: [3.9, 4.2, 4.03], 4: [4.3, 2.0, 3.4, 2.43],
              5: [4.3, 1.8, 1.4, 2.4, 2.23]}[ncol]
    rh = 0.66 if s["layout"] == "table" else 0.57
    gt = sl.shapes.add_table(len(rows), ncol, Inches(0.6), Inches(1.4), Inches(12.13), Inches(rh * len(rows)))
    t = gt.table
    for j, wd in enumerate(widths):
        t.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, txt in enumerate(r):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.12)
            c.margin_top = c.margin_bottom = Inches(0.05)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else ("#FFFFFF" if i % 2 else LIGHT))
            p = c.text_frame.paragraphs[0]
            c.text_frame.word_wrap = True
            add_runs(p, txt, fs, "#FFFFFF" if i == 0 else DARK, bold=(i == 0 or j == 0))
    sldnotes(sl, s)
    return sl


BUILD = dict(title=build_title, section=build_section, bullets=build_bullets, figure=build_figure, cards=build_cards,
             table=build_table, checklist=build_table)


def main():
    figs = make_figures()
    slides = parse_content()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for s in slides:
        BUILD[s["layout"]](prs, s, figs)
    prs.core_properties.title = "CausalTwin: Robust Decisions (SNH'26 AI track)"
    prs.core_properties.author = AUTHOR
    prs.save(OUT)
    print("saved", OUT, len(slides), "slides")
    if "--render" in sys.argv:
        render()


def render():
    rd = DECK / "render"
    rd.mkdir(exist_ok=True)
    for old in rd.glob("*.png"):
        old.unlink()
    pdf = DECK / "SNH26_CausalTwin.pdf"
    ps = DECK / "_render.ps1"
    ps.write_text(
        f"""$p = New-Object -ComObject PowerPoint.Application
$pres = $p.Presentations.Open('{OUT}', -1, 0, 0)
$pres.SaveAs('{pdf}', 32)
$i = 1
foreach ($s in $pres.Slides) {{ $s.Export(('{rd}\\s' + $i.ToString('00') + '.png'), 'PNG', 1600, 900); $i++ }}
$pres.Close(); $p.Quit()
""", encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps)], check=True)
    print("rendered to", rd, "and", pdf)


if __name__ == "__main__":
    main()
