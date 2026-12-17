"""Figures for the status-update slides, one style for every experiment.

    python make_slide_figures.py      # writes fig/*.png next to this file

Every closed-loop figure has three panels (F1-VLA | mimic-video | LDA-1B),
the same model colours, the control in grey with a dashed line at its level,
Wilson 95% intervals, and above each bar its success rate and the paired
difference to the control (or "n.s." when the paired test is not significant).
Numbers are copied from the result documents of the three repositories (see
../figures/make_figures.py and ../thesis.md for the source of each); the
significance flags are the paired tests reported there.
"""

from __future__ import annotations

import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)

INK, SOFT, GRID, CTRL = "#1F2430", "#5B6170", "#E4E5E1", "#A9ADB4"
COL = {"F1-VLA": "#D9822B", "mimic-video": "#B03A5B", "LDA-1B": "#5E4FA2"}
BENCH = {"F1-VLA": "Bridge", "mimic-video": "Bridge", "LDA-1B": "RoboCasa"}

plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 15, "text.color": INK,
    "axes.edgecolor": SOFT, "axes.labelcolor": SOFT, "xtick.color": INK, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "axes.titlesize": 18, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14,
    "figure.facecolor": "#FAFAF7", "axes.facecolor": "#FAFAF7", "savefig.facecolor": "#FAFAF7",
    "figure.dpi": 120,
})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def bars(ax, model, ctrl, rows, title=None, ymax=76):
    """ctrl = (label, k, n); rows = (label, k, n, significant[, (ck, cn) own control])."""
    color = COL[model]
    ck0, cn0 = ctrl[1], ctrl[2]
    allrows = [(ctrl[0], ck0, cn0, None)] + list(rows)
    for i, r in enumerate(allrows):
        lab, k, n, sig = r[:4]
        p = 100 * k / n
        lo, hi = wilson(k, n)
        is_ctrl = i == 0
        face = CTRL if is_ctrl else color
        alpha = 1.0 if (is_ctrl or sig) else 0.38
        ax.bar(i, p, width=0.66, color=face, alpha=alpha, zorder=2)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK, capsize=4, lw=1.2, zorder=3)
        top = hi + 2
        ax.text(i, top + 6.5, f"{p:.0f}%", ha="center", va="bottom", fontsize=16, fontweight="bold")
        if not is_ctrl:
            ck, cn = r[4] if len(r) > 4 else (ck0, cn0)
            d = 100 * (k / n - ck / cn)
            ax.text(i, top, f"{d:+.0f} pp".replace("-", "−") if sig else "n.s.", ha="center", va="bottom", fontsize=13,
                    color=INK if sig else SOFT, fontstyle="normal" if sig else "italic")
            if len(r) > 4:  # subset with its own control: black tick at that level
                ax.plot([i - 0.33, i + 0.33], [100 * ck / cn] * 2, color=INK, lw=2.5, zorder=4)
    ax.axhline(100 * ck0 / cn0, color=SOFT, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(range(len(allrows)), [r[0] for r in allrows], fontsize=13.5)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.set_xlim(-0.6, len(allrows) - 0.4)
    ax.set_title(title or f"{model}  ({cn0} ep.)", color=color)


def three(name, panels, widths=None, height=5.6):
    fig, axes = plt.subplots(1, 3, figsize=(16, height), gridspec_kw={"width_ratios": widths or [1, 1, 1]})
    for ax, p in zip(axes, panels):
        bars(ax, *p)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# --- Q1, Experiment 1: remove or replace the forecast ------------------------
def q1_needed():
    three("q1_exp1", [
        ("F1-VLA", ("deployed", 140, 288), [
            ("tokens\nremoved", 100, 288, True), ("other\nepisode", 144, 288, False),
            ("task\naverage", 139, 288, False)]),
        ("mimic-video", ("deployed", 46, 96), [
            ("zeroed", 0, 96, True), ("other\nepisode", 0, 96, True), ("task\naverage", 0, 96, True)]),
        ("LDA-1B", ("deployed\n(no forecast)", 67, 150), [("forecast\nswitched on", 62, 150, False)]),
    ], widths=[4, 4, 2.4])


# --- Q2, Experiment 6: forecast from another episode / task / scene ----------
def q2_content():
    three("q2_exp6", [
        ("F1-VLA", ("own", 124, 288), [
            ("other\nepisode", 131, 288, False), ("other\ntask", 78, 216, False, (73, 216)),
            ("other\nscene", 125, 288, False), ("oracle:\nreal future", 123, 288, False)]),
        ("mimic-video", ("own", 46, 96), [
            ("other\nepisode", 18, 96, True), ("other\ntask", 8, 72, True, (25, 72)),
            ("other\nscene", 0, 96, True), ("oracle:\nreal future", 44, 96, False)]),
        ("LDA-1B", ("own", 62, 150), [
            ("other\nscene", 56, 150, False), ("other\ninstr.", 62, 150, False),
            ("unrelated\n(milk task)", 57, 150, False), ("oracle:\nreal future", 52, 150, False)]),
    ])


# --- Q3, Experiment 7: mistimed forecast / real frames -------------------------
def q3_timing():
    three("q3_exp7", [
        ("F1-VLA", ("own", 124, 288), [
            ("−2", 121, 288, False), ("−1", 128, 288, False), ("+1", 126, 288, False), ("+2", 124, 288, False),
            ("real\nnow", 129, 288, False)]),
        ("mimic-video", ("own", 46, 96), [
            ("−2", 1, 96, True), ("−1", 13, 96, True), ("+1", 13, 96, True), ("+2", 0, 96, True),
            ("real\nnow", 1, 96, True)]),
        ("LDA-1B", ("own", 62, 150), [
            ("−2", 66, 150, False), ("−1", 57, 150, False), ("+1", 56, 150, False), ("+2", 59, 150, False),
            ("real\nnow", 35, 150, True)]),
    ])


# --- Q4, Experiment 8: instruction vs forecast ---------------------------------
def q4_goal():
    cells = ["A · A", "A · B", "B · A", "B · B"]
    three("q4_exp8", [
        ("F1-VLA", (cells[0], 41, 96), [(cells[1], 42, 96, False), (cells[2], 0, 96, True), (cells[3], 0, 96, True)]),
        ("mimic-video", (cells[0], 46, 96), [(cells[1], 0, 96, True), (cells[2], 48, 96, False), (cells[3], 0, 96, True)]),
        ("LDA-1B", (cells[0], 62, 150), [(cells[1], 62, 150, False), (cells[2], 36, 150, True), (cells[3], 39, 150, True)]),
    ])


# --- Q5, Experiment 9: success vs latency --------------------------------------
def q5_compute():
    K = [0, 1, 2, 4, 8, 16]
    LAT = [0.82, 1.36, 1.89, 2.95, 5.09, 9.30]
    S = [43, 46, 47, 41, 30, 9]
    panels = [
        ("F1-VLA", 288, "forecast scales", [("1", 172.6, 143), ("2", 185.5, 136), ("4", 213.2, 140), ("6", 238.6, 143)], "4"),
        ("mimic-video", 96, "denoising steps", [(f"{k}", 1000 * l, s) for k, l, s in zip(K, LAT, S)], "1"),
        ("LDA-1B", 150, "forecast steps", [("none", 256.9, 67), ("1", 333.8, 57), ("4", 430.1, 62), ("16", 802.6, 63)], "none"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (model, n, what, pts, dep) in zip(axes, panels):
        c = COL[model]
        x = [p[1] / 1000 for p in pts]
        y = [100 * p[2] / n for p in pts]
        ci = [wilson(p[2], n) for p in pts]
        ax.fill_between(x, [a[0] for a in ci], [a[1] for a in ci], color=c, alpha=0.13, lw=0)
        ax.plot(x, y, "-", color=c, lw=2.5)
        for p, xi, yi in zip(pts, x, y):
            d = p[0] == dep
            ax.plot(xi, yi, "o", ms=13 if d else 9, color=c if d else "#FAFAF7", mec=c, mew=2.5, zorder=3)
            ax.annotate(p[0], (xi, yi), textcoords="offset points",
                        xytext=(0, 13), ha="center", fontsize=13, fontweight="bold" if d else "normal")
            if d:
                ax.annotate("deployed", (xi, yi), textcoords="offset points", xytext=(0, -30),
                            ha="center", fontsize=13, fontweight="bold", color=c)
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 20), [f"{v}%" for v in range(0, 81, 20)])
        ax.set_xlabel("seconds per decision" + (" (log scale)" if model == "mimic-video" else ""))
        if model == "mimic-video":
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
            ax.minorticks_off()
        ax.margins(x=0.12)
        ax.set_title(f"{model}  ·  {what}", color=c)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "q5_exp9.png")
    plt.close(fig)


# --- Q6, Experiment 11: trained without forecasting ------------------------------
def q6_training():
    three("q6_exp11", [
        ("F1-VLA", ("with forecast\nloss", 140, 288), [("without\n(action only)", 139, 288, False)]),
        ("mimic-video", ("Bridge video\nfinetune", 46, 96), [("no Bridge\nvideo finetune", 1, 96, True)]),
        ("LDA-1B", ("co-trained\n100k", 24, 150), [
            ("co-trained,\nforecast on", 28, 150, False), ("action only\n100k", 42, 150, True),
            ("action only\n25k", 34, 150, False)]),
    ], widths=[2.4, 2.4, 4.4])


# --- Q7, Experiment 10 pilot: object displaced mid-episode (F1 only so far) -------
def q7_adapt():
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars(ax, "F1-VLA", ("no\nshift", 49, 96), [
        ("step 8\n3 cm", 38, 96, False), ("step 8\n6 cm", 24, 96, True),
        ("step 16\n3 cm", 45, 96, False), ("step 16\n6 cm", 39, 96, True)],
        title="F1-VLA  ·  pilot, seed 0, 96 episodes")
    fig.tight_layout()
    fig.savefig(OUT / "q7_exp10_pilot.png")
    plt.close(fig)


# --- Representation, Experiments 4-5 ---------------------------------------------
def rep_probing():
    """Experiment 4 with intervals (probe_ci.py, 2026-12-15): corrected ridge
    probe, cross-fitted so every episode is held out once (4 folds by
    episode, 5 repeats), gain over the constant predictor, 95% CI by
    bootstrap over episodes. Third bar = the same probe fed the robot's TRUE
    current pose instead of hidden states. LDA-1B: 48 episodes (2026-12-17)."""
    labels = ["F1-VLA", "mimic-video", "LDA-1B"]
    vals = [[(5.0, -0.1, 9.6), (-0.0, -0.2, 0.2), (0.4, -1.2, 1.9)],
            [(-0.1, -4.9, 3.9), (0.0, -0.2, 0.3), (0.5, -1.1, 1.8)],
            [(86.3, 82.8, 88.8), (70.1, 64.8, 74.3), (68.9, 60.2, 75.8)]]
    alphas = [1.0, 0.55]
    names = ["current pose, from hidden states", "future pose change, from hidden states",
             "future pose change, from the true current pose (no model)"]
    cols = [COL["F1-VLA"], COL["mimic-video"], COL["LDA-1B"]]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.26
    for i in range(3):
        for j in range(3):
            x = i + (j - 1) * w
            v, lo, hi = vals[i][j]
            if j < 2:
                ax.bar(x, v, w * 0.95, color=cols[i], alpha=alphas[j], zorder=2, edgecolor="none")
            else:
                ax.bar(x, v, w * 0.95, color="#FAFAF7", edgecolor=CTRL, hatch="///", lw=1.2, zorder=2)
            ax.plot([x, x], [lo, hi], color=INK, lw=1.3, zorder=3)
            t = "0%" if round(v) == 0 else f"{v:+.0f}%".replace("-", "\u2212")
            ax.text(x, max(hi, 0) + 2.5, t, ha="center", va="bottom", fontsize=13,
                    color=SOFT if j == 2 else INK)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(range(3), labels)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylim(-10, 100)
    ax.set_ylabel("gain over constant predictor")
    for j in range(2):
        ax.bar(0, 0, color=SOFT, alpha=alphas[j], label=names[j])
    ax.bar(0, 0, color="#FAFAF7", edgecolor=CTRL, hatch="///", label=names[2])
    ax.legend(frameon=False, loc="upper left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "rep_exp4.png")
    plt.close(fig)


# --- Q2b, Experiment 2: action shift at single decisions ---------------------------
def q2b_shift():
    """Change of the action when only the forecast is replaced (same state,\n    observation and action noise), % of the action's norm; mean and 95% CI.\n    Grey = another action-noise draw, the reference for 'a lot'."""
    panels = [
        ("F1-VLA", [("own\nresample", 0.26, 0.24, 0.29), ("oracle", 0.26, 0.24, 0.28),
                    ("other\nepisode", 0.26, 0.24, 0.28), ("real\nnow", 0.26, 0.24, 0.29)], ("other\nnoise", 79.0, 76.5, 81.4)),
        ("mimic-video", [("own\nresample", 8.4, 7.6, 9.3), ("oracle", 10.4, 9.4, 11.7),
                         ("other\nepisode", 13.7, 12.3, 15.2), ("real\nnow", 26.4, 24.8, 28.0)], ("other\nnoise", 26.1, 25.2, 27.0)),
        ("LDA-1B", [("own\nforecast", 0.22, 0.20, 0.25), ("oracle", 0.29, 0.25, 0.33),
                    ("other\nepisode", 0.50, 0.41, 0.61), ("real\nnow", 0.65, 0.58, 0.72)], ("other\nnoise", 1.58, 1.47, 1.71)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, (model, rows, ref) in zip(axes, panels):
        c = COL[model]
        allr = rows + [ref]
        for i, (lab, m, lo, hi) in enumerate(allr):
            col = CTRL if i == len(allr) - 1 else c
            ax.plot([i, i], [lo, hi], color=INK, lw=1.2, zorder=2)
            ax.plot(i, m, "o", ms=13, color=col, zorder=3)
            ax.text(i, hi * 1.45, f"{m:g}%", ha="center", va="bottom", fontsize=16, fontweight="bold")
        ax.axhline(ref[1], color=SOFT, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.1, 400)
        ax.set_yticks([0.1, 1, 10, 100], ["0.1%", "1%", "10%", "100%"])
        ax.minorticks_off()
        ax.set_xticks(range(len(allr)), [r[0] for r in allr], fontsize=13.5)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.set_xlim(-0.6, len(allr) - 0.4)
        ax.set_title(model, color=c)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "q2b_exp2.png")
    plt.close(fig)


if __name__ == "__main__":
    q1_needed(); q2_content(); q3_timing(); q4_goal(); q5_compute(); q6_training(); q7_adapt(); rep_probing(); q2b_shift()
    print(sorted(p.name for p in OUT.glob("*.png")))
