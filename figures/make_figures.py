"""Rebuilds every figure of the thesis from the numbers reported in the three
model repositories (source file given next to each block).

    python make_figures.py        # writes fig_*.png next to this file

No raw data is read: the numbers are copied from the result documents, so the
figures can be rebuilt even if the cluster's scratch storage is gone.
"""

from __future__ import annotations

import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = pathlib.Path(__file__).resolve().parent
C = {"f1": "#3b6fb6", "mimic": "#d9822b", "lda": "#3f9b6b", "base": "#8a8f98", "bad": "#c0392b", "ink": "#22262b"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def success_bars(ax, rows, color, title):
    """rows: (label, successes, n, is_baseline)"""
    for i, (label, k, n, is_base) in enumerate(rows):
        p = 100 * k / n
        lo, hi = wilson(k, n)
        ax.bar(i, p, color=C["base"] if is_base else color, width=0.68)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=C["ink"], capsize=3, lw=1)
        ax.text(i, hi + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0, 75)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Experiment 1
# F1-VLA eval/bridge/experiment1_ablation/README.md; mimic-video
# eval/bridge/experiment1_ablation/README.md (closed-loop table, rerun
# baseline); LDA-1B eval/robocasa/RESULTS.md (seeded rerun).
def exp1():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [4, 6, 2.2]})
    success_bars(axes[0], [("baseline", 140, 288, True), ("tokens\nremoved", 100, 288, False),
                           ("wrong-episode\nforecast", 144, 288, False), ("task-average\nforecast", 139, 288, False)],
                 C["f1"], "F1-VLA (SimplerEnv Bridge, 288 episodes)")
    success_bars(axes[1], [("baseline", 46, 96, True), ("zeros", 0, 96, False), ("task-average\ncontext", 0, 96, False),
                           ("other clip\n(coherent)", 0, 96, False), ("per-step\nshuffle", 0, 96, False),
                           ("episode's first\ncontext, frozen", 0, 96, False)],
                 C["mimic"], "mimic-video (SimplerEnv Bridge, 96 episodes)")
    success_bars(axes[2], [("forecast off\n(default)", 67, 150, True), ("forecast\non", 62, 150, False)],
                 C["lda"], "LDA-1B (RoboCasa, 150)")
    axes[0].set_ylabel("task success, % (Wilson 95% CI)")
    fig.suptitle("Experiment 1 — replace or remove the forecast, measure closed-loop success", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp1_ablation.png")


# ---------------------------------------------------------------- Experiment 2
# Same protocol for the three models (same observation, same action noise, only
# the forecast replaced): experiment2_oracle/README.md and
# exp2_oracle_summary.json of each repository. (label, mean, CI low, CI high,
# median), all in % of the norm of the reference action.
def exp2():
    panels = [
        ("F1-VLA: change vs. own-forecast action", C["f1"], [
            ("other action noise", 79.0, 76.5, 81.4, 76.4),
            ("own forecast, other seed", 0.26, 0.24, 0.29, 0.19),
            ("real future (+3)", 0.26, 0.24, 0.28, 0.19),
            ("current frame", 0.26, 0.24, 0.29, 0.19),
            ("other episode's frame", 0.26, 0.24, 0.28, 0.19)]),
        ("mimic-video: change vs. own-forecast action", C["mimic"], [
            ("other decoder noise", 26.1, 25.2, 27.0, 25.2),
            ("own forecast, other seed", 8.4, 7.6, 9.3, 4.3),
            ("real future (56 frames)", 10.4, 9.4, 11.7, 5.6),
            ("current frame repeated", 26.4, 24.8, 28.0, 17.2),
            ("other episode's future", 13.7, 12.3, 15.2, 6.0)]),
        ("LDA-1B: change vs. deployed action (no forecast)", C["lda"], [
            ("other action noise", 1.58, 1.47, 1.71, 0.90),
            ("own forecast", 0.22, 0.20, 0.25, 0.14),
            ("real future (+16)", 0.29, 0.25, 0.33, 0.13),
            ("current frame", 0.65, 0.58, 0.72, 0.13),
            ("other episode's frame", 0.50, 0.41, 0.61, 0.15)]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 8.6), sharex=True)
    for ax, (title, col, rows) in zip(axes, panels):
        for i, (label, m, lo, hi, med) in enumerate(rows):
            c = C["base"] if i == 0 else col
            if lo is not None and hi > lo:
                ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(m, i, "o", ms=8, color=c, mec="white", mew=1.2, zorder=3)
            ax.plot(med, i, "o", ms=7, mfc="white", mec=c, mew=1.4, zorder=3 if med != m else 2)
            ax.text(250, i, f"{m:g}%", va="center", ha="right", fontsize=9, color=C["ink"])
        ax.set_yticks(range(5), [r[0] for r in rows])
        ax.set_ylim(4.6, -0.6)
        ax.set_xscale("log")
        ax.set_xlim(0.08, 300)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[2].set_xlabel("change of the action, % of its norm (log scale)\nfilled dot and number = mean, line = 95% CI, open dot = median")
    fig.suptitle("Experiment 2 \u2014 replace the forecast: how far does the action move?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp2_oracle.png")


# ---------------------------------------------------------------- Experiment 3
# experiment3_cost/README.md of each repository (median per decision).
def exp3():
    rows = [("F1-VLA, forecast removed", 160.6, C["base"]), ("F1-VLA (deployed)", 215.7, C["f1"]),
            ("LDA-1B (deployed, no forecast)", 254.7, C["lda"]), ("LDA-1B, forecast on", 428.2, C["lda"]),
            ("mimic-video, k=1 (deployed)", 1060.0, C["mimic"]), ("mimic-video, k=23", 10226.9, C["mimic"])]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    for i, (label, v, col) in enumerate(rows):
        ax.barh(i, v, color=col, height=0.62)
        ax.text(v * 1.08, i, f"{v:,.0f} ms", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(80, 40000)
    ax.set_xlabel("median latency per decision, ms (log scale)")
    ax.set_title("Experiment 3 — cost of one decision")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_exp3_cost.png")


# ---------------------------------------------------------------- Experiment 4
# experiment4_probing/README.md of each repository: gain of a probe over the
# best constant predictor on held-out episodes (ridge; MLP shown for LDA-1B).
def exp4():
    labels = ["F1-VLA\nridge", "mimic-video\nridge", "LDA-1B\nridge", "LDA-1B\nMLP"]
    current = [-254.2, -251.0, -229.0, 59.1]
    future = [-19.3, 0.6, 40.6, 65.7]
    cols = [C["f1"], C["mimic"], C["lda"], C["lda"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    w = 0.38
    for i in range(4):
        ax.bar(i - w / 2, current[i], w, color=cols[i])
        ax.bar(i + w / 2, future[i], w, color=cols[i], alpha=0.45, hatch="//", edgecolor="white")
        for x, v in ((i - w / 2, current[i]), (i + w / 2, future[i])):
            ax.text(x, v + (6 if v >= 0 else -6), f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=C["ink"], lw=1)
    ax.set_xticks(range(4), labels)
    ax.set_ylim(-300, 110)
    ax.set_ylabel("gain over a constant predictor, %")
    ax.bar(0, 0, color="#555", label="current pose")
    ax.bar(0, 0, color="#555", alpha=0.45, hatch="//", edgecolor="white", label="future pose (5 steps ahead)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Experiment 4 — can the end-effector pose be read from the hidden state?")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_exp4_probing.png")


# ---------------------------------------------------------------- Experiment 5
# experiment5_erasure/README.md of each repository (LEACE).
def exp5():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7))
    ax = axes[0]
    names, cols = ["F1-VLA", "mimic-video", "LDA-1B"], [C["f1"], C["mimic"], C["lda"]]
    before, after = [100.0, 100.0, 98.7], [1.3, 2.7, 55.3]
    w = 0.38
    for i in range(3):
        ax.bar(i - w / 2, before[i], w, color=cols[i])
        ax.bar(i + w / 2, after[i], w, color=cols[i], alpha=0.45, hatch="//", edgecolor="white")
        ax.text(i - w / 2, before[i] + 2, f"{before[i]:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + w / 2, after[i] + 2, f"{after[i]:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, 118)
    ax.set_ylabel("episode-identity accuracy, %")
    ax.set_title("Episode identity: before / after erasure (hatched)")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    rows = [("F1-VLA\nridge", -254.2, -257.0, C["f1"]), ("mimic-video\nridge", -251.4, -250.0, C["mimic"]),
            ("LDA-1B MLP\nepisode erased", 59.1, 56.9, C["lda"]), ("LDA-1B MLP\npose direction erased", 59.1, -11.4, C["lda"])]
    for i, (label, b, a, col) in enumerate(rows):
        ax.bar(i - w / 2, b, w, color=col)
        ax.bar(i + w / 2, a, w, color=col, alpha=0.45, hatch="//", edgecolor="white")
        for x, v in ((i - w / 2, b), (i + w / 2, a)):
            ax.text(x, v + (6 if v >= 0 else -6), f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=C["ink"], lw=1)
    ax.set_xticks(range(4), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(-300, 110)
    ax.set_ylabel("current-pose gain over constant, %")
    ax.set_title("Pose probe: before / after erasure (hatched)")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Experiment 5 — erase a concept from the hidden state, probe again", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp5_erasure.png")


# ------------------------------------------------------- LDA-1B camera viewpoint
# LDA-1B eval/robocasa/RESULTS.md, 2026-08-18.
def camera():
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    success_bars(ax, [("egocentric\n(as trained)", 24, 50, True), ("third-person", 0, 50, False)], C["lda"],
                 "LDA-1B on RoboCasa: camera viewpoint")
    ax.set_ylabel("task success, % (Wilson 95% CI)")
    save(fig, "fig_lda_camera_viewpoint.png")


# ---------------------------------------------------------------- Experiment 9
# mimic-video eval/bridge/experiment9_depth/README.md.
K_OL = [0, 1, 2, 4, 8, 16, 23, 30]
FOLLOW_FUTURE = [0.77, 0.79, 0.82, 0.87, 0.85, 0.84, 0.80, 0.76]
FOLLOW_OBS = [0.23, 0.22, 0.20, 0.13, 0.17, 0.18, 0.21, 0.26]
FUTURE_SPREAD = [9, 11, 15, 31, 50, 59, 61, 63]
ACTION_SPREAD = [3, 4, 6, 14, 19, 32, 32, 21]
FORECAST_ERR = [0.69, 0.69, 0.70, 0.74, 0.86, 0.95, 0.97, 0.99]
K_CL = [0, 1, 2, 4, 8, 16]
LAT = [0.82, 1.36, 1.89, 2.95, 5.09, 9.30]
SUCC = [43, 46, 47, 41, 30, 9]


def exp9_open():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = range(len(K_OL))
    ax = axes[0]
    ax.plot(x, FOLLOW_FUTURE, "o-", color=C["mimic"], label="future tokens swapped")
    ax.plot(x, FOLLOW_OBS, "s--", color=C["base"], label="observed tokens swapped (control)")
    ax.set_ylim(0, 1)
    ax.set_ylabel("how far the action follows the other seed (0–1)")
    ax.set_title("The decoder follows the imagined future")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax = axes[1]
    ax.plot(x, FUTURE_SPREAD, "o-", color=C["mimic"], label="imagined futures")
    ax.plot(x, ACTION_SPREAD, "s-", color=C["ink"], label="actions")
    ax.set_ylabel("difference across video seeds, %")
    ax.set_title("With depth, futures become seed-specific")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[2]
    ax.plot(x, FORECAST_ERR, "o-", color=C["bad"])
    ax.axhline(1.0, color=C["base"], ls="--", lw=1)
    ax.text(0, 1.005, "static scene", color=C["base"], fontsize=8.5, va="bottom")
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel("forecast error / error of a static scene")
    ax.set_title("Deeper forecasts are not closer to the truth")
    for ax in axes:
        ax.set_xticks(list(x), K_OL)
        ax.set_xlabel("denoising depth k (of 35; deployed k=1)")
        ax.axvline(1, color=C["mimic"], alpha=0.18, lw=8)
    fig.suptitle("Experiment 9, open loop — mimic-video, 16 real Bridge clips", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp9_open_loop.png")


def exp9_closed(extra_replan=None):
    """extra_replan: optional list of (label, successes, n) appended to the replanning panel."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    p = [100 * s / 96 for s in SUCC]
    ci = [wilson(s, 96) for s in SUCC]
    ax.errorbar(LAT, p, yerr=[[a - c[0] for a, c in zip(p, ci)], [c[1] - a for a, c in zip(p, ci)]],
                fmt="o-", color=C["mimic"], capsize=3, label="one video seed")
    for k, l, v in zip(K_CL, LAT, p):
        ax.annotate(f"k={k}", (l, v), textcoords="offset points", xytext=(6, 7), fontsize=8.5)
    lo, hi = wilson(47, 96)
    v = 100 * 47 / 96
    ax.errorbar([4 * 9.30], [v], yerr=[[v - lo], [hi - v]], fmt="D", color=C["ink"], capsize=3,
                label="k=16, action averaged over 4 video seeds")
    ax.annotate("k=16 × 4 seeds", (4 * 9.30, v), textcoords="offset points", xytext=(-78, 9), fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    ax.set_xlabel("latency per decision, s (log; open-loop measurement, H100)")
    ax.set_ylabel("task success, % (Wilson 95% CI)")
    ax.set_ylim(0, 70)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    ax.set_title("Success vs. latency: more generation does not buy success")
    rows = [("1", 0, 96, False), ("2", 0, 96, False), ("5\n(deployed)", 46, 96, True), ("10", 38, 96, False)]
    for label, k, n in (extra_replan or []):
        rows.append((label, k, n, False))
    success_bars(axes[1], rows, C["mimic"], "Replanning rate at k=1")
    axes[1].set_xlabel("actions executed per decision (of 15 planned)")
    fig.suptitle("Experiment 9, closed loop — mimic-video, 96 SimplerEnv Bridge episodes", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp9_closed_loop.png")


# -------------------------------------------------------------------- overview
def overview():
    """One row per model: deployed success and the cleanest content-removing test."""
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    rows = [("F1-VLA", C["f1"], 140, 288, 139, 288, "task-average forecast"),
            ("mimic-video", C["mimic"], 46, 96, 0, 96, "task-average context"),
            ("LDA-1B", C["lda"], 67, 150, 62, 150, "forecast switched on")]
    w = 0.38
    for i, (name, col, k0, n0, k1, n1, what) in enumerate(rows):
        for x, k, n, kw in ((i - w / 2, k0, n0, {}), (i + w / 2, k1, n1, {"alpha": 0.45, "hatch": "//", "edgecolor": "white"})):
            v = 100 * k / n
            lo, hi = wilson(k, n)
            ax.bar(x, v, w, color=col, **kw)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=C["ink"], capsize=3, lw=1)
            ax.text(x, hi + 2, f"{k}/{n}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), [f"{r[0]}\nhatched:\n{r[6]}" for r in rows])
    ax.set_ylim(0, 72)
    ax.set_ylabel("task success, % (Wilson 95% CI)")
    ax.bar(0, 0, color="#555", label="deployed policy")
    ax.bar(0, 0, color="#555", alpha=0.45, hatch="//", edgecolor="white", label="forecast changed (see axis label)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.set_title("Does changing the forecast change the outcome?")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_overview.png")


# ---------------------------------------------------------------- Experiment 8
# F1-VLA eval/bridge/experiment8_conflict/README.md (steps 0-1, mirror
# instruction, 1785 decisions; mean over episodes with 95% bootstrap interval)
def exp8():
    tasks = ["Carrot", "Eggplant", "Spoon", "Stack"]
    tok_seed = [(0.74, 0.71, 0.77), (0.67, 0.62, 0.72), (0.74, 0.71, 0.76), (0.71, 0.68, 0.74)]
    tok_instr = [(0.19, 0.17, 0.21), (0.17, 0.15, 0.19), (0.22, 0.20, 0.24), (0.19, 0.18, 0.21)]
    dist = {  # (mean, lo, hi) per task
        "instruction changed everywhere: d(BB, AA)": ([(1.971, 1.761, 2.178), (1.370, 1.265, 1.477), (2.003, 1.805, 2.204), (1.589, 1.381, 1.805)], C["base"]),
        "whole generation block from B: d(AB, AA)": ([(0.0053, 0.0046, 0.0063), (0.0052, 0.0045, 0.0060), (0.0043, 0.0039, 0.0047), (0.0035, 0.0033, 0.0037)], C["f1"]),
        "only forecast positions from B: d(ABf, AA)": ([(0.0064, 0.0039, 0.0099), (0.0046, 0.0036, 0.0060), (0.0034, 0.0030, 0.0039), (0.0029, 0.0028, 0.0031)], "#8fb0dc"),
        "noise floor, other forecast seed: d(AA2, AA)": ([(0.0048, 0.0038, 0.0063), (0.0046, 0.0036, 0.0061), (0.0034, 0.0031, 0.0037), (0.0029, 0.0027, 0.0031)], C["ink"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    w = 0.36
    for j, (vals, color, label) in enumerate([(tok_seed, C["ink"], "other sampling seed, same instruction"),
                                               (tok_instr, C["f1"], "other instruction, same seed")]):
        x = [i + (j - 0.5) * w for i in range(4)]
        m = [100 * v[0] for v in vals]
        ax.bar(x, m, width=w, color=color, label=label)
        ax.errorbar(x, m, yerr=[[100 * (v[0] - v[1]) for v in vals], [100 * (v[2] - v[0]) for v in vals]],
                    fmt="none", color="#666b73", capsize=2.5, lw=1)
    ax.set_xticks(range(4), tasks)
    ax.set_ylim(0, 100)
    ax.set_ylabel("forecast tokens that change, %")
    ax.set_title("The instruction changes the forecast\nless than resampling it does")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    w = 0.2
    for j, (label, (vals, color)) in enumerate(dist.items()):
        x = [i + (j - 1.5) * w for i in range(4)]
        m = [v[0] for v in vals]
        ax.bar(x, m, width=w, color=color, label=label)
        ax.errorbar(x, m, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                    fmt="none", color="#666b73", capsize=2, lw=1)
    ax.set_yscale("log")
    ax.set_ylim(0.001, 30)
    ax.set_xticks(range(4), tasks)
    ax.set_ylabel("change of the action chunk (log scale)")
    ax.set_title("The action follows the instruction;\na forecast made for another instruction moves it no more than noise")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Experiment 8, single decisions — F1-VLA, mirrored instruction, 1785 decisions on SimplerEnv Bridge",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp8_conflict.png")


# F1-VLA eval/bridge/experiment8_conflict/README.md (step 2, closed loop)
def exp8_closed():
    cells = ["instruction A\nforecast A\n(control)", "instruction A\nforecast B", "instruction B\nforecast A", "instruction B\nforecast B"]
    series = [("task A completed", [41, 42, 0, 0], C["base"]),
              ("moved A's object", [75, 73, 6, 6], C["f1"]),
              ("moved the other object", [1, 1, 40, 40], C["mimic"])]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    for j, (label, vals, color) in enumerate(series):
        x = [i + (j - 1) * w for i in range(4)]
        p = [100 * v / 96 for v in vals]
        ci = [wilson(v, 96) for v in vals]
        ax.bar(x, p, width=w, color=color, label=label)
        ax.errorbar(x, p, yerr=[[a - c[0] for a, c in zip(p, ci)], [c[1] - a for a, c in zip(p, ci)]],
                    fmt="none", color=C["ink"], capsize=2.5, lw=1)
        for xi, v, c in zip(x, vals, ci):
            ax.text(xi, c[1] + 1.5, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(4), cells, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("episodes of 96, % (Wilson 95% CI)")
    ax.set_title("The robot goes where the instruction it reads directly points;\nthe forecast's instruction does not redirect it")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Experiment 8, closed loop — F1-VLA, mirrored instruction B, 96 SimplerEnv Bridge episodes per cell",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp8_conflict_closed_loop.png")


# ------------------------------------------- Experiments 8 and 9, all models
# F1-VLA eval/bridge/experiment9_scales/README.md, mimic-video
# eval/bridge/experiment9_depth/README.md, LDA-1B
# eval/robocasa/closed_loop/RESULTS_exp8_exp9.md
def exp9_three():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    panels = [
        ("F1-VLA: forecast scales (Bridge, 288 ep.)", C["f1"], 288,
         [("1", 172.6, 143), ("2", 185.5, 136), ("4*", 213.2, 140), ("6", 238.6, 143)],
         [("1", 173.0, 128), ("2", 185.7, 137), ("6", 237.8, 133)], "ms"),
        ("mimic-video: denoising steps k (Bridge, 96 ep.)", C["mimic"], 96,
         [(f"k={k}" + ("*" if k == 1 else ""), 1000 * l, s) for k, l, s in zip(K_CL, LAT, SUCC)], None, "ms"),
        ("LDA-1B: forecast steps (RoboCasa, 150 ep.)", C["lda"], 150,
         [("none*", 256.9, 67), ("1", 333.8, 57), ("4", 430.1, 62), ("16", 802.6, 63)], None, "ms"),
    ]
    for ax, (title, color, n, pts, shifted, _u) in zip(axes, panels):
        x = [p[1] for p in pts]; y = [100 * p[2] / n for p in pts]
        ci = [wilson(p[2], n) for p in pts]
        ax.errorbar(x, y, yerr=[[a - c[0] for a, c in zip(y, ci)], [c[1] - a for a, c in zip(y, ci)]],
                    fmt="o-", color=color, capsize=3, label="positions matched" if shifted else None)
        for p, xi, yi in zip(pts, x, y):
            ax.annotate(p[0], (xi, yi), textcoords="offset points", xytext=(5, 6), fontsize=8.5)
        if shifted:
            xs = [p[1] for p in shifted]; ys = [100 * p[2] / n for p in shifted]
            ax.plot(xs, ys, "s--", color=color, alpha=0.5, label="action positions shifted")
            ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax.set_xscale("log")
        ticks = {"F1": [170, 190, 210, 240], "mi": [1000, 2000, 5000, 10000], "LD": [250, 400, 600, 800]}[title[:2]]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("latency per decision, ms (log, H100)")
        ax.set_ylim(0, 70)
    axes[0].set_ylabel("task success, % (Wilson 95% CI)")
    fig.suptitle("Experiment 9 — more forecast compute does not buy success in any of the three models (* = deployed)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp9_three_models.png")


# --------------------------------------- Experiment 9 replanning, all models
# F1-VLA eval/bridge/experiment9_scales/README.md (exec1/exec2 vs Exp 1
# baseline), mimic-video eval/bridge/experiment9_depth/README.md, LDA-1B
# eval/robocasa/closed_loop/RESULTS_exp8_exp9.md (n_action_steps 4/8/16 vs 12)
def exp9_replan_three():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [3, 5, 4]})
    lat_mimic = 1000 * LAT[1]
    panels = [
        ("F1-VLA (plan of 4; Bridge, 288 ep.)", C["f1"], 213.2,
         [(1, 95, 288, False), (2, 150, 288, False), (4, 140, 288, True)]),
        ("mimic-video (plan of 15, k=1; Bridge, 96 ep.)", C["mimic"], lat_mimic,
         [(1, 0, 96, False), (2, 0, 96, False), (5, 46, 96, True), (10, 38, 96, False)]),
        ("LDA-1B (plan of 16; RoboCasa, 150 ep.)", C["lda"], 430.1,
         [(4, 65, 150, False), (8, 56, 150, False), (12, 62, 150, True), (16, 54, 150, False)]),
    ]
    for ax, (title, color, lat, rows) in zip(axes, panels):
        bars = [(f"{e}{'*' if b else ''}\n{lat / e:.0f} ms/act", k, n, b) for e, k, n, b in rows]
        if title.startswith("mimic"):
            bars.append(("1, plan\nstep 5", 17, 96, False))
        success_bars(ax, bars, color, title)
        ax.title.set_fontsize(10)
        ax.set_xlabel("actions executed per decision\n(and inference time per executed action)")
    axes[0].set_ylabel("task success, % (Wilson 95% CI)")
    fig.suptitle("Experiment 9 — replanning frequency (* = deployed): replanning more often does not help any model",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp9_replanning_three_models.png")


def exp8_three():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    models = ["F1-VLA", "mimic-video", "LDA-1B"]
    lo = [0.009, 0.86, 0.014]; hi = [0.012, 0.93, 0.016]
    mid = [(a + b) / 2 for a, b in zip(lo, hi)]
    ax.bar(range(3), mid, color=[C["f1"], C["mimic"], C["lda"]], width=0.6)
    ax.errorbar(range(3), mid, yerr=[[m - a for m, a in zip(mid, lo)], [b - m for m, b in zip(mid, hi)]],
                fmt="none", color=C["ink"], capsize=4)
    for i, (a, b) in enumerate(zip(lo, hi)):
        ax.text(i, b + 0.03, f"{a:.3f}–{b:.3f}" if b < 0.1 else f"{a:.2f}–{b:.2f}", ha="center", fontsize=9)
    ax.axhline(0.5, color=C["base"], lw=0.8, ls=":")
    ax.set_xticks(range(3), models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of the way the action moves\ntowards the forecast's instruction")
    ax.set_title("Single decisions (range over tasks;\nF1/mimic mirror, LDA 'can')", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    groups = [("F1-VLA", C["f1"], 96, [41, 42, 0, 0]), ("mimic-video", C["mimic"], 96, [46, 0, 48, 0]),
              ("LDA-1B", C["lda"], 150, [62, 62, 36, 39])]
    cells = ["read A\nforecast A", "read A\nforecast B", "read B\nforecast A", "read B\nforecast B"]
    w = 0.26
    for j, (name, color, n, vals) in enumerate(groups):
        x = [i + (j - 1) * w for i in range(4)]
        p = [100 * v / n for v in vals]
        ci = [wilson(v, n) for v in vals]
        ax.bar(x, p, width=w, color=color, label=f"{name} (n={n})")
        ax.errorbar(x, p, yerr=[[a - c[0] for a, c in zip(p, ci)], [c[1] - a for a, c in zip(p, ci)]],
                    fmt="none", color=C["ink"], capsize=2, lw=0.9)
    ax.set_xticks(range(4), cells, fontsize=9)
    ax.set_ylim(0, 75)
    ax.set_ylabel("task A completed, % (Wilson 95% CI)")
    ax.set_title("Closed loop. mimic: 'read' = observed-frame tokens, 'forecast' = future-frame tokens", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Experiment 8 — F1-VLA and LDA-1B follow the instruction they read; mimic-video follows the one in its imagined future",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_exp8_three_models.png")


# ------------------------------------- Experiments 6 and 7, all models
# F1-VLA eval/bridge/experiment6_7_swap/README.md, mimic-video
# eval/bridge/experiment6_7_swap/README.md, LDA-1B
# eval/robocasa/experiment6_7_swap/README.md (thesis 6.1, 6.2). Closed loop,
# paired with a control that feeds back the decision's own forecast.
# (label, successes, n); "other task" runs on the 3 table tasks only (F1/mimic).
EXP67_PANELS = [
    ("F1-VLA (Bridge, 288 ep.; control 124/288)", C["f1"], ("control", 124, 288), [
        ("own\n-2", 121, 288), ("own\n-1", 128, 288), ("own\n+1", 126, 288), ("own\n+2", 124, 288),
        ("same task,\nother ep.", 131, 288), ("other task\n(ctrl 73/216)", 78, 216), ("other\nscene", 125, 288),
        ("real\nt-4", 121, 288), ("real\nt", 129, 288), ("real\nt+1", 119, 288), ("real t+3\n(oracle)", 123, 288),
        ("real\nt+8", 123, 288), ("real\nt+16", 125, 288)]),
    ("mimic-video (Bridge, 96 ep.; control 46/96)", C["mimic"], ("control", 46, 96), [
        ("own\n-2", 1, 96), ("own\n-1", 13, 96), ("own\n+1", 13, 96), ("own\n+2", 0, 96),
        ("same task,\nother ep.", 18, 96), ("other task\n(ctrl 25/72)", 8, 72), ("other\nscene", 0, 96),
        ("real t\nrepeated", 1, 96), ("real next\n56 frames", 44, 96)]),
    ("LDA-1B, forecast-on mode (RoboCasa, 150 ep.; control 62/150)", C["lda"], ("control", 62, 150), [
        ("own\n-2", 66, 150), ("own\n-1", 57, 150), ("own\n+1", 56, 150), ("own\n+2", 59, 150),
        ("same task,\nother scene", 56, 150), ("same scene,\nother instr.\n(= Exp. 8)", 62, 150), ("other scene\nand task (milk)", 57, 150),
        ("real\nt-12", 32, 150), ("real\nt", 35, 150), ("real\nt+4", 49, 150), ("real t+16\n(oracle)", 52, 150),
        ("real\nt+48", 52, 150), ("real\nt+96", 57, 150)]),
]


def _exp67_figure(keep, suptitle, name, height):
    fig, axes = plt.subplots(3, 1, figsize=(13 if keep is None else 9, height))
    for ax, (title, color, ctrl, rows) in zip(axes, EXP67_PANELS):
        rows = [r for r in rows if keep is None or keep(r[0])]
        success_bars(ax, [(ctrl[0], ctrl[1], ctrl[2], True)] + [(a, k, n, False) for a, k, n in rows], color, title)
        ax.axhline(100 * ctrl[1] / ctrl[2], color=C["base"], lw=0.8, ls=":")
        for i, (lab, _k, _n) in enumerate(rows, start=1):  # "other task" has its own control
            if "ctrl " in lab:
                ck, cn = map(int, lab.split("ctrl ")[1].rstrip(")").split("/"))
                ax.plot([i - 0.34, i + 0.34], [100 * ck / cn] * 2, color=C["ink"], lw=2)
        ax.set_ylabel("task success, %")
    fig.suptitle(suptitle, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def _is_exp6(label: str) -> bool:
    """Experiment 6 = forecast from another episode / task / scene /
    instruction (advisor's point 1); the rest (own forecast from other
    decisions, real frames) is Experiment 7 (point 6)."""
    return label.startswith(("same task", "same scene", "other"))


def exp6_three():
    _exp67_figure(_is_exp6, "Experiment 6 — forecast from another episode, task or scene: no effect for F1-VLA and LDA-1B,\n"
                  "collapse for mimic-video (Wilson 95% CI; black tick = that subset's control)", "fig_exp6_three_models.png", 9.5)


def exp7_three():
    _exp67_figure(lambda l: not _is_exp6(l), "Experiment 7 — forecast for an earlier or later horizon, or a real frame: no effect for F1-VLA,\n"
                  "only the real next frames work for mimic-video, real past/current frames hurt LDA-1B (Wilson 95% CI)",
                  "fig_exp7_three_models.png", 10.5)


# ------------------------------------------------- Experiment 11, all models
# F1-VLA eval/bridge/experiment11_nogenloss/README.md, mimic-video
# eval/bridge/experiment11_backbone/README.md, LDA-1B
# eval/robocasa/experiment11/README.md (thesis 6.6).
def exp11_three():
    panels = [
        ("F1-VLA: Bridge finetune (288 ep.)", C["f1"], [
            ("forecast loss 0.1\n(deployed)", 140, 288, True), ("forecast loss 0.1,\nforecast removed", 100, 288, False),
            ("forecast loss 0\n(action only)", 139, 288, False)]),
        ("mimic-video: video model (96 ep.)", C["mimic"], [
            ("Bridge video\nfinetune (deployed)", 46, 96, True), ("same, k = 0\n(no denoising step)", 43, 96, False),
            ("no Bridge video\nfinetune", 1, 96, False)]),
        ("LDA-1B: RoboCasa finetune (150 ep.)", C["lda"], [
            ("all 4 objectives\n100k (deployed mode:\nforecast off)", 24, 150, True),
            ("all 4 objectives\n100k, forecast on", 28, 150, False), ("action only\n100k", 42, 150, False),
            ("action only\n25k (= policy samples)", 34, 150, False)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [3, 3, 4]}, sharey=True)
    for ax, (title, color, rows) in zip(axes, panels):
        success_bars(ax, rows, color, title)
    axes[0].set_ylabel("task success, % (Wilson 95% CI)")
    fig.suptitle("Experiment 11 — training without forecasting: no loss for F1-VLA, better for LDA-1B; mimic-video's pair also\n"
                 "removes Bridge adaptation (grey = trained with forecasting, deployed mode; next bar = its forecast off / on for LDA-1B)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_exp11_three_models.png")


if __name__ == "__main__":
    overview(); exp1(); exp2(); exp3(); exp4(); exp5(); camera(); exp9_open()
    exp9_closed(extra_replan=[("1, plan\nstep 5", 17, 96)]); exp8(); exp8_closed(); exp9_three(); exp9_replan_three(); exp8_three(); exp6_three(); exp7_three(); exp11_three()
