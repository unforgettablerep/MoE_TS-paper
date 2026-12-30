"""Draw the data figures in figures/ from the CSV files in data/.

Usage: python scripts/build_figures.py

The two schematic figures are TikZ sources (figures/fig_architecture.tex and
figures/fig_denoiser.tex) and are compiled separately.
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGURES = os.path.join(HERE, "..", "figures")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e7e7e7", "#b4b4b4"
WIDTH = 6.48  # inches, text width of elsarticle 3p

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Exchange", "Solar", "Illness", "CESNET", "PEMS03", "PEMS08"]
MODELS = ["CoDeF", "TimePro", "TimeBridge", "S-Mamba", "iTransformer", "PatchTST", "Crossformer", "DLinear"]
CRITICAL_DIFFERENCE = 1.5828  # Nemenyi, alpha = 0.05, 8 models, 44 blocks
VALIDATION_RANK = (3.9444, 3.8889)  # validation-selected control, 36 blocks

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
})


def read(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    fig.savefig(os.path.join(FIGURES, name), metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    print("wrote", name)


def benchmark(with_published_solar):
    table = defaultdict(dict)
    for r in read("benchmark.csv"):
        table[(r["dataset"], int(r["horizon"]))][r["model"]] = (float(r["mse"]), float(r["mae"]))
    if with_published_solar:
        for r in read("published_l96.csv"):
            if r["dataset"] == "Solar" and r["model"] == "TimePro":
                table[("Solar", int(r["horizon"]))]["TimePro"] = (float(r["mse"]), float(r["mae"]))
    return table


def fig_ranks():
    table = benchmark(False)
    cells = [c for c in table if len(table[c]) == len(MODELS)]
    assert len(cells) == 44
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.05), sharex=True, constrained_layout=True)
    for k, (ax, metric) in enumerate(zip(axes, ("MSE", "MAE"))):
        values = np.array([[table[c][m][k] for m in MODELS] for c in cells])
        ranks = dict(zip(MODELS, np.mean([stats.rankdata(v) for v in values], axis=0)))
        order = sorted(MODELS, key=ranks.get)
        y = np.arange(len(order))[::-1]
        best = ranks["CoDeF"]
        ax.axvspan(best, best + CRITICAL_DIFFERENCE, color=BLUE, alpha=0.10, lw=0)
        ax.hlines(y, 1, [ranks[m] for m in order], color=GRID, lw=1.0, zorder=1)
        ax.scatter([ranks[m] for m in order], y, s=34, c=[BLUE if m == "CoDeF" else MUTED for m in order], zorder=3, linewidths=0)
        ax.scatter([VALIDATION_RANK[k]], [y[0]], s=30, facecolors="white", edgecolors=BLUE, linewidths=1.4, zorder=3)
        for m, yy in zip(order, y):
            box = {"facecolor": "white", "edgecolor": "none", "pad": 1.2} if m == "CoDeF" else None   # hides the guide line behind the label
            ax.text(ranks[m] + (0.17 if m != "CoDeF" else -0.17), yy, f"{ranks[m]:.2f}", va="center", ha="left" if m != "CoDeF" else "right", fontsize=7, bbox=box, zorder=2)
        ax.text(VALIDATION_RANK[k] + 0.17, y[0], f"{VALIDATION_RANK[k]:.2f}", va="center", ha="left", fontsize=7)
        ax.set_yticks(y, order)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_xlim(1, 8)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Mean rank (lower is better)")
        ax.set_title(metric, loc="left")
        ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", ms=5.5, color=BLUE, mec="none", label="CoDeF, test-selected"),
               Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=BLUE, mew=1.4, label="CoDeF, validation-selected (36 settings)"),
               Line2D([], [], marker="o", ls="", ms=5.5, color=MUTED, mec="none", label="Baselines"),
               Patch(color=BLUE, alpha=0.10, lw=0, label="Critical difference (1.58)")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, handletextpad=0.5, columnspacing=1.6)
    save(fig, "fig_ranks.pdf")


def fig_margins():
    table = benchmark(True)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True, constrained_layout=True)
    y = {d: len(DATASETS) - 1 - i for i, d in enumerate(DATASETS)}
    for k, (ax, metric) in enumerate(zip(axes, ("MSE", "MAE"))):
        for d in DATASETS:
            horizons = sorted(h for (name, h) in table if name == d)
            gaps = []
            for h in horizons:
                cell = table[(d, h)]
                gaps.append(100 * (cell["CoDeF"][k] / min(v[k] for m, v in cell.items() if m != "CoDeF") - 1))
            offset = np.linspace(0.24, -0.24, len(gaps))
            ax.scatter(gaps, y[d] + offset, s=13, color=[BLUE if g < 0 else ORANGE for g in gaps], linewidths=0, zorder=3)
        ax.axvline(0, color=INK2, lw=0.9, zorder=2)
        ax.set_yticks(list(y.values()), list(y))
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_ylim(-0.6, len(DATASETS) - 0.4)
        ax.grid(axis="x")
        ax.set_xlabel(f"{metric} of CoDeF relative to the best baseline (%)")
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-24, 18) if k == 0 else ax.set_xlim(-7.5, 7.5)
        for yy in np.arange(0.5, len(DATASETS) - 1):
            ax.axhline(yy, color=GRID, lw=0.5, zorder=0)
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=BLUE, mec="none", label="CoDeF lower than every baseline"),
               Line2D([], [], marker="o", ls="", ms=4, color=ORANGE, mec="none", label="At least one baseline lower")]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, handletextpad=0.4)
    save(fig, "fig_margins.pdf")


def fig_sensitivity():
    names = ["ETTm1", "Weather", "CESNET", "ECL"]
    params = [("diff_steps", "Reverse steps $K$"), ("noise_scale", "Noise scale $\\eta$"), ("variate_rank", "Number of slots $R$"),
              ("router_temp", "Router temperature $\\tau$"), ("critic_weight", "Critic weight $\\lambda_{c}$")]
    reference = {"diff_steps": dict.fromkeys(names, 4), "noise_scale": {"ETTm1": 0.1, "Weather": 0.35, "CESNET": 0.15, "ECL": 0.15},
                 "variate_rank": {"ETTm1": 16, "Weather": 64, "CESNET": 32, "ECL": 16}, "router_temp": {"ETTm1": 1, "Weather": 0.5, "CESNET": 1, "ECL": 1},
                 "critic_weight": {"ETTm1": 0.005, "Weather": 0, "CESNET": 0.03, "ECL": 0}}
    runs = defaultdict(list)
    for r in read("sensitivity.csv"):
        runs[(r["dataset"], r["parameter"], float(r["value"]))].append(float(r["mse"]))
    fig, axes = plt.subplots(4, 5, figsize=(WIDTH, 4.6), sharey="row", constrained_layout=True)
    for i, d in enumerate(names):
        for j, (p, label) in enumerate(params):
            ax = axes[i, j]
            values = sorted(v for (name, q, v) in runs if name == d and q == p)
            stat = [(np.mean(runs[(d, p, v)]), np.std(runs[(d, p, v)], ddof=1)) for v in values]
            assert all(len(runs[(d, p, v)]) == 3 for v in values)
            x = np.arange(len(values))
            ax.errorbar(x, [s[0] for s in stat], yerr=[s[1] for s in stat], color=BLUE, lw=1.4, marker="o", ms=3.6, mec="none", elinewidth=0.8, capsize=0, zorder=3)
            ax.set_xticks(x, [f"{v:g}" for v in values])
            ax.tick_params(axis="x", labelsize=6)
            if p == "critic_weight":
                ax.set_xticklabels(["0", ".01", ".03", ".05", ".10"])
            ax.set_xlim(-0.4, len(values) - 0.6)
            ax.grid(axis="y")
            where = float(np.interp(reference[p][d], values, x))
            ax.plot([where], [0.0], marker="^", ms=4, color=INK2, transform=ax.get_xaxis_transform(), clip_on=False, zorder=4, mec="white", mew=0.4)
            if j == 0:
                ax.set_ylabel(f"{d}\nMSE")
            else:
                ax.tick_params(axis="y", length=0)
            if i == 3:
                ax.set_xlabel(label)
        axes[i, 0].yaxis.label.set_color(INK)
        axes[i, 0].locator_params(axis="y", nbins=4)
    save(fig, "fig_sensitivity.pdf")


def fig_scaling():
    rows = read("channel_scaling.csv")
    order = ["CoDeF", "TimeBridge", "iTransformer", "PatchTST", "Crossformer"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), constrained_layout=True)
    panels = [("infer_ms_per_batch", "Latency per batch (ms)", [3, 10, 30, 100]), ("peak_infer_vram_mb", "Peak inference memory (MB)", [10, 30, 100, 300, 1000])]
    nudge = {("infer_ms_per_batch", "TimeBridge"): 1.05, ("infer_ms_per_batch", "iTransformer"): 0.92, ("infer_ms_per_batch", "CoDeF"): 0.93, ("infer_ms_per_batch", "Crossformer"): 1.10,
             ("peak_infer_vram_mb", "Crossformer"): 1.55, ("peak_infer_vram_mb", "iTransformer"): 1.22, ("peak_infer_vram_mb", "PatchTST"): 0.82, ("peak_infer_vram_mb", "CoDeF"): 0.64}
    for ax, (key, label, ticks) in zip(axes, panels):
        for m in order:
            series = sorted((int(r["channels"]), float(r[key])) for r in rows if r["model"] == m)
            c, v = zip(*series)
            mine = m == "CoDeF"
            ax.plot(c, v, color=BLUE if mine else MUTED, lw=2.0 if mine else 1.2, marker="o", ms=4.6 if mine else 3.4, mec="white", mew=0.5, zorder=4 if mine else 3)
            ax.annotate(m, (c[-1], v[-1]), xytext=(1150, v[-1] * nudge.get((key, m), 1.0)), textcoords="data", va="center", fontsize=7, color=INK, fontweight="bold" if mine else "normal",
                        arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.8, "shrinkA": 1, "shrinkB": 3})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([7, 18, 21, 137, 321, 862], ["7", "18, 21", "", "137", "321", "862"])
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(6, 2600)
        ax.set_ylim(top=2600 if key == "peak_infer_vram_mb" else 130)
        ax.spines["bottom"].set_bounds(6, 900)
        ax.hlines(ticks, 6, 900, color=GRID, lw=0.6, zorder=0)
        ax.set_xlabel("Number of variables $C$", x=0.42)
        ax.set_ylabel(label)
    save(fig, "fig_scaling.pdf")


def fig_mechanism():
    rows = {r["dataset"]: r for r in read("mechanism.csv")}
    order = sorted(rows, key=lambda d: float(rows[d]["gate_mean"]))[::-1]
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True, constrained_layout=True, gridspec_kw={"width_ratios": [1.45, 0.9, 1.05]})
    ax = axes[0]
    left = np.zeros(len(order))
    for key, color, label in (("w_trend", BLUE, "Trend"), ("w_spectral", ORANGE, "Spectral"), ("w_variate", AQUA, "Cross-variate"), ("w_burst", YELLOW, "Burst")):
        width = np.array([float(rows[d][key]) for d in order])
        ax.barh(y, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2, label=label)
        for yy, w, l in zip(y, width, left):
            if w >= 0.14:
                ax.text(l + w / 2, yy, f"{w:.2f}", ha="center", va="center", fontsize=6.5, color="white" if color == BLUE else INK)
        left += width
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean routing weight")
    ax.set_title("(a) Expert weights", loc="left")
    ax.spines["left"].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax = axes[1]
    ax.errorbar([float(rows[d]["gate_mean"]) for d in order], y, xerr=[float(rows[d]["gate_std"]) for d in order], fmt="o", ms=5, color=BLUE, mec="none", elinewidth=1.2, capsize=0)
    ax.set_xlim(0, 0.5)
    ax.grid(axis="x")
    ax.set_xlabel("Residual gate $\\alpha$ (mean $\\pm$ s.d.)")
    ax.set_title("(b) Residual gate", loc="left")
    ax.tick_params(axis="y", length=0)
    ax = axes[2]
    for key, color, marker, label, shift in (("band_low", "#0e3d7e", "o", "Low", 0.2), ("band_mid", "#338ced", "s", "Mid", 0.0), ("band_high", "#9dc8f7", "D", "High", -0.2)):
        ax.plot([100 * (float(rows[d][key]) - 1) for d in order], y + shift, ls="", marker=marker, ms=3.8, color=color, mec="none", label=label, zorder=3)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_xlim(-13, 1.5)
    ax.grid(axis="x")
    ax.set_xlabel("Change in spectral error (%)")
    ax.set_title("(c) Effect of the residual", loc="left")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.2, borderpad=0.1, labelspacing=0.25, title="Band", title_fontsize=7)
    axes[0].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.48, -0.24), ncols=4, frameon=False, handlelength=0.9, handletextpad=0.4, columnspacing=1.0)
    save(fig, "fig_mechanism.pdf")


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    fig_ranks()
    fig_margins()
    fig_sensitivity()
    fig_scaling()
    fig_mechanism()
