"""Draw the data figures in figures/ from the CSV files in data/.

Usage: python scripts/build_figures.py

The two model diagrams (Figs. 1 and 2) come from scripts/build_diagrams.py.
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGURES = os.path.join(HERE, "..", "figures")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e7e7e7", "#b4b4b4"
WIDTH = 6.48  # inches, text width of elsarticle 3p
COLORS = {"CoDeF": "#e64b35", "TimeBridge": "#4dbbd5", "S-Mamba": "#3c5488", "TimeMixer": "#e18727", "PatchTST": "#00a087", "iTransformer": "#8491b4",
          "Crossformer": "#b09c85", "DLinear": "#7e6148"}
CODEF = COLORS["CoDeF"]
MARKERS = {"CoDeF": ("o", 5.4), "S-Mamba": ("v", 5.0), "TimeMixer": ("D", 4.2), "PatchTST": ("*", 7.0), "iTransformer": ("^", 5.0)}  # shape and size in points
BUBBLE_AREA = 1000  # square points per GB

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
    "mathtext.bf": "Liberation Sans:bold", "mathtext.bfit": "Liberation Sans:bold:italic", "mathtext.cal": "Liberation Sans",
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
        ax.axvspan(best, best + CRITICAL_DIFFERENCE, color=CODEF, alpha=0.10, lw=0)
        ax.hlines(y, 1, [ranks[m] for m in order], color=GRID, lw=1.0, zorder=1)
        ax.scatter([ranks[m] for m in order], y, s=34, c=[CODEF if m == "CoDeF" else MUTED for m in order], zorder=3, linewidths=0)
        ax.scatter([VALIDATION_RANK[k]], [y[0]], s=30, facecolors="white", edgecolors=CODEF, linewidths=1.4, zorder=3)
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
    handles = [Line2D([], [], marker="o", ls="", ms=5.5, color=CODEF, mec="none", label="CoDeF, test-selected"),
               Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=CODEF, mew=1.4, label="CoDeF, validation-selected (36 settings)"),
               Line2D([], [], marker="o", ls="", ms=5.5, color=MUTED, mec="none", label="Baselines"),
               Patch(color=CODEF, alpha=0.10, lw=0, label="Critical difference (1.58)")]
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
            ax.scatter(gaps, y[d] + offset, s=13, color=[CODEF if g < 0 else INK2 for g in gaps], linewidths=0, zorder=3)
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
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=CODEF, mec="none", label="CoDeF lower than every baseline"),
               Line2D([], [], marker="o", ls="", ms=4, color=INK2, mec="none", label="At least one baseline lower")]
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
            ax.errorbar(x, [s[0] for s in stat], yerr=[s[1] for s in stat], color=CODEF, lw=1.4, marker="o", ms=3.6, mec="none", elinewidth=0.8, capsize=0, zorder=3)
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


def framed(ax):
    """Frame, dashed grid and bold tick labels shared by the bubble chart and the look-back chart."""
    for side in ax.spines.values():
        side.set(visible=True, color="#262626", linewidth=0.8)
    ax.grid(color="#b8b8b8", alpha=0.45, linestyle="--", linewidth=0.4)
    ax.tick_params(color="#262626", labelcolor="#262626", width=0.8, length=2.5)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold", fontsize=6.5)


def darker(color, factor=0.7):
    return tuple(factor * c for c in to_rgb(color))


def place_labels(ax, items):
    """Write name and memory next to every bubble.

    items: (x, y, radius in points, name, memory text, color). Each label tries positions around its bubble. It must not
    cover bubbles or other labels, and it must be closer to its own bubble than to the others. The labels are moved in
    turn until none improves, from several starting orders, and the best arrangement is drawn.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer, scale = fig.canvas.get_renderer(), fig.dpi / 72
    centers = np.array([ax.transData.transform((x, y)) / scale for x, y, *_ in items])
    radii = np.array([item[2] for item in items])
    frame = ax.get_window_extent().extents / scale + np.array([3, 3, -3, -3])
    fonts = [(7.6 if name == "CoDeF" else 6.8, 6.0) for _, _, _, name, *_ in items]

    def candidates(k):
        probes = [ax.text(0, 0, t, fontsize=f, fontweight="bold") for t, f in zip(items[k][3:5], fonts[k])]
        half = np.array([max(t.get_window_extent(renderer).width for t in probes) / scale, sum(fonts[k]) + 0.6]) / 2
        for t in probes:
            t.remove()
        for gap in (1.5, 3, 5, 8, 12, 17):
            for angle in range(-180, 180, 15):
                way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                middle = centers[k] + (radii[k] + gap) * way + half * np.clip(1.6 * way, -1, 1)
                box = np.concatenate([middle - half, middle + half])
                nearest = np.clip(centers, box[:2], box[2:])
                room = np.hypot(*(centers - nearest).T) - radii   # distance from the box to the edge of each bubble
                cost = gap + abs(angle - 90) / 90 + 100 * np.maximum(0, np.concatenate([frame[:2] - box[:2], box[2:] - frame[2:]])).sum()
                cost += 50 * np.maximum(0, 0.8 - room).sum() + 4 * np.maximum(0, room[k] + 2 - np.delete(room, k)).sum()
                yield cost, middle, box

    options = [list(candidates(k)) for k in range(len(items))]
    costs = [np.array([o[0] for o in option]) for option in options]
    boxes = [np.array([o[2] for o in option]) for option in options]

    def clash(k, other):   # overlap area of all positions of label k with one box
        w = np.minimum(boxes[k][:, 2], other[2]) - np.maximum(boxes[k][:, 0], other[0]) + 1
        h = np.minimum(boxes[k][:, 3], other[3]) - np.maximum(boxes[k][:, 1], other[1]) + 1
        return 10 * np.maximum(0, w) * np.maximum(0, h)

    best, rng = None, np.random.default_rng(0)
    for _ in range(60):
        order, choice = rng.permutation(len(items)), {}
        for _ in range(20):
            before = dict(choice)
            for k in order:
                choice[k] = int(np.argmin(costs[k] + sum(clash(k, boxes[j][choice[j]]) for j in choice if j != k)))
            if choice == before:
                break
        total = sum(costs[k][choice[k]] + sum(clash(k, boxes[j][choice[j]])[choice[k]] for j in choice if j < k) for k in choice)
        if best is None or total < best[0] - 1e-9:
            best = (total, choice)
    halo = [patheffects.withStroke(linewidth=1.4, foreground="white")]
    for k, (x, y, _, name, memory, color) in enumerate(items):
        offset, height = options[k][best[1][k]][1] - centers[k], sum(fonts[k]) + 0.6
        for text, size, dy, c in ((name, fonts[k][0], height / 2 - fonts[k][0] / 2, color), (memory, fonts[k][1], fonts[k][1] / 2 - height / 2, "#262626")):
            ax.annotate(text, (x, y), xytext=(offset[0], offset[1] + dy), textcoords="offset points", ha="center", va="center", fontsize=size,
                        fontweight="bold", color=c, zorder=40, path_effects=halo)


def fig_efficiency():
    """Accuracy, latency and memory at inference; TimesNet is left out because the study has no error for it."""
    table = benchmark(False)
    order = ["CoDeF", "TimeBridge", "iTransformer", "PatchTST", "Crossformer", "DLinear"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75))
    fig.subplots_adjust(left=0.072, right=0.995, top=0.915, bottom=0.235, wspace=0.235)
    for ax, (dataset, horizon) in zip(axes, (("ETTm1", 96), ("Weather", 96), ("ECL", 336))):
        rows = {r["model"]: r for r in read("efficiency.csv") if r["dataset"] == dataset and int(r["horizon"]) == horizon}
        points = {}
        for m in order:
            mse = float(rows[m]["converged_mse"]) if m == "CoDeF" else table[(dataset, horizon)][m][0]
            points[m] = (float(rows[m]["infer_ms_per_batch"]), mse, float(rows[m]["peak_infer_vram_mb"]))
        errors = [v[1] for v in points.values()]
        span = max(errors) - min(errors)
        ax.set_xscale("log")
        ax.set_xlim(0.28, 520)
        ax.set_ylim(min(errors) - 0.30 * span, max(errors) + 0.32 * span)
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter("{x:.3f}")
        framed(ax)
        area = {m: BUBBLE_AREA * v[2] / 1024 for m, v in points.items()}
        for m in sorted(points, key=area.get, reverse=True):
            mine = m == "CoDeF"
            if mine:   # white ring around the bubble, so that its own area stays proportional to the memory
                ax.scatter(*points[m][:2], s=(np.sqrt(area[m]) + 2) ** 2, color="white", linewidths=0, zorder=29)
            ax.scatter(*points[m][:2], s=area[m], color=COLORS[m], edgecolors=darker(COLORS[m]), linewidths=0.0 if mine else 0.6, zorder=30 if mine else 10)
        place_labels(ax, [(*points[m][:2], np.sqrt(area[m] / np.pi), m, f"{points[m][2]:.0f} MB", COLORS[m]) for m in order])
        ax.set_title(rf"{dataset} ($\mathbfit{{H}}=\mathbf{{{horizon}}}$)", fontweight="bold", pad=5)
        ax.set_xlabel("Inference time (ms, batch = 32)", fontweight="bold", color="#262626", fontsize=7, labelpad=3)
    axes[0].set_ylabel("MSE", fontweight="bold", color="#262626", labelpad=3)
    handles = [Patch(facecolor=COLORS[m], edgecolor=darker(COLORS[m], 0.8), linewidth=0.7, label=m) for m in order]
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=len(order), frameon=False, fontsize=7.5, columnspacing=1.8, handletextpad=0.5, handlelength=1.3)
    legend.get_texts()[0].set_fontweight("bold")
    save(fig, "fig_efficiency.pdf")


def fig_lookback():
    """MSE against the look-back length. A dataset gets a panel once data/lookback.csv has all lengths for CoDeF."""
    lengths, order = [48, 96, 192, 336, 720], ["CoDeF", "S-Mamba", "TimeMixer", "PatchTST", "iTransformer"]
    curves = defaultdict(dict)
    for r in read("lookback.csv"):
        curves[r["dataset"], r["model"]][int(r["seq_len"])] = float(r["mse"])
    datasets = [d for d in ("ETTm1", "Weather", "ECL") if sorted(curves[d, "CoDeF"]) == lengths]
    if not datasets:
        print("fig_lookback.pdf not written: data/lookback.csv has no complete curve of CoDeF")
        return
    width = WIDTH if len(datasets) > 1 else 5.0
    fig, axes = plt.subplots(1, len(datasets), figsize=(width, 2.4), squeeze=False)
    fig.subplots_adjust(left=0.467 / width, right=0.995, top=0.905, bottom=0.27, wspace=0.17)
    for ax, dataset in zip(axes[0], datasets):
        for m in order[1:] + order[:1]:
            marker, size = MARKERS[m]
            mine = m == "CoDeF"
            ax.plot(range(len(lengths)), [curves[dataset, m][n] for n in lengths], color=COLORS[m], marker=marker, ms=size, mec="white", mew=0.4,
                    lw=2.0 if mine else 1.1, zorder=5 if mine else 3, label=m)
        ax.set_xticks(range(len(lengths)), [str(n) for n in lengths])
        ax.set_xlim(-0.25, len(lengths) - 0.75)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter("{x:.2f}")
        framed(ax)
        ax.set_title(dataset, fontweight="bold", pad=5)
        ax.set_xlabel("Look-back length", fontweight="bold", color="#262626", fontsize=7, labelpad=3)
    axes[0][0].set_ylabel("MSE", fontweight="bold", color="#262626", labelpad=3)
    lines = {line.get_label(): line for line in axes[0][0].get_lines()}
    legend = fig.legend(handles=[lines[m] for m in order], loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=len(order), frameon=False, fontsize=7.5,
                        columnspacing=1.8 if len(datasets) > 1 else 1.2, handletextpad=0.5, handlelength=2.2)
    legend.get_texts()[0].set_fontweight("bold")
    save(fig, "fig_lookback.pdf")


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
            ax.plot(c, v, color=CODEF if mine else MUTED, lw=2.0 if mine else 1.2, marker="o", ms=4.6 if mine else 3.4, mec="white", mew=0.5, zorder=4 if mine else 3)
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
    ax.errorbar([float(rows[d]["gate_mean"]) for d in order], y, xerr=[float(rows[d]["gate_std"]) for d in order], fmt="o", ms=5, color=CODEF, mec="none", elinewidth=1.2, capsize=0)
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
    fig_lookback()
    fig_efficiency()
    fig_scaling()
    fig_mechanism()
