"""Draw the two model diagrams (Figs. 1 and 2) as Visio files and as PDFs.

Run: python scripts/build_diagrams.py
This overwrites fig_architecture and fig_denoiser (.vsdx and .pdf) in figures/.
All curves in the diagrams are made up for illustration.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from diagram_kit import Diagram

FIGURES = Path(__file__).resolve().parents[1] / "figures"
WIDTH = 163.9  # with the margins this is the text width of the article class, 164.5 mm

# Pastel fills with thin black lines, in the manner of the drawing template
CYAN, BLUE, PEACH, YELLOW, MINT = "#cbffff", "#deebf6", "#fbe5d5", "#fff2cc", "#d0ffe6"
PINK, LAVENDER, GREY, WHITE, PANEL = "#fddfe6", "#ebdef5", "#ededed", "#ffffff", "#f7f7f7"
NAVY, MID, SKY = "#1f4e79", "#2e75b5", "#9dc3e6"  # history and base forecast
RED, PURPLE, DARK = "#c00000", "#7030a0", "#595959"  # residual, conditioning, plain noise
EXPERTS = {  # name: fill, panel fill, bar color, icon color
    "Trend": (BLUE, "#f6fafd", "#2e75b5", "#2e75b5"),
    "Spectral": (PEACH, "#fef9f5", "#ff9933", "#e07b1a"),
    "Cross-variate": (MINT, "#f4fffa", "#09a47d", "#07805f"),
    "Burst": (YELLOW, "#fffcf2", "#dba800", "#a87f00"),
}
FRAME = dict(dash=(2.6, 1.7), lw=0.6)
TRAIN = dict(dash=(2.0, 1.4), lw=0.6)
ZOOM = dict(line="#7f7f7f", lw=0.5, dash=(1.4, 1.2))
SMALL = dict(size=7.0)


# ---------------------------------------------------------------- made-up signals on 0..1
def season(u: float) -> float:
    return 0.17 * math.sin(6 * math.pi * u + 0.5) + 0.05 * math.sin(12 * math.pi * u)


def residual(u: float) -> float:
    bump = lambda c: math.exp(-(((u - c) / 0.05) ** 2))
    return 0.10 * (u - 0.4) + 0.26 * bump(0.68) - 0.11 * bump(0.78) + 0.03 * math.sin(10 * math.pi * u)


def future(u: float) -> float:
    return 0.42 + 0.12 * u + 1.35 * season(u + 1.0)


def sample(f, n: int = 25) -> list[float]:
    return [f(i / (n - 1)) for i in range(n)]


def noise(seed: int, n: int = 31) -> list[float]:
    rng = random.Random(seed)
    return [max(-1.9, min(1.9, rng.gauss(0, 1))) for _ in range(n)]


CLEAN = [0.32 + 1.6 * v for v in sample(residual, 31)]
NOISY = [0.42 + 0.55 * (v - 0.32) + 0.13 * n for v, n in zip(CLEAN, noise(5))]


# ---------------------------------------------------------------- building blocks
def plot(d: Diagram, x, y, w, h, *series, name="Curve") -> None:
    """Small plot. series: (values in 0..1, color, smooth, line width)."""
    with d.group(name):
        d.rect(x, y, w, h, fill=WHITE, lw=0.5)
        for values, color, smooth, lw in series:
            pts = [(x + 0.8 + (w - 1.6) * i / (len(values) - 1), y + h - 0.7 - (h - 1.4) * min(1, max(0, v))) for i, v in enumerate(values)]
            if smooth:
                d.curve(pts, line=color, lw=lw)
            else:
                d.line(*pts, line=color, lw=lw)


def box(d: Diagram, x, y, w, h, text, fill=GREY, size=7.0, r=0.8, **kw) -> None:
    d.rect(x, y, w, h, fill=fill, text=text, size=size, r=r, **kw)


def op(d: Diagram, x, y, sign: str, s: float = 3.8) -> None:
    d.oval(x, y, s, text=sign, size=8.5)


def panel(d: Diagram, x, y, w, h, tag: str, title: str, fill=PANEL) -> None:
    d.rect(x, y, w, h, fill=fill, r=1.2, **FRAME)
    heading(d, x + 2, y + 3.2, tag, title)


def heading(d: Diagram, x, y, tag: str, title: str) -> None:
    d.text(x, y, rf"({tag}) \textit{{{title}}}", anchor="l", size=8.5, bold=True)


def shield(d: Diagram, x, y, vertical=False) -> None:
    """Two red strokes across a connector: stop-gradient."""
    with d.group("Stop-gradient"):
        for k in (-0.45, 0.45):
            if vertical:
                d.line((x - 1.1, y + k + 0.5), (x + 1.1, y + k - 0.5), line=RED, lw=0.9)
            else:
                d.line((x + k - 0.5, y + 1.1), (x + k + 0.5, y - 1.1), line=RED, lw=0.9)


def tokens(d: Diagram, x, y, w, colors, n: int = 4, h: float = 2.3, name="Tokens") -> None:
    """One white bar with colored circles per token."""
    with d.group(name):
        for k, color in enumerate(colors):
            d.rect(x, y + k * h, w, h, fill=WHITE, lw=0.5)
            for i in range(n):
                d.oval(x + w * (i + 0.5) / n, y + (k + 0.5) * h, h * 0.68, fill=color, lw=0.4)


def bars(d: Diagram, x, y, w, h, values, colors, name="Weights") -> None:
    with d.group(name):
        d.rect(x, y, w, h, fill=WHITE, lw=0.5)
        step = (w - 1.6) / len(values)
        for i, (v, color) in enumerate(zip(values, colors)):
            d.rect(x + 0.8 + step * (i + 0.1), y + h - 0.6 - (h - 1.4) * v, step * 0.8, (h - 1.4) * v, fill=color, line=None)
        d.line((x + 0.5, y + h - 0.6), (x + w - 0.5, y + h - 0.6), lw=0.5)


def clock(d: Diagram, x, y, s: float = 3.8) -> None:
    """Sinusoidal embedding, drawn like the positional encoding of the template."""
    with d.group("Sinusoidal embedding"):
        d.oval(x, y, s)
        d.curve([(x + s * (i / 8 - 0.5) * 0.66, y - s * 0.17 * math.sin(math.pi * i / 4)) for i in range(9)], lw=0.6)


def icon(d: Diagram, kind: str, x, y, w, h) -> None:
    """Pictogram of the pattern that an expert is built for."""
    color = EXPERTS[kind][3]
    at = lambda u, v: (x + w * u, y + h * (1 - v))
    with d.group(f"Icon {kind}"):
        if kind == "Trend":
            d.line(at(0.06, 0.16), at(0.94, 0.82), line="#7f7f7f", lw=0.5, dash=(1.6, 1.1))
            d.curve([at(u, 0.16 + 0.66 * u + 0.09 * math.sin(6.3 * u)) for u in (0.06, 0.2, 0.35, 0.5, 0.65, 0.8, 0.94)], line=color, lw=0.9)
        elif kind == "Spectral":
            for i, v in enumerate((0.34, 0.82, 0.28, 0.2, 0.52, 0.16, 0.12)):
                d.rect(*at(0.08 + 0.125 * i, 0.1 + v), w * 0.085, h * v, fill=color, line=None)
            d.line(at(0.04, 0.1), at(0.96, 0.1), lw=0.5)
        elif kind == "Cross-variate":
            outer, inner = (0.88, 0.63, 0.37, 0.12), (0.72, 0.28)
            for a in outer:
                for b in inner:
                    d.line(at(0.1, a), at(0.5, b), line=color, lw=0.4)
                    d.line(at(0.9, a), at(0.5, b), line=color, lw=0.4)
            for v in outer:
                d.oval(*at(0.1, v), h * 0.17, line=color, lw=0.5)
                d.oval(*at(0.9, v), h * 0.17, line=color, lw=0.5)
            for v in inner:
                d.oval(*at(0.5, v), h * 0.2, fill=color, line=color, lw=0.5)
        else:
            values = (0.2, 0.26, 0.18, 0.24, 0.9, 0.14, 0.27, 0.2, 0.24, 0.55, 0.18, 0.23)
            d.line(*[at(0.05 + 0.9 * i / (len(values) - 1), v) for i, v in enumerate(values)], line=color, lw=0.9)


# ---------------------------------------------------------------- Fig. 1
def architecture() -> Diagram:
    d = Diagram(WIDTH, 122.4, "CoDeF: overall architecture")
    overall(d)
    diffusion_panel(d, 0, 86.2)
    router_panel(d, 83.4, 86.2)
    return d


def overall(d: Diagram) -> None:
    heading(d, 0, 2.2, "a", "Overall architecture")
    with d.group("Legend"):
        for y, text, style in ((8.2, "training and inference", {}), (12.4, "training only", TRAIN), (16.6, "stop-gradient in training", {})):
            d.line((0.5, y), (8.5, y), arrow="" if y > 16 else ">", **style)
            d.text(10.2, y, text, anchor="l", **SMALL)
        shield(d, 4.5, 16.6)

    # history, normalization, decomposition
    waves = [lambda u: 0.20 + 0.75 * (season(u) + 0.12 * u), lambda u: 0.52 + 0.7 * season(0.8 * u + 0.35), lambda u: 0.80 - 0.10 * u + 0.45 * season(1.25 * u + 0.1)]
    plot(d, 0, 35, 18, 14, *[(sample(f), c, True, 0.8) for f, c in zip(waves, (NAVY, MID, SKY))], name="History")
    d.text(9, 32.8, r"History $\mathbf{X}$")
    d.text(9, 51.2, r"$L\times C$", **SMALL)
    box(d, 23, 37, 17, 10, r"Window\\normalization", size=7.5)
    d.line((18, 42), (23, 42), arrow=">")
    d.rect(45.5, 28, 14.5, 28, fill=PANEL, r=1.0, **FRAME)
    plot(d, 46.9, 32.6, 11.7, 8, (sample(lambda u: 0.15 + 0.75 * u + 0.08 * math.sin(5 * u), 9), MID, True, 0.9), name="Trend part")
    plot(d, 46.9, 46.0, 11.7, 8, (sample(lambda u: 0.5 + 2.0 * season(u)), MID, True, 0.9), name="Seasonal part")
    d.text(52.75, 30.5, r"Trend $\mathbf{T}$", **SMALL)
    d.text(52.75, 43.8, r"Seasonal $\mathbf{S}$", **SMALL)
    d.text(52.75, 59.6, r"causal moving\\average", **SMALL)
    d.line((40, 42), (45.5, 42), arrow=">")
    d.text(42.6, 39.9, r"$\widetilde{\mathbf{X}}$", size=7.5)

    # base forecaster
    d.rect(64.5, 5, 35, 19.5, fill="#f0fdfd", r=1.2, **FRAME)
    d.text(82, 7.7, "Channel-independent base", bold=True)
    for (x, y), t in zip(((66, 10.6), (82.4, 10.6), (66, 17.4), (82.4, 17.4)), (r"Linear on $\mathbf{T}$", r"Linear on $\mathbf{S}$", "FFT + linear", "Patch attention")):
        box(d, x, y, 15.6, 5.5, t, CYAN)
    d.line((60, 42), (64.5, 42), arrow=">")
    d.line((62.2, 42), (62.2, 14.7), (64.5, 14.7), arrow=">")
    d.oval(62.2, 42, 0.9, fill="#000000")

    # context encoder
    d.rect(64.5, 31.5, 35, 24.5, fill=PANEL, r=1.2, **FRAME)
    d.text(82, 34.2, "Context encoder", bold=True)
    box(d, 66, 37, 15.6, 7.2, r"Variate\\embedding")
    box(d, 66, 47, 15.6, 7.2, r"Sequence\\encoder")
    tokens(d, 86.4, 37.15, 11.4, (NAVY, MID, SKY), name="Variate tokens")
    tokens(d, 86.4, 49.45, 11.4, ("#7f7f7f",), name="Summary")
    d.line((81.6, 40.6), (86.4, 40.6), arrow=">")
    d.line((81.6, 50.6), (86.4, 50.6), arrow=">")
    d.line((92.1, 44.05), (92.1, 49.45), arrow=">")
    d.text(93.0, 46.7, "mean", anchor="l", **SMALL)
    d.line((94.5, 24.5), (94.5, 31.5), arrow=">")
    d.text(93.4, 28.0, "patch states", anchor="r", **SMALL)

    # descriptors
    d.rect(64.5, 65, 35, 15.5, fill=PANEL, r=1.2, **FRAME)
    d.text(82, 67.7, "Window descriptors", bold=True)
    with d.group("Six statistics"):
        for k, v in enumerate((0.85, 0.6, 0.35, 0.5, 0.7, 0.2)):
            d.rect(68.6 + 4.6 * k, 79.1 - 7.4 * v, 3.2, 7.4 * v, fill="#bfbfbf", lw=0.5)
        d.line((67.5, 79.1), (96.5, 79.1), lw=0.5)
    d.line((31.5, 47), (31.5, 72.7), (64.5, 72.7), arrow=">")

    # base forecast, sum, output
    base = sample(future)
    plot(d, 104.7, 9.5, 14, 9.5, (base, MID, True, 0.9), name="Base forecast")
    d.text(111.7, 7.0, r"Base forecast $\widehat{\mathbf{Y}}_{\mathrm{b}}$", size=7.5)
    d.line((99.5, 14.2), (104.7, 14.2), arrow=">")
    d.line((111.7, 19), (111.7, 23.0), arrow=">", **TRAIN)
    d.text(111.7, 25.0, r"$\mathcal{L}_{\mathrm{base}}$", size=7.5)
    op(d, 125.3, 14.2, "$+$", 4)
    d.line((118.7, 14.2), (123.3, 14.2), arrow=">")
    shield(d, 120.4, 14.2)
    d.line((125.3, 12.2), (125.3, 7.6), arrow=">", **TRAIN)
    d.text(123.6, 5.6, r"$\mathcal{L}_{\mathrm{roll}},\ \mathcal{L}_{\mathrm{pat}},\ \mathcal{L}_{\mathrm{critic}}$", anchor="l", size=7.5)
    box(d, 130, 9.7, 16, 9, r"Inverse\\normalization")
    d.line((127.3, 14.2), (130, 14.2), arrow=">")
    final = [b + 0.75 * r for b, r in zip(base, sample(residual))]
    plot(d, 149.9, 8.2, 14, 12, (final, RED, True, 0.9), (base, MID, True, 0.6), name="Forecast")
    d.text(156.9, 5.8, r"Forecast $\widehat{\mathbf{Y}}$")
    d.text(156.9, 22.3, r"$H\times C$", **SMALL)
    d.line((146, 14.2), (149.9, 14.2), arrow=">")

    # denoiser
    d.rect(106.5, 31.5, 35, 24.5, fill="#fff5f7", r=1.2, **FRAME)
    d.text(124, 34.2, "Pattern-specialized denoiser", size=7.6, bold=True)
    for k, (name, (fill, *_)) in enumerate(EXPERTS.items()):
        d.rect(108.05 + 8.1 * k, 36.8, 7.6, 7.6, fill=fill, r=0.7)
        icon(d, name, 108.85 + 8.1 * k, 37.7, 6.0, 5.8)
        d.text(111.85 + 8.1 * k, 46.2, "Cross-" if name == "Cross-variate" else name, **SMALL)
    d.text(128.05, 48.8, "variate", **SMALL)
    d.text(124, 53.0, r"$K$ reverse steps, $M$ paths", size=7.5)
    for y, symbol in ((40.6, r"$\mathbf{V}$"), (50.6, r"$\mathbf{h}$")):
        d.line((99.5, y), (106.5, y), arrow=">")
        shield(d, 101.3, y)
        d.text(104.6, y - 2.0, symbol)

    # router and step gate
    d.rect(106.5, 65, 35, 15.5, fill="#f8f3fc", r=1.2, **FRAME)
    d.text(124, 67.7, "Regime router and step gate", size=7.6, bold=True)
    bars(d, 117, 70.0, 14, 9.1, (0.95, 0.55, 0.38, 0.22), [e[2] for e in EXPERTS.values()], name="Expert weights")
    d.line((99.5, 76), (106.5, 76), arrow=">")
    d.text(102.6, 78.2, r"$\bm{\phi}_{\mathrm{win}}$", size=7.5)
    d.line((103.4, 50.6), (103.4, 70.4), (106.5, 70.4), arrow=">")
    d.oval(103.4, 50.6, 0.9, fill="#000000")
    d.line((131, 65), (131, 56), arrow=">")
    d.text(132, 60.5, r"$\mathbf{w}(t)$", anchor="l")
    clock(d, 116, 60.5)
    d.text(113.4, 60.5, r"$t$", anchor="r")
    d.line((116, 58.6), (116, 56), arrow=">")
    d.line((116, 62.4), (116, 65), arrow=">")

    # residual path
    plot(d, 146.5, 38.5, 13, 9.5, (CLEAN, RED, True, 0.9), name="Residual")
    d.text(153, 50.3, r"Residual $\widehat{\mathbf{U}}_{0}$", size=7.5)
    d.line((141.5, 43.2), (146.5, 43.2), arrow=">")
    up = 29.0
    op(d, 153, up, r"$\times$", 4)
    op(d, 138, up, r"$\times$", 4)
    d.line((153, 38.5), (153, up + 2), arrow=">")
    d.line((151, up), (140, up), arrow=">")
    d.line((136, up), (125.3, up), (125.3, 16.2), arrow=">")
    box(d, 130, 20.2, 16, 4.4, r"Scale $\sigma_r$", LAVENDER)
    d.line((138, 24.6), (138, up - 2), arrow=">")
    box(d, 150.7, 66.5, 13.2, 12.4, r"Residual\\gate $\alpha$", LAVENDER, size=7.5)
    d.line((141.5, 72.7), (150.7, 72.7), arrow=">")
    d.text(146.1, 70.4, r"$\mathbf{h},\bm{\phi}_{\mathrm{win}}$", **SMALL)
    d.text(146.1, 75.0, r"$\bar{\mathbf{w}}$", size=7.5)
    d.line((161.4, 66.5), (161.4, up), (155, up), arrow=">")
    d.text(160.5, 58.5, r"$\alpha$", anchor="r")


def diffusion_panel(d: Diagram, x0, y0) -> None:
    panel(d, x0, y0, 80.5, 36, "b", "Diffusion on the scaled residual")
    box(d, x0 + 1.8, y0 + 6.2, 4.2, 13.2, "Training", PINK, r=0.6, rot=90)
    box(d, x0 + 1.8, y0 + 21.4, 4.2, 13.2, "Inference", PINK, r=0.6, rot=90)
    d.line((x0 + 7.2, y0 + 20.4), (x0 + 79, y0 + 20.4), line="#bfbfbf", lw=0.5)
    w, h = 12, 8.2

    y = y0 + 7.2  # training row
    mid = y + h / 2
    target = [f + 0.08 + 0.8 * r for f, r in zip(sample(future), sample(residual))]
    plot(d, x0 + 8, y, w, h, (target, NAVY, True, 0.8), name="Target")
    plot(d, x0 + 34, y, w, h, (CLEAN, RED, True, 0.8), name="Scaled residual")
    plot(d, x0 + 53, y, w, h, (NOISY, RED, False, 0.7), name="Noisy state")
    op(d, x0 + 24.2, mid, "$-$", 3.6)
    box(d, x0 + 70.5, y + 1.1, 7.6, 6, r"$f_\theta$", PINK, size=8.0)
    for a, b in ((20, 22.4), (26, 34), (46, 53), (65, 70.5)):
        d.line((x0 + a, mid), (x0 + b, mid), arrow=">", **TRAIN)
    d.line((x0 + 24.2, y + 11.4), (x0 + 24.2, mid + 1.8), arrow=">", **TRAIN)
    shield(d, x0 + 24.2, y + 8.7, vertical=True)
    d.text(x0 + 14, y + 10.4, r"Target $\widetilde{\mathbf{Y}}$", **SMALL)
    d.text(x0 + 25.8, y + 10.4, r"$\widehat{\mathbf{Y}}_{\mathrm{b}}$", anchor="l", size=7.5)
    d.text(x0 + 29.7, mid - 2.0, r"$\div\,\sigma_r$", **SMALL)
    d.text(x0 + 49.3, mid - 2.0, "noise", **SMALL)
    d.text(x0 + 40, y + 10.4, r"$\mathbf{U}_0$", size=7.5)
    d.text(x0 + 59, y + 10.4, r"$\mathbf{U}_t$", size=7.5)
    d.line((x0 + 74.3, y + 7.1), (x0 + 74.3, y + 9.6), arrow=">", **TRAIN)
    d.text(x0 + 74.3, y + 11.3, r"$\mathcal{L}_{\mathrm{diff}}$", size=7.5)

    y = y0 + 22.4  # inference row
    mid = y + h / 2
    start = noise(11)
    halfway = [0.45 + 0.5 * (v - 0.32) + 0.12 * n for v, n in zip(CLEAN, start)]
    end = [v + 0.035 * n for v, n in zip(CLEAN, start)]
    plot(d, x0 + 8, y, w, h, ([0.5 + 0.2 * n for n in start], DARK, False, 0.7), name="Starting noise")
    plot(d, x0 + 27, y, w, h, (halfway, RED, False, 0.7), name="Intermediate state")
    plot(d, x0 + 47.5, y, w, h, (end, RED, False, 0.7), name="End of a path")
    plot(d, x0 + 66.5, y, w, h, (CLEAN, RED, True, 0.8), name="Mean of the paths")
    for a, b, text in ((20, 27, r"$f_\theta$"), (39, 47.5, r"$f_\theta$"), (59.5, 66.5, "mean")):
        d.line((x0 + a, mid), (x0 + b, mid), arrow=">")
        d.text(x0 + (a + b) / 2 - 0.4, mid - 2.0, text, size=7.0 if text == "mean" else 7.5)
    d.text(x0 + 42.9, mid + 2.1, r"$K$ steps", **SMALL)
    d.text(x0 + 14, y + 10.4, r"$\pm\eta\bm{\varepsilon}$, $t=1$", **SMALL)
    d.text(x0 + 33, y + 10.4, r"$\mathbf{U}_t$", size=7.5)
    d.text(x0 + 53.5, y + 10.4, r"$M$ paths, $t=0$", **SMALL)
    d.text(x0 + 72.5, y + 10.4, r"$\widehat{\mathbf{U}}_{0}$", size=7.5)


def router_panel(d: Diagram, x0, y0) -> None:
    panel(d, x0, y0, 80.5, 36, "c", "Regime router and step gate")
    d.line((106.5, 80.5), (x0, y0), **ZOOM)
    d.line((141.5, 80.5), (x0 + 80.5, y0), **ZOOM)

    # fixed prior: which statistic raises (blue) or lowers (red) the score of which expert, see the prior in the paper
    names = ("autocorrelation", "ac"), ("spectral share", "sp"), ("differences", "df"), ("correlation", "co"), ("kurtosis", "ku"), ("zeros", "ze")
    ys = {key: y0 + 15.2 + 3.72 * k for k, (_, key) in enumerate(names)}
    ye = {name: y0 + 16.4 + 5.2 * k for k, name in enumerate(EXPERTS)}
    for name, key, color in (("Trend", "ac", MID), ("Trend", "df", RED), ("Spectral", "sp", MID), ("Spectral", "df", MID), ("Cross-variate", "co", MID),
                             ("Burst", "ku", MID), ("Burst", "df", MID), ("Burst", "ze", MID)):
        d.line((x0 + 23.2, ys[key]), (x0 + 32, ye[name]), line=color, lw=0.7)
    d.text(x0 + 28.5, y0 + 17.4, "$-$", size=8.5, bold=True, color=RED)  # so that the red line also stands out in print without color
    for name, key in names:
        d.text(x0 + 21.2, ys[key], name + r" $\phi_{\mathrm{" + key + "}}$", anchor="r", **SMALL)
        d.oval(x0 + 23.2, ys[key], 2.2, fill="#bfbfbf", lw=0.5)
    for name, (fill, *_) in EXPERTS.items():
        box(d, x0 + 32, ye[name] - 2.0, 15, 4.0, name, fill)
        d.line((x0 + 47, ye[name]), (x0 + 49, ye[name]))
    d.line((x0 + 49, ye["Trend"]), (x0 + 49, ye["Burst"]))
    d.text(x0 + 12.8, y0 + 11.2, r"$\bm{\phi}=\half(\bm{\phi}_{\mathrm{win}}+\bm{\phi}_{\mathrm{prof}})$", **SMALL)
    d.text(x0 + 39.5, y0 + 12.3, r"prior score $\bm{\pi}(\bm{\phi})$", **SMALL)
    box(d, x0 + 27.5, y0 + 5.6, 34.5, 4.7, r"learned score $\zeta(\mathbf{h},\bm{\phi}_{\mathrm{win}},\bm{\phi}_{\mathrm{prof}})$", LAVENDER)

    # sum of the scores, step gate, weights
    xa, ya = x0 + 52.4, ye["Trend"]
    xb, yb = x0 + 56.6, y0 + 26.6
    colors = [e[2] for e in EXPERTS.values()]
    op(d, xa, ya, "$+$", 3.6)
    op(d, xb, yb, "$+$", 3.6)
    d.line((x0 + 49, ya), (xa - 1.8, ya), arrow=">")
    d.line((xa, y0 + 10.3), (xa, ya - 1.8), arrow=">")
    d.line((xa + 1.8, ya), (xb, ya), (xb, yb - 1.8), arrow=">")
    d.line((xb, ya), (x0 + 60.6, ya), arrow=">")
    d.oval(xb, ya, 0.9, fill="#000000")
    d.line((xb + 1.8, yb), (x0 + 60.6, yb), arrow=">")
    for y, values, symbol in ((ya, (0.9, 0.6, 0.42, 0.25), r"$\bar{\mathbf{w}}$"), (yb, (0.55, 0.5, 0.45, 0.6), r"$\mathbf{w}(t)$")):
        box(d, x0 + 60.6, y - 2.2, 9.9, 4.4, "softmax", LAVENDER)
        d.line((x0 + 70.5, y), (x0 + 72.2, y), arrow=">")
        bars(d, x0 + 72.2, y - 2.8, 7.4, 5.6, values, colors)
        d.text(x0 + 75.9, y - 4.6, symbol, size=7.5)
    box(d, x0 + 60.6, y0 + 30.8, 4.6, 4.0, r"$\xi$", LAVENDER, size=7.5)
    clock(d, x0 + 69.4, y0 + 32.8, 3.6)
    d.text(x0 + 71.8, y0 + 32.8, r"step $t$", anchor="l", **SMALL)
    d.line((x0 + 67.6, y0 + 32.8), (x0 + 65.2, y0 + 32.8), arrow=">")
    d.line((x0 + 60.6, y0 + 32.8), (xb, y0 + 32.8), (xb, yb + 1.8), arrow=">")


# ---------------------------------------------------------------- Fig. 2
def denoiser() -> Diagram:
    d = Diagram(WIDTH, 103.6, "CoDeF: pattern-specialized denoiser")
    block(d)
    width, gap, y0 = 39.85, 1.5, 50.0
    d.line((54, 37.1), (0, y0), **ZOOM)
    d.line((78.4, 37.1), (WIDTH, y0), **ZOOM)
    for k, (draw, name) in enumerate(zip((trend_expert, spectral_expert, variate_expert, burst_expert), EXPERTS)):
        x0 = k * (width + gap)
        panel(d, x0, y0, width, 53.4, "bcde"[k], f"{name} expert", fill=EXPERTS[name][1])
        plot(d, x0 + 2.5, y0 + 6.2, 12, 7.5, (NOISY, RED, False, 0.7), name="Noisy state")
        d.text(x0 + 17.2, y0 + 10, r"$\mathbf{U}_t$", size=7.5)
        icon(d, name, x0 + 28.6, y0 + 6.2, 9, 7.2)
        draw(d, x0, y0, EXPERTS[name][0])
        d.line((x0 + 19.9, y0 + 47.6), (x0 + 19.9, y0 + 49.3), arrow=">")
        d.text(x0 + 19.9, y0 + 51.1, rf"$\mathcal{{E}}_{k + 1}$", size=7.5)
    return d


def block(d: Diagram) -> None:
    heading(d, 0, 2.2, "a", "Pattern-specialized denoiser")
    c = 23.85  # center line
    plot(d, 0, 8.2, 12, 8, (NOISY, RED, False, 0.7), name="Noisy state")
    d.text(6, 6.3, r"State $\mathbf{U}_t$", size=7.5)
    tokens(d, 0.3, 20.4, 11.4, (NAVY, MID, SKY), name="Variate tokens")
    d.text(6, 29.4, r"Tokens $\mathbf{V}$", size=7.5)
    box(d, 16, 9.4, 9, 5.6, "Linear")
    d.line((12, 12.2), (16, 12.2), arrow=">")
    op(d, 20.5, c, "$+$")
    d.line((20.5, 15), (20.5, c - 1.9), arrow=">")
    d.line((11.7, c), (18.6, c), arrow=">")

    # one block
    d.rect(29.5, 5.5, 117.5, 38.5, fill=PANEL, r=1.2, **FRAME)
    d.text(145.6, 41.2, r"$\times N$", anchor="r", size=8.5)
    d.line((22.4, c), (34, c), arrow=">")
    d.text(25.9, c - 2.2, r"$\mathbf{H}$")
    box(d, 34, c - 3.8, 11, 7.6, r"Adaptive\\LN")
    d.line((45, c), (54, c), arrow=">")
    d.text(49.0, c - 2.3, r"$\widetilde{\mathbf{H}}$")
    d.rect(54, 10.6, 24.4, 26.5, fill="#fff5f7", r=1.0)
    ye = [14.1 + 6.5 * k for k in range(4)]
    for y, symbol in ((ye[0], r"$\mathbf{U}_t$"), (ye[3], r"$\mathbf{V}$")):
        d.text(48.6, y, symbol, size=7.5)
        d.line((50.8, y), (54, y), arrow=">")
    xs, r = 94.0, 2.1
    for k, (name, (fill, *_)) in enumerate(EXPERTS.items()):
        d.rect(55.4, ye[k] - 2.7, 21.6, 5.4, fill=fill, r=0.7)
        icon(d, name, 56.1, ye[k] - 2.1, 5.0, 4.2)
        d.text(69.2, ye[k], name, **SMALL)
        d.line((77.0, ye[k]), (83.7, ye[k]), arrow=">")
        op(d, 85.5, ye[k], r"$\times$", 3.6)
        d.text(85.0, ye[k] - 3.1, f"$w_{k + 1}(t)$", anchor="r", color=PURPLE, **SMALL)
        a = math.atan2(ye[k] - c, 87.3 - xs)
        d.line((87.3, ye[k]), (xs + r * math.cos(a), c + r * math.sin(a)), arrow=">")
    op(d, xs, c, r"$\Sigma$", 2 * r)
    d.line((xs + r, c), (98.8, c), arrow=">")
    op(d, 100.6, c, r"$\times$", 3.6)
    d.line((102.4, c), (104.8, c), arrow=">")
    op(d, 106.7, c, "$+$")
    d.line((108.6, c), (113, c), arrow=">")
    box(d, 113, c - 3.8, 11, 7.6, r"Adaptive\\LN")
    d.line((124, c), (126.3, c), arrow=">")
    box(d, 126.3, c - 2.9, 7.4, 5.8, "FFN")
    d.line((133.7, c), (136.0, c), arrow=">")
    op(d, 137.8, c, r"$\times$", 3.6)
    d.line((139.6, c), (141.7, c), arrow=">")
    op(d, 143.6, c, "$+$")
    for a, b in ((31.7, 106.7), (110.4, 143.6)):  # residual connections
        d.oval(a, c, 0.9, fill="#000000")
        d.line((a, c), (a, 8), (b, 8), (b, c - 1.9), arrow=">")

    # condition
    y = 40.4
    tokens(d, 0.3, 34.3, 11.4, ("#7f7f7f",), name="Summary")
    d.text(0, 38.4, r"Summary $\mathbf{h}$", anchor="l", size=7.5)
    d.text(0, y + 2.5, r"Time $t$", anchor="l", size=7.5)
    clock(d, 11, y + 2.5)
    box(d, 16, y - 2.6, 9, 5.2, "MLP", LAVENDER)
    d.line((11.7, 35.45), (20.5, 35.45), (20.5, y - 2.6), arrow=">")
    d.line((12.9, y + 2.5), (14.0, y + 2.5), (14.0, y), (16, y), arrow=">")
    d.line((25, y), (137.8, y), (137.8, c + 1.8), line=PURPLE, arrow=">")
    d.text(27.2, y - 2.0, r"$\mathbf{c}$", color=PURPLE)
    for x, end, symbol in ((39.5, c + 3.8, r"$\bm{\gamma}_1,\bm{\beta}_1$"), (100.6, c + 1.8, r"$\mathbf{g}_1$"), (118.5, c + 3.8, r"$\bm{\gamma}_2,\bm{\beta}_2$"), (137.8, None, r"$\mathbf{g}_2$")):
        if end:
            d.line((x, y), (x, end), line=PURPLE, arrow=">")
        d.text(x - 0.9, 33.6, symbol, anchor="r", size=7.5, color=PURPLE)

    # output
    d.line((145.5, c), (151.1, c), arrow=">")
    box(d, 151.1, c - 3.8, 12.8, 7.6, r"LN\\Linear")
    d.line((157.5, c + 3.8), (157.5, 32.2), arrow=">")
    plot(d, 151.5, 32.2, 12, 8, ([0.5 - 0.8 * (v - 0.42) for v in NOISY], RED, False, 0.7), name="Velocity")
    d.text(157.2, 42.4, r"Velocity $\widehat{\mathbf{Q}}_t$", size=7.5)


def fuse(d: Diagram, x0, y0, fill, last: str) -> None:
    """Common tail of three experts: add the modulated token, join the variate token, output network."""
    x = x0 + 19.9
    op(d, x, y0 + 33.4, "$+$", 3.6)
    d.text(x, y0 + 27.9, r"$\widetilde{\mathbf{H}}$", size=7.5)
    d.line((x, y0 + 29.4), (x, y0 + 31.6), arrow=">")
    d.line((x, y0 + 35.2), (x, y0 + 37.0), arrow=">")
    box(d, x0 + 9.9, y0 + 37.0, 20, 4.4, "Concat, LN")
    d.text(x0 + 4.6, y0 + 39.2, r"$\mathbf{V}$", size=7.5)
    d.line((x0 + 6.4, y0 + 39.2), (x0 + 9.9, y0 + 39.2), arrow=">")
    d.line((x, y0 + 41.4), (x, y0 + 43.2), arrow=">")
    box(d, x0 + 9.9, y0 + 43.2, 20, 4.4, last, fill)


def trend_expert(d: Diagram, x0, y0, fill) -> None:
    d.poly([(x0 + u, y0 + v) for u, v in ((3, 16.4), (14, 16.4), (10.3, 20.5), (14, 24.6), (3, 24.6), (6.7, 20.5))], fill=fill)  # bottleneck
    d.line((x0 + 8.5, y0 + 13.7), (x0 + 8.5, y0 + 16.4), arrow=">")
    d.text(x0 + 14.4, y0 + 20.5, r"rank $r$", anchor="l", **SMALL)
    d.line((x0 + 8.5, y0 + 24.6), (x0 + 8.5, y0 + 33.4), (x0 + 18.1, y0 + 33.4), arrow=">")
    d.line((x0 + 8.5, y0 + 14.8), (x0 + 30.7, y0 + 14.8), (x0 + 30.7, y0 + 16.4), arrow=">")
    box(d, x0 + 23.2, y0 + 16.4, 15, 8.6, r"mean, slope,\\last $-$ first", fill)
    box(d, x0 + 24.7, y0 + 26.8, 12, 4.4, "Linear")
    d.line((x0 + 30.7, y0 + 25.0), (x0 + 30.7, y0 + 26.8), arrow=">")
    d.line((x0 + 30.7, y0 + 31.2), (x0 + 30.7, y0 + 33.4), (x0 + 21.7, y0 + 33.4), arrow=">")
    fuse(d, x0, y0, fill, "Gated MLP")


def spectral_expert(d: Diagram, x0, y0, fill) -> None:
    mid = y0 + 18.4
    box(d, x0 + 3, mid - 2.4, 11, 4.8, "FFT", fill)
    d.line((x0 + 8.5, y0 + 13.7), (x0 + 8.5, mid - 2.4), arrow=">")
    rng, n, s = random.Random(3), 6, 1.2
    with d.group("Complex filter matrix"):
        for i in range(n):
            for j in range(n):
                shade = "#e07b1a" if i == j else rng.choice(("#fef6ef", "#fbe5d5", "#f8d3b5"))
                d.rect(x0 + 17.2 + s * j, mid + s * (i - n / 2), s, s, fill=shade, line=WHITE, lw=0.25)
        d.rect(x0 + 17.2, mid - s * n / 2, n * s, n * s, lw=0.5)
    d.text(x0 + 20.8, mid + 5.4, r"$\mathbf{W}_{f}$", size=7.5)
    box(d, x0 + 27.2, mid - 2.4, 11, 4.8, "FFT$^{-1}$", fill)
    d.line((x0 + 14, mid), (x0 + 17.2, mid), arrow=">")
    d.line((x0 + 24.4, mid), (x0 + 27.2, mid), arrow=">")
    box(d, x0 + 26.7, y0 + 26.8, 12, 4.4, "Linear")
    d.line((x0 + 32.7, mid + 2.4), (x0 + 32.7, y0 + 26.8), arrow=">")
    d.line((x0 + 32.7, y0 + 31.2), (x0 + 32.7, y0 + 33.4), (x0 + 21.7, y0 + 33.4), arrow=">")
    fuse(d, x0, y0, fill, "MLP")


def variate_expert(d: Diagram, x0, y0, fill) -> None:
    x, color = x0 + 19.9, EXPERTS["Cross-variate"][3]
    box(d, x0 + 2.2, y0 + 16.2, 12.6, 7.2, r"mean, std\\Linear", fill)
    d.line((x0 + 8.5, y0 + 13.7), (x0 + 8.5, y0 + 16.2), arrow=">")
    op(d, x, y0 + 19.8, "$+$", 3.6)
    d.line((x0 + 14.8, y0 + 19.8), (x - 1.8, y0 + 19.8), arrow=">")
    d.text(x0 + 29.4, y0 + 19.8, r"$\widetilde{\mathbf{H}}+\mathbf{V}$", size=7.5)
    d.line((x0 + 25.0, y0 + 19.8), (x + 1.8, y0 + 19.8), arrow=">")
    d.line((x, y0 + 21.6), (x, y0 + 23.0), arrow=">")
    box(d, x - 4, y0 + 23.0, 8, 3.8, "LN")
    d.line((x, y0 + 26.8), (x, y0 + 28.6), arrow=">")
    rows = {0: y0 + 29.6, 1: y0 + 34.6, 2: y0 + 39.6}
    c_x, r_x = [x - 7.5 + 3 * i for i in range(6)], [x - 4.5 + 4.5 * i for i in range(3)]
    with d.group("Attention through learned slots"):
        for a in c_x:
            for b in r_x:
                d.line((a, rows[0]), (b, rows[1]), line=color, lw=0.4)
                d.line((b, rows[1]), (a, rows[2]), line=color, lw=0.4)
        for a in c_x:
            d.oval(a, rows[0], 2.0, lw=0.5)
            d.oval(a, rows[2], 2.0, lw=0.5)
        for b in r_x:
            d.oval(b, rows[1], 2.2, fill=color, lw=0.5)
    for y, text in ((rows[0], r"$C$ tokens"), (rows[1], r"$R$ slots"), (rows[2], r"$C$ tokens")):
        d.text(x0 + 1.4, y, text, anchor="l", **SMALL)
    for y in (rows[0] + 2.3, rows[1] + 1.9):
        d.text(x0 + 38.8, y, "attention", anchor="r", **SMALL)
    d.line((x, rows[2] + 1.0), (x, y0 + 43.2), arrow=">")
    d.text(x + 9.4, rows[2] + 0.3, r"$\mathbf{O}$", anchor="l", size=7.5)
    box(d, x0 + 9.9, y0 + 43.2, 20, 4.4, r"$\mathbf{O}+\mathrm{FFN}(\mathbf{O})$", fill)


def burst_expert(d: Diagram, x0, y0, fill) -> None:
    d.line((x0 + 8.5, y0 + 13.7), (x0 + 8.5, y0 + 15.6), arrow=">")
    with d.group("Dilated convolutions"):
        d.rect(x0 + 1.6, y0 + 15.6, 17.2, 10.0, fill=WHITE, r=0.6, lw=0.5)
        for row, dilation in enumerate((1, 2, 4)):
            y = y0 + 17.4 + 3.2 * row
            d.text(x0 + 2.2, y, f"{dilation}", anchor="l", **SMALL)
            for i in range(9):
                used = abs(i - 4) in (0, dilation)
                d.oval(x0 + 5.6 + 1.48 * i, y, 1.25, fill="#dba800" if used else WHITE, lw=0.4)
    d.text(x0 + 1.8, y0 + 27.4, "dilated conv.", anchor="l", **SMALL)
    d.line((x0 + 18.8, y0 + 17.8), (x0 + 21.4, y0 + 17.8), arrow=">")
    box(d, x0 + 21.4, y0 + 15.6, 17.2, 4.4, "Gated conv.", fill)
    d.line((x0 + 30.7, y0 + 20.0), (x0 + 30.7, y0 + 21.4), arrow=">")
    box(d, x0 + 21.4, y0 + 21.4, 17.2, 4.4, "mean, std, peak", fill)
    d.line((x0 + 30.7, y0 + 25.8), (x0 + 30.7, y0 + 27.2), arrow=">")
    box(d, x0 + 24.7, y0 + 27.2, 12, 4.2, "Linear")
    d.line((x0 + 30.7, y0 + 31.4), (x0 + 30.7, y0 + 33.4), (x0 + 21.7, y0 + 33.4), arrow=">")
    fuse(d, x0, y0, fill, "SwiGLU")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES
    for name, build in (("fig_architecture", architecture), ("fig_denoiser", denoiser)):
        diagram = build()
        diagram.write_pdf(out / f"{name}.pdf")
        diagram.write_vsdx(out / f"{name}.vsdx")
        print(f"{name}: {diagram.width} x {diagram.height} mm")
