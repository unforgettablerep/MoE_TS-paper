"""Find the modules that the gradient shield leaves at their initial values.

Usage: python scripts/check_untrained_modules.py /path/to/TS_MoE

For each of the 48 tuned configurations the script builds the model, takes a few
AdamW steps on synthetic windows and lists the history-encoder parameters that
never receive a gradient and stay bit-identical. The parameter counts are then
taken from a model with the true number of variables and written to
data/untrained_parameters.csv. As a control, the same test runs once with
base_grad_scale=1, where every encoder parameter has to move.
"""
import csv
import importlib
import json
import math
import os
import sys
import types

import torch

CHANNELS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7, "Weather": 21, "ECL": 321, "Exchange": 8, "Solar": 137,
            "Illness": 7, "CESNET": 18, "PEMS03": 358, "PEMS08": 170}
HORIZONS = {"Illness": (24, 36, 48, 60), "PEMS03": (12, 24, 48, 96), "PEMS08": (12, 24, 48, 96)}
STEPS, WINDOWS, SMALL = 6, 4, 7


def build(module, params, length, horizon, channels):
    config = types.SimpleNamespace(seq_len=length, pred_len=horizon, enc_in=channels, c_out=channels, features="M", n_heads=4, **params)
    torch.manual_seed(int(params["seed"]))
    return module.Model(config)


def windows(length, horizon, channels, generator):
    time = torch.arange(length + horizon).float()[None, :, None]
    phase = 2 * math.pi * torch.rand(WINDOWS, 1, channels, generator=generator)
    slope = 0.01 * torch.randn(WINDOWS, 1, channels, generator=generator)
    noise = 0.3 * torch.randn(WINDOWS, length + horizon, channels, generator=generator)
    series = torch.sin(2 * math.pi * time / 24 + phase) + slope * time + noise
    return series[:, :length], series[:, length:]


def untrained(module, params, length, horizon):
    """Names of history-encoder parameters that no loss term ever updates."""
    model = build(module, params, length, horizon, SMALL)
    model.train()
    encoder = {n: p for n, p in model.named_parameters() if ".history_encoder." in n}
    before = {n: p.detach().clone() for n, p in encoder.items()}
    moved = set()
    optimizer = torch.optim.AdamW(model.get_main_parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    generator = torch.Generator().manual_seed(0)
    for step in range(STEPS):
        x, y = windows(length, horizon, SMALL, generator)
        optimizer.zero_grad()
        loss, _ = model.compute_train_loss(x, None, None, None, y, torch.nn.MSELoss(), epoch=6, step=step)
        loss.backward()
        moved |= {n for n, p in encoder.items() if p.grad is not None and bool(p.grad.abs().sum() > 0)}
        model.clip_gradients(1.0)
        optimizer.step()
    fixed = {n for n, p in encoder.items() if torch.equal(before[n], p.detach())}
    if fixed != set(encoder) - moved:
        raise RuntimeError("a parameter without gradient moved, or one with gradient did not")
    return fixed


def main(root):
    torch.set_num_threads(1)
    sys.path.insert(0, root)
    module = importlib.import_module("src.model.CoDeF")
    rows, modules = [], set()
    for dataset, channels in CHANNELS.items():
        length = 36 if dataset == "Illness" else 96
        for horizon in HORIZONS.get(dataset, (96, 192, 336, 720)):
            with open(os.path.join(root, f"output/optuna/CoDeF_{dataset}_pl{horizon}_best_params.json"), encoding="utf-8") as handle:
                params = json.load(handle)["best_params"]
            names = untrained(module, params, length, horizon)
            modules |= {n.split(".history_encoder.")[1].split(".")[0] for n in names}
            model = build(module, params, length, horizon, channels)
            sizes = dict(model.named_parameters())
            total = sum(p.numel() for p in model.get_main_parameters())
            rows.append([dataset, horizon, params["base_grad_scale"], total, sum(sizes[n].numel() for n in names)])
    if untrained(module, {**params, "base_grad_scale": 1.0}, length, horizon):
        raise RuntimeError("control failed: with base_grad_scale=1 every encoder parameter should move")
    target = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "untrained_parameters.csv")
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dataset", "horizon", "base_grad_scale", "parameters", "untrained"])
        writer.writerows(rows)
    shares = sorted(100 * r[4] / r[3] for r in rows)
    print("never trained:", ", ".join(sorted(modules)))
    print(f"share of the main parameters: {shares[0]:.1f}% to {shares[-1]:.1f}%, median {(shares[23] + shares[24]) / 2:.1f}%")


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
