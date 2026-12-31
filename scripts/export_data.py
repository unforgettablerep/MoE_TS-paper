"""Export the result files of the TS_MoE code repository to the small CSV files in data/.

Usage: python scripts/export_data.py /path/to/TS_MoE

Only reads the code repository. Run it again after new experiments, then run
build_tables.py, build_figures.py and check_numbers.py. Three files in data/ are
not produced here: published_l96.csv (copied from the baseline papers),
selection_protocols.csv (copied from the experiment notes of the code repository)
and untrained_parameters.csv (written by check_untrained_modules.py). In
lookback.csv only the rows of CoDeF are replaced.
"""
import csv
import glob
import json
import os
import sys

import openpyxl

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Exchange", "Solar", "Illness", "CESNET", "PEMS03", "PEMS08"]
CONFIG_KEYS = [
    "revin", "e_layers", "d_model", "d_ff", "variate_rank", "causal_kernel_size", "routing_mode", "router_temp",
    "diffusion_type", "diff_steps", "sample_num", "noise_scale", "res_gate_bias", "diff_loss_weight", "diff_loss_type",
    "rollout_align_weight", "critic_mode", "critic_weight", "dropout", "learning_rate", "weight_decay", "batch_size",
    "train_epochs", "patience", "seed",
]
# The ablation workbook stores the tuned reference with three decimals. Where a later search left the
# configuration unchanged, the full-precision value is taken from its result file. For the other cells
# these four-decimal MSE values come from the experiment notes of the code repository (H=96 directly,
# H=336 from the two-horizon mean).
REFERENCE_MSE = {
    ("ETTm1", 96): 0.3378, ("ETTm1", 336): 0.4124, ("Weather", 336): 0.2757, ("Solar", 96): 0.1941, ("Solar", 336): 0.2331,
    ("CESNET", 96): 0.5071, ("CESNET", 336): 0.6455,
}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def write(name, header, rows):
    path = os.path.join(DATA, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def tsv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def benchmark(root):
    with open(os.path.join(root, "output/statistics/benchmark_matrix.csv"), encoding="utf-8") as fh:
        table = [r for r in csv.DictReader(fh) if r["status"] == "OK"]
    order = {d: i for i, d in enumerate(DATASETS)}
    precise = {}
    configs = []
    for path in glob.glob(os.path.join(root, "output/optuna/*_best_params.json")):
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        key = (rec["dataset"], int(rec["pred_len"]))
        precise[key] = (rec["test_mse"], rec["test_mae"])
        configs.append([*key, rec["metric"], rec["best_trial_number"], rec["val_loss"], rec["test_mse"], rec["test_mae"]]
                       + [rec["best_params"].get(k) for k in CONFIG_KEYS])
    rows = []
    for r in table:
        key = (r["dataset"], int(r["pred_len"]))
        model = "S-Mamba" if r["model"] == "S_Mamba" else r["model"]
        if model == "CoDeF":
            mse, mae, source = *precise[key], "hpo_json"
        else:
            mse, mae, source = r["mse"], r["mae"], "workbook"
        rows.append([*key, model, mse, mae, source])
    rows.sort(key=lambda r: (order[r[0]], r[1]))
    write("benchmark.csv", ["dataset", "horizon", "model", "mse", "mae", "source"], rows)
    configs.sort(key=lambda r: (order[r[0]], r[1]))
    write("codef_configs.csv", ["dataset", "horizon", "selection_metric", "best_trial", "val_loss", "test_mse", "test_mae"] + CONFIG_KEYS, configs)
    return precise


def ablation(root, precise):
    sheet = openpyxl.load_workbook(os.path.join(root, "output/ablation/codef-ablation.xlsx"), data_only=True)["Full Detail"]
    names = ["ETTm1", "Exchange", "Weather", "ECL", "Solar", "CESNET"]
    rows, block = [], None
    for line in list(sheet.iter_rows(values_only=True))[2:]:
        block = line[0] or block
        if block != "Full CoDeF" or line[1] in ("Avg", None):
            continue
        for i, name in enumerate(names):
            mse, mae = line[2 + 2 * i], line[3 + 2 * i]
            if isinstance(mse, (int, float)):
                key = (name, int(line[1]))
                if key in REFERENCE_MSE:
                    if abs(REFERENCE_MSE[key] - mse) > 0.00061:
                        raise ValueError(f"reference mismatch at {key}")
                    mse = REFERENCE_MSE[key]
                elif all(abs(round(a, 3) - b) < 1e-9 for a, b in zip(precise[key], (mse, mae))):
                    mse, mae = precise[key]
                rows.append([*key, "full_reference", mse, mae])
    for path in sorted(glob.glob(os.path.join(root, "output/ablation/*.tsv"))):
        variant = os.path.basename(path)[:-4]
        if variant != "ablation_summary":
            rows += [[r["dataset"], int(r["pred_len"]), variant, r["mse"], r["mae"]] for r in tsv(path)]
    write("ablation.csv", ["dataset", "horizon", "variant", "mse", "mae"], rows)


def sensitivity(root):
    rows = []
    for name in ("ETTm1", "Weather", "CESNET", "ECL"):
        for r in tsv(os.path.join(root, f"output/hyperparam/sensitivity_results_{name}.tsv")):
            rows.append([name, int(r["pred_len"]), r["sweep_param"], float(r["sweep_value"]), int(r["seed"]), r["mse"], r["mae"], r["source"]])
    write("sensitivity.csv", ["dataset", "horizon", "parameter", "value", "seed", "mse", "mae", "source"], rows)


def efficiency(root):
    base = os.path.join(root, "output/efficiency/v2")
    keys = ["infer_params", "total_params", "nfe", "infer_ms_per_batch", "peak_infer_vram_mb", "train_sec_per_epoch", "peak_train_vram_mb", "converged_mse", "converged_mae"]
    for source, target in (("main_efficiency.jsonl", "efficiency.csv"), ("channel_scaling.jsonl", "channel_scaling.csv")):
        rows = []
        for r in jsonl(os.path.join(base, source)):
            model = "S-Mamba" if r["model"] == "S_Mamba" else r["model"]
            rows.append([r["dataset"], r["pred_len"], r["enc_in"], model, r["infer_batch_size"], r.get("train_batch_size")] + [r["metrics"].get(k) for k in keys])
        write(target, ["dataset", "horizon", "channels", "model", "infer_batch", "train_batch"] + keys, rows)
    rows = [[r["dataset"], r["pred_len"], r["config_tag"], int(r["selected"]), r["routing_mode"], r["variate_rank"], r["diff_steps"], r["sample_num"], r["nfe"],
             r["metrics"]["infer_ms_per_batch"], r["metrics"]["test_mse"]] for r in jsonl(os.path.join(base, "codef_candidates.jsonl"))]
    write("codef_candidates.csv", ["dataset", "horizon", "candidate", "timed_in_table", "routing_mode", "variate_rank", "diff_steps", "sample_num", "nfe", "infer_ms_per_batch", "test_mse"], rows)


def lookback(root):
    """Take the results of scripts/increasing_lookback/run-lookback.sh for CoDeF; the other models keep their stored values."""
    source = os.path.join(root, "output/lookback/CoDeF.tsv")
    if not os.path.exists(source):
        print("lookback.csv: unchanged, no output/lookback/CoDeF.tsv")
        return
    with open(os.path.join(DATA, "lookback.csv"), encoding="utf-8") as fh:
        header, *stored = list(csv.reader(fh))
    new = {}
    for r in sorted(tsv(source), key=lambda r: r["timestamp"]):
        if r["status"].startswith("ok") and r["pred_len"] == "96" and r["dataset"] in {row[0] for row in stored}:
            values = {**r, "model": "CoDeF", "horizon": r["pred_len"], "source": "lookback_tsv"}
            new[r["dataset"], r["seq_len"]] = [values.get(name, "") for name in header]
    kept = [row for row in stored if row[1] != "CoDeF" or (row[0], row[2]) not in new]
    order = {row[0]: i for i, row in reversed(list(enumerate(stored)))}
    write("lookback.csv", header, sorted(kept + list(new.values()), key=lambda row: (order[row[0]], row[1] != "CoDeF", int(row[2]) if row[1] == "CoDeF" else 0)))


def mechanism(root):
    book = openpyxl.load_workbook(os.path.join(root, "output/mechanism/mechanism_metrics.xlsx"), data_only=True)
    stats = {r[0]: r for r in book["Regime Fingerprints"].iter_rows(min_row=2, values_only=True)}
    route = {r[0]: r for r in book["Routing & Gates"].iter_rows(min_row=2, values_only=True)}
    bands = {r[0]: r for r in book["Spectral Error Ratios"].iter_rows(min_row=2, values_only=True)}
    write("mechanism.csv",
          ["dataset", "horizon", "w_trend", "w_spectral", "w_variate", "w_burst", "gate_mean", "gate_std", "res_sigma", "band_low", "band_mid", "band_high",
           "autocorrelation", "spectral_concentration", "difference_std", "kurtosis", "correlation", "near_zero"],
          [[*route[d], *bands[d][2:], *stats[d][2:]] for d in route])


def case_study(root):
    book = openpyxl.load_workbook(os.path.join(root, "output/case_study/cesnet_case_study.xlsx"), data_only=True)
    lines = list(book.worksheets[0].iter_rows(values_only=True))
    write("cesnet_case_study.csv", [str(c) for c in lines[0]], lines[1:])


if __name__ == "__main__":
    source_root = sys.argv[1]
    ablation(source_root, benchmark(source_root))
    for step in (sensitivity, efficiency, lookback, mechanism, case_study):
        step(source_root)
