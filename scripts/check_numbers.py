"""Compare the numbers quoted in the manuscript with the values in data/.

Usage: python scripts/check_numbers.py

Every check recomputes a statement from the CSV files, writes the sentence
fragment that should appear in the text and looks for it in the LaTeX source.
The script also checks the length and the numbers of the bullets in
highlights.docx, rebuilds the generated tables in a temporary folder and
compares them with tables/. The exit code is 1 if anything differs.
"""
import csv
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_tables as bt  # noqa: E402

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
ABSTRACT, INTRO, METHOD, EXPERIMENTS = "00_abstract", "01_introduction", "04_method", "05_experiments"
DISCUSSION, CONCLUSION, APPENDIX = "06_discussion", "07_conclusion", "09_appendix"
passed, failed, sources = 0, [], {}


def flat(text):
    return re.sub(r"\s+", " ", text.replace("~", " "))


def expect(section, fragment, condition=True):
    global passed
    if section not in sources:
        with open(os.path.join(ROOT, "sections", section + ".tex"), encoding="utf-8") as fh:
            sources[section] = flat(fh.read())
    if not condition:
        failed.append((section, "statement not supported by the data", fragment))
    elif flat(fragment) not in sources[section]:
        failed.append((section, "not found in the text", fragment))
    else:
        passed += 1


def f(value, digits=1):
    return bt.fmt(value, digits)


def sci(p, digits=1):
    mantissa, exponent = f"{p:.{digits}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def grouped(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def rank_position(errors):
    """Number of competitors with a strictly lower error than CoDeF."""
    return sum(v < errors["CoDeF"] for m, v in errors.items() if m != "CoDeF")


def friedman(cells, bench, k):
    table = np.array([[bench[c][m][k] for m in bt.MODELS] for c in cells])
    chi2 = stats.friedmanchisquare(*table.T).statistic
    n, m = table.shape
    value = (n - 1) * chi2 / (n * (m - 1) - chi2)
    return chi2, value, stats.f.sf(value, m - 1, (n - 1) * (m - 1))


def critical_difference(n, m=8):
    return stats.studentized_range.ppf(0.95, m, np.inf) / np.sqrt(2) * np.sqrt(m * (m + 1) / (6 * n))


cells, bench, shown, published = bt.load_benchmark()
configs = bt.read("codef_configs.csv")
core = [c for c in cells if not c[0].startswith("PEMS")]
ranked = [c for c in cells if c[0] != "Solar"]
ranked_core = [c for c in core if c[0] != "Solar"]
protocol = {(r["statistic"], r["metric"]): r for r in bt.read("selection_protocols.csv")}


def average(source, dataset, k=0):
    """Mean over the horizons for every model with a value at each horizon."""
    rows = [c for c in cells if c[0] == dataset]
    return {m: float(np.mean([source[c][m][k] for c in rows])) for m in bt.MODELS if all(m in source[c] for c in rows)}


def margin(errors):
    """CoDeF relative to the best other model in percent, and the name of that model."""
    best = min((m for m in errors if m != "CoDeF"), key=errors.get)
    return 100 * (errors["CoDeF"] / errors[best] - 1), best


# ------------------------------------------------------------- selection counts
count = {}
for name, subset in (("all", cells), ("core", core)):
    for k in (0, 1):
        position = [rank_position({m: v[k] for m, v in shown[c].items()}) for c in subset]
        count[name, k] = (sum(p == 0 for p in position), sum(p <= 1 for p in position))
either = sum(any(rank_position({m: v[k] for m, v in shown[c].items()}) <= 1 for k in (0, 1)) for c in core)
rank44 = [bt.ranks(ranked, bench, k) for k in (0, 1)]
rank36 = [bt.ranks(ranked_core, bench, k) for k in (0, 1)]
worse36 = [sum(v[3] < 0.05 and v[1] > v[2] for v in bt.pairwise(ranked_core, bench, k).values()) for k in (0, 1)]
for k, metric in enumerate(("mse", "mae")):
    stored = [int(protocol["lowest_error", metric]["test_selected"]), int(protocol["two_lowest", metric]["test_selected"])]
    same = stored == list(count["core", k]) and abs(float(protocol["mean_rank", metric]["test_selected"]) - rank36[k]["CoDeF"]) < 1e-3
    if not same or int(protocol["baselines_significantly_worse", metric]["test_selected"]) != worse36[k]:
        failed.append(("data", "selection_protocols.csv disagrees with benchmark.csv", metric))
if int(protocol["two_lowest_in_mse_or_mae", "both"]["test_selected"]) != either:
    failed.append(("data", "selection_protocols.csv disagrees with benchmark.csv", "either"))
val_rank = [float(protocol["mean_rank", m]["validation_selected"]) for m in ("mse", "mae")]
val = lambda name, metric="": float(protocol[name, metric]["validation_selected"])

first_mse, top_mse = count["all", 0]
first_mae, top_mae = count["all", 1]
expect(ABSTRACT, f"the lowest MSE in {first_mse} settings and the best mean MSE rank among eight models ({f(rank44[0]['CoDeF'], 2)})",
       rank44[0]["CoDeF"] == min(rank44[0].values()))
expect(ABSTRACT, f"its mean MSE rank over {len(ranked_core)} settings moves from {f(rank36[0]['CoDeF'], 2)} to {f(val_rank[0], 2)}")
expect(EXPERIMENTS, f"it has the lowest MSE in {first_mse} cases and is among the two best models in {top_mse}. For MAE the counts are {first_mae} and {top_mae}.")
expect(CONCLUSION, f"the lowest MSE in {first_mse} of {len(cells)} settings and the best mean rank among eight models")
expect(CONCLUSION, f"the mean MSE rank over {len(ranked_core)} settings is {f(val_rank[0], 2)}, and only two of the seven baselines remain significantly worse")

# ------------------------------------------------------------------ introduction
mechanism = {r["dataset"]: r for r in bt.read("mechanism.csv")}
for column, sentence in (("correlation", "the mean absolute correlation between variables ranges from {} on {} to {} on {}"),
                         ("difference_std", "relative to that of the series, ranges from {} on {} to {} on {}")):
    order = sorted(mechanism, key=lambda d: float(mechanism[d][column]))
    expect(INTRO, sentence.format(f(mechanism[order[0]][column], 2), order[0], f(mechanism[order[-1]][column], 2), order[-1]))
band = lambda d, name="band_low": 100 * (1 - float(mechanism[d][name]))
expect(INTRO, f"removes about {f(np.mean([band('ECL'), band('Solar')]), 0)}\\% of the low-frequency error", abs(band("ECL") - band("Solar")) < 1)

# ------------------------------------------------------------------------ method
share = [100 * float(r["untrained"]) / float(r["parameters"]) for r in bt.read("untrained_parameters.csv")]
expect(METHOD, f"hold between {f(min(share))}\\% and {f(max(share))}\\% of the model parameters (median {f(np.median(share))}\\%)", len(share) == 48)
expect(METHOD, "between $-4.5$ and $-0.5$, so the gate opens from an initial value between {} and {}".format(*(f(1 / (1 + np.exp(-b)), 2) for b in (-4.5, -0.5))))

# ------------------------------------------------------------------------- setup
differences = {}
for m in ("S-Mamba", "iTransformer", "PatchTST", "Crossformer", "DLinear", "TimePro"):
    both = [c for c in cells if c[0] != "Solar" and m in bench[c] and m in published.get(c, {})]
    differences[m] = np.mean([100 * (bench[c][m][0] / published[c][m][0] - 1) for c in both])
expect(EXPERIMENTS, f"by $-{f(-min(differences.values()))}\\%$ to $+{f(max(differences.values()))}\\%$ in MSE when averaged over settings")
solar = [c for c in cells if c[0] == "Solar"]
expect(EXPERIMENTS, "On Solar, the values of S-Mamba, iTransformer, PatchTST, Crossformer and DLinear equal those reported in",
       all(bench[c][m] == published[c][m] for c in solar for m in ("S-Mamba", "iTransformer", "PatchTST", "Crossformer", "DLinear")))
batches = sorted(int(r["batch_size"]) for r in configs)
expect(EXPERIMENTS, f"(batch sizes {batches[0]} to {batches[-1]})")
path = Counter(r["diffusion_type"] for r in configs)
top2 = sum(r["routing_mode"] == "topk" for r in configs)
critics_off = sum(r["critic_mode"] == "off" for r in configs)
raw = Counter(r["dataset"] for r in configs if r["revin"] == "0")
expect(EXPERIMENTS, f"Of the 48 configurations, {path['rectified_flow']} use the linear path and {path['edm_bridge']} the cosine path, {top2} use top-2 routing, "
       f"{critics_off} train without critics, and {sum(raw.values())} work without window normalization (all settings of Solar and PEMS03 and three of PEMS08)",
       raw == Counter(Solar=4, PEMS03=4, PEMS08=3))
trials = [int(r["best_trial"]) for r in configs]
expect(EXPERIMENTS, f"the index of the selected trial reaches {max(trials)} (median {f(np.median(trials), 0)})", {r["selection_metric"] for r in configs} == {"mse"})
expect(EXPERIMENTS, "for at most 15 epochs (20 on PEMS, 25 on Illness)",
       {(r["dataset"][:4], r["train_epochs"]) for r in configs if r["train_epochs"] != "15"} == {("PEMS", "20"), ("Illn", "25")})
expect(EXPERIMENTS, "for five epochs (seven on Illness)", {(r["dataset"], r["patience"]) for r in configs if r["patience"] != "5"} == {("Illness", "7")})
expect(EXPERIMENTS, "The main experiments use one seed (2023)", {r["seed"] for r in configs} == {"2023"})
expect(METHOD, "with $M=4$ and $K\\in\\{2,4,8\\}$ in the main experiments", {r["sample_num"] for r in configs} == {"4"} and {r["diff_steps"] for r in configs} == {"2", "4", "8"})

# ------------------------------------------------------------------ main results
lead = {k: {d: margin(average(shown, d, k)) for d in bt.DATASETS} for k in (0, 1)}
mse = lead[0]
wins = [sum(v[0] < 0 for v in lead[k].values()) for k in (0, 1)]
expect(EXPERIMENTS, f"the lowest average MSE on {WORDS[wins[0]]} of the twelve datasets and, before rounding, the lowest average MAE on {WORDS[wins[1]]}")
expect(EXPERIMENTS, f"on Solar, where the average MSE is {f(-mse['Solar'][0])}\\% below that of {mse['Solar'][1]}, on Illness ({f(-mse['Illness'][0])}\\% below {mse['Illness'][1]}), "
       f"on PEMS08 ({f(-mse['PEMS08'][0])}\\%) and on PEMS03 ({f(-mse['PEMS03'][0])}\\% below {mse['PEMS03'][1]})")
small = [-mse[d][0] for d in ("ETTh1", "ETTh2", "ETTm2", "Exchange")]
expect(EXPERIMENTS, f"On ETTh1, ETTh2, ETTm2 and Exchange they lie between {f(min(small))}\\% and {f(max(small))}\\%. On CESNET the margin is {f(-mse['CESNET'][0])}\\%")
ecl = average(shown, "ECL")
expect(EXPERIMENTS, f"where {mse['Weather'][1]} has the lowest MSE and CoDeF is {f(mse['Weather'][0])}\\% above it, on ECL, where {WORDS[rank_position(ecl)]} baselines have lower average MSE "
       f"and the gap to {mse['ECL'][1]} is {f(mse['ECL'][0])}\\%, and on ETTm1, where {mse['ETTm1'][1]} is ahead by {f(mse['ETTm1'][0])}\\% in MSE")
single = {c: margin({m: v[0] for m, v in shown[c].items()}) for c in cells}
expect(EXPERIMENTS, f"On Illness CoDeF leads for $H=24$, 36 and 60 but is {f(single['Illness', 48][0])}\\% behind {single['Illness', 48][1]} for $H=48$",
       all(single["Illness", h][0] < 0 for h in (24, 36, 60)))
expect(EXPERIMENTS, f"On Solar the advantage in MSE holds at all horizons, whereas {WORDS[rank_position({m: v[1] for m, v in shown['Solar', 96].items()})]} baselines have lower MAE for $H=96$",
       all(single[c][0] < 0 for c in solar))
change = {m: [100 * (bench[c]["CoDeF"][0] / bench[c][m][0] - 1) for c in cells if m in bench[c]] for m in ("TimeBridge", "S-Mamba", "TimePro")}
expect(EXPERIMENTS, "the MSE of CoDeF is on average {}\\% lower than that of TimeBridge, {}\\% lower than that of S-Mamba and {}\\% lower than that of TimePro. The medians are {}\\%, {}\\% and {}\\%".format(
    *(f(-np.mean(v)) for v in change.values()), *(f(-np.median(v)) for v in change.values())))
expect(EXPERIMENTS, "seven of the eight configurations selected on PEMS03 and PEMS08 work without window normalization", raw["PEMS03"] + raw["PEMS08"] == 7)
itr = [average(s, "PEMS03")["iTransformer"] for s in (published, bench) if s is bench] + [np.mean([published[c]["iTransformer"][0] for c in cells if c[0] == "PEMS03"])]
expect(EXPERIMENTS, f"(average MSE {f(itr[1], 3)} instead of {f(itr[0], 3)})")

public = {}
for d in {c[0] for c in published}:
    rows = [c for c in cells if c[0] == d]
    public[d] = {m: np.mean([published[c][m][0] for c in rows]) for m in published[rows[0]] if all(m in published[c] for c in rows)}
    public[d]["CoDeF"] = average(bench, d)["CoDeF"]
public = {d: margin(v) for d, v in public.items()}
expect(EXPERIMENTS, f"the margin on this dataset shrinks from {f(-mse['PEMS03'][0])}\\% to {f(-public['PEMS03'][0])}\\%")
expect(EXPERIMENTS, "On ETTh1 the lead disappears when the published values of TimePro are used", public["ETTh1"][0] > 0 and public["ETTh1"][1] == "TimePro")
expect(APPENDIX, "remains ahead in MSE on ETTh2 (by {}\\%), ETTm2 ({}\\%), Exchange ({}\\%), Solar ({}\\%), PEMS03 ({}\\%) and PEMS08 ({}\\%)".format(
    *(f(-public[d][0]) for d in ("ETTh2", "ETTm2", "Exchange", "Solar", "PEMS03", "PEMS08"))))
expect(APPENDIX, "It is behind on ETTh1 ({}\\%), ETTm1 ({}\\%), Weather ({}\\%) and ECL ({}\\%)".format(*(f(public[d][0]) for d in ("ETTh1", "ETTm1", "Weather", "ECL"))))

five = ("S-Mamba", "iTransformer", "PatchTST", "Crossformer", "DLinear")
shared = [c for c in cells if all(m in published.get(c, {}) for m in five)]
tally = []
for pick in (lambda c, m, k: bench[c][m][k], lambda c, m, k: published[c][m][k], lambda c, m, k: min(bench[c][m][k], published[c][m][k])):
    tally.append([sum(all(bench[c]["CoDeF"][k] <= pick(c, m, k) for m in five) for c in shared) for k in (0, 1)])
expect(APPENDIX, f"({len(shared)} settings). With the values used in this paper CoDeF has the lowest MSE in {tally[0][0]} settings and the lowest MAE in {tally[0][1]}. "
       f"With the published values the counts are {tally[1][0]} and {tally[1][1]}. If each baseline is represented by the lower of its two values, they are {tally[2][0]} and {tally[2][1]}.")

# -------------------------------------------------------------------- statistics
tests = [friedman(ranked, bench, k) for k in (0, 1)]
fragment = [f"$\\chi^2={f(t[0])}$, $F={f(t[1])}$, $p={sci(t[2])}$" for t in tests]
expect(EXPERIMENTS, f"for MSE ({fragment[0]}) and MAE ({fragment[1]})", len(ranked) == 44)
cd44 = critical_difference(44)
beyond = [{m for m in bt.MODELS[1:] if r[m] - r["CoDeF"] > cd44} for r in rank44]
expect(EXPERIMENTS, "Its distance exceeds the critical difference for every baseline except TimeBridge.", all(b == set(bt.MODELS[1:]) - {"TimeBridge"} for b in beyond))
expect(EXPERIMENTS, f"The Nemenyi critical difference is {f(cd44, 2)}.")
expect(EXPERIMENTS, f"(critical difference {f(critical_difference(36), 2)})")
pairs = [bt.pairwise(ranked, bench, k) for k in (0, 1)]
tb = pairs[0]["TimeBridge"]
expect(EXPERIMENTS, f"significant for all seven baselines, with the smallest margin against TimeBridge ({tb[1]} wins and {tb[2]} losses in MSE, $p={f(tb[3], 4)}$)",
       all(v[3] < 0.05 for p in pairs for v in p.values()) and max(v[3] for p in pairs for v in p.values()) == tb[3])
blocks = [d for d in bt.DATASETS if d != "Solar"]
by_dataset = {(d, 0): {m: tuple(average(bench, d, k)[m] for k in (0, 1)) for m in bt.MODELS} for d in blocks}
rank11 = [bt.ranks(list(by_dataset), by_dataset, k) for k in (0, 1)]
cd11 = critical_difference(11)
outside = [{m for m in bt.MODELS[1:] if r[m] - r["CoDeF"] > cd11} for r in rank11]
pairs11 = [bt.pairwise(list(by_dataset), by_dataset, k) for k in (0, 1)]
expect(EXPERIMENTS, f"the best mean ranks ({f(rank11[0]['CoDeF'], 2)} for MSE and {f(rank11[1]['CoDeF'], 2)} for MAE), the critical difference grows to {f(cd11, 2)}, "
       "and only iTransformer, DLinear and Crossformer remain outside it.", outside == [{"iTransformer", "DLinear", "Crossformer"}] * 2)
expect(EXPERIMENTS, f"with a largest $p$ of {f(pairs11[0]['TimeBridge'][3], 3)} for TimeBridge in MSE", max(v[3] for p in pairs11 for v in p.values()) == pairs11[0]["TimeBridge"][3])

# ------------------------------------------------------------ selection criteria
for label, a, b in (("Settings with the lowest error (of 40)", 0, "lowest_error"), ("Settings among the two lowest (of 40)", 1, "two_lowest")):
    expect(EXPERIMENTS, f"{label} & {count['core', 0][a]} & {count['core', 1][a]} & {val(b, 'mse'):.0f} & {val(b, 'mae'):.0f}")
expect(EXPERIMENTS, f"Mean rank among eight models & {f(rank36[0]['CoDeF'], 2)} & {f(rank36[1]['CoDeF'], 2)} & {f(val_rank[0], 2)} & {f(val_rank[1], 2)}")
expect(EXPERIMENTS, f"Baselines with significantly higher error (of 7) & {worse36[0]} & {worse36[1]} & {val('baselines_significantly_worse', 'mse'):.0f} & {val('baselines_significantly_worse', 'mae'):.0f}")
expect(EXPERIMENTS, f"the lowest MSE in {val('lowest_error', 'mse'):.0f} of 40 settings instead of {count['core', 0][0]}, and its mean MSE rank over 36 settings moves from "
       f"{f(rank36[0]['CoDeF'], 2)} to {f(val_rank[0], 2)}")
expect(EXPERIMENTS, f"TimeBridge therefore ranks at {f(rank36[0]['TimeBridge'], 2)} or better, ahead of CoDeF.", rank36[0]["TimeBridge"] < val_rank[0])
better_mae = int(protocol["settings_with_higher_mae_than_validation_selected", "mae"]["test_selected"])
bound = rank36[1]["TimeBridge"] + better_mae / 36
expect(EXPERIMENTS, f"In MAE the control is worse in all but {WORDS[better_mae]} of the 36 settings, which gives at most {f(bound, 2)} for TimeBridge against {f(val_rank[1], 2)} for CoDeF.", bound < val_rank[1])
lower = int(protocol["settings_with_lower_validation_loss_than_validation_selected", ""]["test_selected"])
expect(EXPERIMENTS, f"In {lower} of the 40 settings the final configuration also has a lower validation loss than the control, which reflects the additional trials. In the other {40 - lower}")
exchange = [r for r in configs if (r["dataset"], r["horizon"]) == ("Exchange", "720")][0]
expect(EXPERIMENTS, f"the validation loss rises from {f(val('exchange_720_validation_loss'), 3)} to {f(exchange['val_loss'], 3)} while the test MSE falls by "
       f"{f(val('exchange_720_error', 'mse') - float(exchange['test_mse']), 3)} to {f(exchange['test_mse'], 3)}")
expect(EXPERIMENTS, f"Its validation split contains only {7588 - int(7588 * 0.7) - int(7588 * 0.2) - 720 + 1} windows.")
expect(EXPERIMENTS, f"the validation loss prefers no normalization ({f(val('illness_36_validation_loss_without_normalization'), 3)} against {f(val('illness_36_validation_loss_with_normalization'), 3)}), "
       f"but the test MSE is then {f(val('illness_36_error_without_normalization', 'mse'), 2)} instead of {f(val('illness_36_error_with_normalization', 'mse'), 2)}")
moved = val_rank[0] - rank36[0]["CoDeF"]
order36 = sorted(rank36[0].values())
expect(DISCUSSION, f"On the same 36 settings the mean MSE rank of CoDeF moves by {f(moved)} positions between the two criteria, about twice the distance between the second and the fifth model",
       1.75 < moved / (order36[4] - order36[1]) < 2.25)
expect(INTRO, f"the mean MSE rank over {len(ranked_core)} settings moves from {f(rank36[0]['CoDeF'], 2)} to {f(val_rank[0], 2)}")

# ---------------------------------------------------------------------- ablation
cell = defaultdict(dict)
for r in bt.read("ablation.csv"):
    cell[r["variant"]][r["dataset"], int(r["horizon"])] = float(r["mse"])
reference = cell["full_reference"]
grid = [(d, h) for d in ("ETTm1", "Exchange", "Weather", "ECL", "Solar", "CESNET") for h in (96, 336)]
runs = defaultdict(list)
for r in bt.read("sensitivity.csv"):
    if (r["parameter"], float(r["value"])) in bt.REFERENCE_POINTS[r["dataset"]]:
        runs[r["dataset"], int(r["seed"])].append(float(r["mse"]))
hardware = ("ETTm1", "Weather", "CESNET", "ECL")
seed_means = {d: np.array([np.mean(runs[d, s]) for s in (2023, 2024, 2025)]) for d in hardware}
spread = {d: 100 * v.std(ddof=1) / v.mean() for d, v in seed_means.items()}
tuned = {v: {c: 100 * (cell[v][c] / reference[c] - 1) for c in grid if c in cell[v]} for v in cell}
rerun = {v: {d: 100 * (cell[v][d, 96] / seed_means[d][0] - 1) for d in hardware if (d, 96) in cell[v]} for v in cell}
main_variants = [v for v, _ in bt.VARIANTS]

residual, gate = tuned["no_diffusion"], tuned["no_res_gate_sigma"]
branch_same = f(residual["ECL", 96], 0) == f(rerun["no_diffusion"]["ECL"], 0)
expect(ABSTRACT, f"Removing the residual branch raises the mean squared error (MSE) by {f(residual['ECL', 96], 0)}\\% at horizon 96 on electricity data with 321 variables", branch_same)
expect(INTRO, f"the MSE on electricity data with 321 variables rises by {f(residual['ECL', 96], 0)}\\% at $H=96$", branch_same)
expect(DISCUSSION, f"removing the branch raises the MSE by {f(residual['ECL', 96], 0)}\\% at $H=96$, many times the variation between seeds, whereas on ETTm1 and Weather the branch changes little",
       branch_same and rerun["no_diffusion"]["ECL"] > 20 * spread["ECL"] and all(abs(rerun["no_diffusion"][d]) < 2 * spread[d] for d in ("ETTm1", "Weather")))
expect(EXPERIMENTS, f"Removing it raises MSE by {f(np.mean(list(residual.values())))}\\% on average against the tuned reference, with higher error in {WORDS[sum(x > 0 for x in residual.values())]} of twelve settings. "
       f"The largest changes are those on ECL ({f(residual['ECL', 96])}\\% at $H=96$ and {f(residual['ECL', 336])}\\% at $H=336$) and the uncertain one on Exchange at $H=336$ ({f(residual['Exchange', 336])}\\%). "
       f"On the same hardware the ECL result is confirmed at {f(rerun['no_diffusion']['ECL'])}\\%. CESNET changes by {f(rerun['no_diffusion']['CESNET'])}\\%, about one standard deviation between seeds",
       0.75 < rerun["no_diffusion"]["CESNET"] / spread["CESNET"] < 1.25 and rerun["no_diffusion"]["ETTm1"] < 0 and rerun["no_diffusion"]["Weather"] < 0
       and set(sorted(residual, key=residual.get)[-3:]) == {("ECL", 96), ("ECL", 336), ("Exchange", 336)})
expect(EXPERIMENTS, f"Removing both raises MSE by {f(np.mean(list(gate.values())))}\\% on average, with higher error in {WORDS[sum(x > 0 for x in gate.values())]} of twelve settings. "
       f"The largest increase, {f(gate['Exchange', 336])}\\% on Exchange at $H=336$, falls under the caution above. On the same hardware the increase is {f(rerun['no_res_gate_sigma']['ETTm1'])}\\% on ETTm1, "
       f"{WORDS[round(rerun['no_res_gate_sigma']['ETTm1'] / spread['ETTm1'])]} times the seed standard deviation, and {f(rerun['no_res_gate_sigma']['CESNET'])}\\% on CESNET.", max(gate, key=gate.get) == ("Exchange", 336))
unbounded = {c: 100 * (cell["no_res_gate_sigma"][c] / cell["no_diffusion"][c] - 1) for c in grid}
harmful = [unbounded[d, h] for d in ("ETTm1", "Exchange") for h in (96, 336)]
helpful = [unbounded[d, h] for d in ("Weather", "ECL", "Solar") for h in (96, 336)]
smallest = sorted({d for d, _ in grid}, key=lambda d: float(mechanism[d]["gate_mean"]))[:2]
expect(EXPERIMENTS, "On ETTm1 and Exchange, the datasets of this table with the smallest gates (Section \\ref{sec:mechanism}), the correction without bounds is worse than no correction at both horizons, "
       f"by {f(min(harmful), 0)}\\% to {f(max(harmful), 0)}\\%. On Weather, ECL and Solar it is better than none.", min(harmful) > 0 and max(helpful) < 0 and set(smallest) == {"ETTm1", "Exchange"})
expect(ABSTRACT, "on two other datasets a correction without scale and gate is worse than none", min(harmful) > 0)
expect(INTRO, "on ETTm1 and Exchange, a correction without scale and gate is worse than no correction at all", min(harmful) > 0)
expect(DISCUSSION, "on ETTm1 and Exchange a correction without bounds is worse than none", min(harmful) > 0)
exchange336 = {v: tuned[v]["Exchange", 336] for v in main_variants}
raised, level = [x for x in exchange336.values() if x > 1], [x for x in exchange336.values() if x <= 1]
expect(EXPERIMENTS, f"{WORDS[len(raised)].capitalize()} of the same ten variants raise the MSE there by {f(min(raised), 0)}\\% to {f(max(raised), 0)}\\%, the other {WORDS[len(level)]} leave it within 1\\%, "
       "and removing the spectral or the burst expert costs more than removing the whole branch.",
       len(exchange336) == 10 and max(map(abs, level)) < 1 and min(exchange336["no_spectral_expert"], exchange336["no_burst_expert"]) > exchange336["no_diffusion"])
experts = ["no_trend_expert", "no_spectral_expert", "no_variate_expert", "no_burst_expert"]
inner = [*experts, "no_regime_prior", "uniform_experts"]
worst = max(rerun[v][d] for v in inner for d in ("ETTm1", "Weather", "CESNET"))
expect(EXPERIMENTS, "is worse than the full model by more than 0.3\\%", worst < 0.3)
weather = [rerun[v]["Weather"] for v in inner]
expect(EXPERIMENTS, f"On Weather all of them are better than the rerun, by up to {f(-min(weather))}\\%. The rerun with this seed is {f(100 * (seed_means['Weather'][0] / seed_means['Weather'].mean() - 1))}\\% above the three-seed mean",
       max(weather) < 0)
ecl_experts = sorted((rerun[v]["ECL"], v) for v in experts)
expect(EXPERIMENTS, f"where the seed standard deviation is {f(spread['ECL'], 2)}\\%, removing a single expert raises MSE by between {f(ecl_experts[0][0])}\\% and {f(ecl_experts[-1][0])}\\%, "
       "with the largest values for the cross-variate and the spectral expert", {v for _, v in ecl_experts[-2:]} == {"no_variate_expert", "no_spectral_expert"})
expect(EXPERIMENTS, "single experts contribute at most 1\\% on the same hardware", max(x for v in experts for x in rerun[v].values()) < 1.005)
expect(ABSTRACT, "On identical hardware no single expert contributes more than 1\\%, and learned routing is no better than equal weights.",
       max(x for v in experts for x in rerun[v].values()) < 1.005 and all(x < spread[d] for d, x in rerun["uniform_experts"].items()))
expect(DISCUSSION, "Removing the cross-variate expert alone costs only about 1\\% on ECL", 0.5 < rerun["no_variate_expert"]["ECL"] < 1.5)
expect(DISCUSSION, f"equal weights change the MSE on ECL by only {f(rerun['uniform_experts']['ECL'])}\\%")
expect(DISCUSSION, f"The gate opens widest on CESNET, where removing the branch raises the MSE by only {f(rerun['no_diffusion']['CESNET'])}\\% on the same hardware.",
       max(mechanism, key=lambda d: float(mechanism[d]["gate_mean"])) == "CESNET")
expect(EXPERIMENTS, f"These changes are small next to the {f(rerun['no_diffusion']['ECL'])}\\% for the whole branch.")
expect(EXPERIMENTS, f"Uniform weights change MSE on ECL by only {f(rerun['uniform_experts']['ECL'])}\\%, less than the switch from soft to top-2 routing ({f(rerun['topk_routing']['ECL'])}\\%).")
rest = [x for v in ("no_critics_only", "no_expert_critics", "replace_rectified_flow", "no_expert_t_schedule") for x in rerun[v].values()]
expect(EXPERIMENTS, f"by between $-{f(-min(rest))}\\%$ and $+{f(max(rest))}\\%$, without a consistent sign")
shield, shield_tuned = rerun["coupled_encoder"], tuned["coupled_encoder"]
expect(EXPERIMENTS, f"the MSE then falls on Weather ({f(-shield['Weather'])}\\%), CESNET ({f(-shield['CESNET'])}\\%) and ECL ({f(-shield['ECL'])}\\%) and rises on ETTm1 ({f(shield['ETTm1'])}\\%). "
       f"Against the tuned reference it rises on Solar ({f(shield_tuned['Solar', 96])}\\%) and Exchange ({f(shield_tuned['Exchange', 96])}\\%)")
expect(DISCUSSION, "The residual branch of CoDeF lowers the MSE from {} to {} at $H=96$ and from {} to {} at $H=336$.".format(
    *(f(cell[v]["ECL", h], 3) for h in (96, 336) for v in ("no_diffusion", "full_reference"))))
inverted = [bench["ECL", h]["iTransformer"][0] for h in (96, 336)]
expect(DISCUSSION, "It starts from a weaker forecast and comes close to iTransformer but not ahead of it ({} and {} at the same horizons in our tables).".format(*(f(x, 3) for x in inverted)),
       all(x < reference["ECL", h] < 1.05 * x < cell["no_diffusion"]["ECL", h] for x, h in zip(inverted, (96, 336))))
expect(DISCUSSION, "Solar, the only other dataset with more than 100 variables in the ablation,", {d for d, _ in grid} == {"ETTm1", "Exchange", "Weather", "ECL", "Solar", "CESNET"})
expect(DISCUSSION, "is better on three of four datasets on the same hardware", sum(x < 0 for x in rerun["coupled_encoder"].values()) == 3 and len(rerun["coupled_encoder"]) == 4)
final = {c: bench[c]["CoDeF"][0] for c in grid}
beaten = [cell[v]["Solar", h] < reference["Solar", h] for v in main_variants for h in (96, 336)]
expect(EXPERIMENTS, "Later trials lowered its reference errors by a further {}\\% and {}\\%, and {} of the {} runs of the first ten variants already beat the reference used here.".format(
    *(f(100 * (1 - final["Solar", h] / reference["Solar", h])) for h in (96, 336)), sum(beaten), len(beaten)))
equal = sum(abs(final[c] / reference[c] - 1) < 5e-4 for c in grid)
pair = lambda c: f"from {f(reference[c], 3)} to {f(final[c], 3)}"
expect(APPENDIX, f"In {WORDS[equal]} settings they equal the final results of Table \\ref{{tab:full}}. In the other {WORDS[12 - equal]}, later trials lowered the MSE further, most of all on Solar "
       f"({pair(('Solar', 96))} at $H=96$ and {pair(('Solar', 336))} at $H=336$) and on ETTm1 at $H=96$ ({pair(('ETTm1', 96))}).",
       all(final[c] <= reference[c] * 1.0005 for c in grid))
expect(DISCUSSION, f"is between {f(min(spread.values()))}\\% and {f(max(spread.values()))}\\% of the MSE on the four datasets where we measured it")

# ------------------------------------------------------------------- sensitivity
sweep = defaultdict(lambda: defaultdict(list))
for r in bt.read("sensitivity.csv"):
    sweep[r["dataset"], r["parameter"]][float(r["value"])].append(float(r["mse"]))
curve = {key: {value: np.mean(x) for value, x in points.items()} for key, points in sweep.items()}
width = {key: 100 * (max(v.values()) / min(v.values()) - 1) for key, v in curve.items()}
by_parameter = {p: np.mean([w for (_, q), w in width.items() if q == p]) for p in {q for _, q in width}}
others = [w for p, w in by_parameter.items() if p != "noise_scale"]
expect(EXPERIMENTS, f"In {sum(w <= 1 for w in width.values())} of the {len(width)} sweeps the mean MSE varies by at most 1\\%. Averaged over the datasets, the range is {f(by_parameter['noise_scale'])}\\% for the noise scale "
       f"and at most {f(max(others))}\\% for each of the other four.", all(len(x) == 3 for points in sweep.values() for x in points.values()))
noise = curve["ECL", "noise_scale"]
expect(EXPERIMENTS, f"where $\\eta=0.75$ and $\\eta=1$ raise the MSE by {f(100 * (noise[0.75] / noise[0.1] - 1))}\\% and {f(100 * (noise[1.0] / noise[0.1] - 1))}\\% over the value at $\\eta=0.1$, while values between 0.1 and 0.5 are equivalent",
       max(noise[v] for v in noise if v <= 0.5) / min(noise[v] for v in noise if v <= 0.5) < 1.005)
steps = {d: curve[d, "diff_steps"] for d in hardware}
expect(EXPERIMENTS, "At this horizon one or two reverse steps are as accurate as four or eight.", all(min(s[1.0], s[2.0]) <= min(s[4.0], s[8.0]) for s in steps.values()))

# -------------------------------------------------------------------------- cost
cost = {(r["dataset"], r["model"]): r for r in bt.read("efficiency.csv")}
latency = lambda d, m: float(cost[d, m]["infer_ms_per_batch"])
three = ("ETTm1", "Weather", "CESNET")
span = lambda models, digits: "{} to {}".format(*(f(g(latency(d, m) for d in three for m in models), digits) for g in (min, max)))
expect(EXPERIMENTS, f"a batch takes {span(['CoDeF'], 0)} ms, against {span(['TimeBridge', 'iTransformer', 'PatchTST'], 1)} ms for TimeBridge, iTransformer and PatchTST and {span(['TimesNet'], 0)} ms for TimesNet")
expect(EXPERIMENTS, f"On ECL at $H=336$ CoDeF needs {f(latency('ECL', 'CoDeF'))} ms and {f(float(cost['ECL', 'CoDeF']['peak_infer_vram_mb']) / 1000)} GB, more than any other model.",
       all(latency("ECL", "CoDeF") > latency(d, m) and float(cost["ECL", "CoDeF"]["peak_infer_vram_mb"]) > float(r["peak_infer_vram_mb"]) for (d, m), r in cost.items() if d == "ECL" and m != "CoDeF"))

# --------------------------------------------------------------------- look-back
study = defaultdict(dict)
for r in bt.read("lookback.csv"):
    study[r["dataset"], r["model"]][int(r["seq_len"])] = r
lengths, others, studied = [48, 96, 192, 336, 720], ["S-Mamba", "TimeMixer", "PatchTST", "iTransformer"], ("ETTm1", "Weather")
value = lambda d, m, n, column="mse": float(study[d, m][n][column] or "nan")
own = lambda d, n, digits=3: f(value(d, "CoDeF", n), digits)
before = lambda d, n, column="mse": {m for m in others if value(d, m, n) < value(d, "CoDeF", n, column)}
steps = {(d, m): [value(d, m, n, "learning_rate") / value(d, m, 48, "learning_rate") for n in lengths] for d in studied for m in ["CoDeF", *others]}
expect(EXPERIMENTS, "which halve the learning rate of TimeMixer from $L=336$ on and that of S-Mamba on Weather from $L=192$ on.",
       {k: v for k, v in steps.items() if set(v) != {1}} == {**{(d, "TimeMixer"): [1, 1, 1, 0.5, 0.5] for d in studied}, ("Weather", "S-Mamba"): [1, 1, 0.5, 0.5, 0.5]})
shift = {(m, d): max(abs(value(d, m, 96, e) / bench[d, 96][m][i] - 1) for i, e in enumerate(("mse", "mae"))) for d in studied for m in others if m in bench[d, 96]}
largest = max(shift, key=shift.get)
expect(EXPERIMENTS, f"The errors of the other three at $L=96$ differ from Table~\\ref{{tab:full}} by up to {f(100 * shift[largest])}\\% ({largest[0]} on {largest[1]})", len(shift) == 6)
gpu = [float(r["mse"]) for r in bt.read("sensitivity.csv") if (r["dataset"], r["horizon"], r["parameter"], r["value"]) == ("ETTm1", "96", "noise_scale", "0.1")]
check = value("ETTm1", "CoDeF reference run", 96)
expect(EXPERIMENTS, f"Its MSE of {f(check, 3)} lies within the range of the three GPU runs ({f(min(gpu), 3)} to {f(max(gpu), 3)}).", len(gpu) == 3 and min(gpu) <= check <= max(gpu))
expect(EXPERIMENTS, "On ETTm1 all five models improve up to $L=192$ and change by at most 3\\% beyond it.",
       all(value("ETTm1", m, 48) > value("ETTm1", m, 96) > value("ETTm1", m, 192) and max(abs(value("ETTm1", m, n) / value("ETTm1", m, 192) - 1) for n in (336, 720)) < 0.03 for m in ["CoDeF", *others]))
for d, opening in (("ETTm1", "The"), ("Weather", "On Weather the")):
    expect(EXPERIMENTS, f"{opening} MSE of CoDeF falls from {own(d, 48)} at $L=48$ to {own(d, 336)} at $L=336$ and rises to {own(d, 720)} at $L=720$.",
           all(value(d, "CoDeF", a) > value(d, "CoDeF", b) for a, b in ((48, 96), (96, 192), (192, 336), (720, 336))))
expect(EXPERIMENTS, "CoDeF is second at $L=48$ and last at every longer window, while PatchTST has the lowest error from $L=96$ on.",
       [len(before("ETTm1", n)) for n in lengths] == [1, 4, 4, 4, 4] and all(min(["CoDeF", *others], key=lambda m: value("ETTm1", m, n)) == "PatchTST" for n in lengths[1:]))
expect(EXPERIMENTS, "It is second to TimeMixer at $L=96$, third at $L=48$, $L=192$ and $L=336$, and level with S-Mamba in the last place at $L=720$.",
       [len(before("Weather", n)) for n in lengths] == [2, 1, 2, 2, 4] and before("Weather", 96) == {"TimeMixer"} and value("Weather", "CoDeF", 720) / value("Weather", "S-Mamba", 720) < 1.003)
by_mae = {(d, n): sum(value(d, m, n, "mae") < value(d, "CoDeF", n, "mae") for m in others) for d in studied for n in lengths}
expect(EXPERIMENTS, "By MAE the ranks are the same, except that CoDeF is fourth at $L=96$ on ETTm1 and at $L=720$ on Weather.",
       {k: v for k, v in by_mae.items() if v != len(before(*k))} == {("ETTm1", 96): 3, ("Weather", 720): 3})
rival, tuned_one = value("Weather", "TimeMixer", 96), bench["Weather", 96]["CoDeF"][0]
expect(EXPERIMENTS, f"TimeMixer reaches {f(rival, 3)} on Weather at this length and is ahead of the tuned configuration ({f(tuned_one, 3)}) as well.", rival < tuned_one)
expect(EXPERIMENTS, "On both datasets the error of CoDeF rises from $L=336$ to $L=720$.", all(value(d, "CoDeF", 720, e) > value(d, "CoDeF", 336, e) for d in studied for e in ("mse", "mae")))
epochs = {d: [int(study[d, "CoDeF"][n]["best_epoch"] or 0) for n in lengths] for d in studied}
expect(EXPERIMENTS, f"The validation loss is lowest after {epochs['ETTm1'][0]} epochs on ETTm1 and {epochs['Weather'][0]} on Weather at $L=48$, but after only 2 or 3 epochs from $L=192$ on",
       {e for d in studied for e in epochs[d][2:]} == {2, 3})
worse = [100 * (value(d, "CoDeF", 96) / bench[d, 96]["CoDeF"][0] - 1) for d in studied]
expect(EXPERIMENTS, f"At $L=96$ the default is {f(worse[0])}\\% worse than the tuned configuration of Table~\\ref{{tab:full}} on ETTm1 and {f(worse[1])}\\% worse on Weather.")
gains = [1 - value(d, "CoDeF", n, "mse_all_windows") / value(d, "CoDeF", n) for d in studied for n in lengths]
expect(EXPERIMENTS, "Including the test windows that its loader leaves out would lower the MSE of CoDeF by less than 0.6\\% and change only the rank at $L=720$ on Weather.",
       0 < min(gains) and max(gains) < 0.006 and [(d, n) for d in studied for n in lengths if before(d, n) != before(d, n, "mse_all_windows")] == [("Weather", 720)])
expect(DISCUSSION, "With its default configuration CoDeF falls behind four baselines on ETTm1 once the window reaches 96 steps, and on Weather it trails TimeMixer at every length",
       all(before("ETTm1", n) == set(others) for n in lengths[1:]) and all("TimeMixer" in before("Weather", n) for n in lengths))

# ------------------------------------------------------- cost: accuracy and scaling
tasks = {"ETTm1": 96, "Weather": 96, "CESNET": 96, "ECL": 336}
error = lambda d, m: float(cost[d, m]["converged_mse"]) if m == "CoDeF" else bench[d, tasks[d]][m][0]
profile = lambda d, m: (latency(d, m), float(cost[d, m]["peak_infer_vram_mb"]), error(d, m))
ahead = {d: {m for m in ("TimeBridge", "iTransformer", "PatchTST", "Crossformer", "DLinear") if all(x < y for x, y in zip(profile(d, m), profile(d, "CoDeF")))} for d in tasks}
expect(EXPERIMENTS, "In all four tasks TimeBridge is faster, needs less memory and has a lower MSE than the timed configuration, and on ECL the same holds for iTransformer.",
       ahead == {"ETTm1": {"TimeBridge"}, "Weather": {"TimeBridge"}, "CESNET": {"TimeBridge"}, "ECL": {"TimeBridge", "iTransformer"}})
expect(DISCUSSION, "In all four tasks that we timed, TimeBridge is cheaper and more accurate than the timed configuration", all("TimeBridge" in v for v in ahead.values()))
final = {d: bench[d, h]["CoDeF"][0] for d, h in tasks.items()}
drop = [100 * (1 - final[d] / error(d, "CoDeF")) for d in tasks]
expect(EXPERIMENTS, f"Their MSE is {f(min(drop))}\\% to {f(max(drop))}\\% lower, which is enough to pass TimeBridge only on CESNET.", [d for d in tasks if final[d] < error(d, "TimeBridge")] == ["CESNET"])
expect(EXPERIMENTS, "TimesNet was timed too, but the benchmark has no error for it.", all("TimesNet" in {m for d, m in cost} and "TimesNet" not in row for row in bench.values()))
candidate = {(r["dataset"], r["candidate"][:2]): r for r in bt.read("codef_candidates.csv")}
few, many = candidate["ECL", "C3"], candidate["ECL", "C0"]
expect(EXPERIMENTS, f"the base candidate with {many['nfe']} evaluations takes {f(many['infer_ms_per_batch'])} ms, and a candidate with {WORDS[int(few['nfe'])]} takes {f(few['infer_ms_per_batch'])} ms "
       f"at an MSE that is {f(100 * (float(few['test_mse']) / float(many['test_mse']) - 1))}\\% higher")
expect(EXPERIMENTS, "On the smaller datasets the trajectories run in parallel, and only the number of reverse steps matters.",
       all(abs(float(candidate[d, "C3"]["infer_ms_per_batch"]) / float(candidate[d, "C2"]["infer_ms_per_batch"]) - 1) < 0.03 for d in three))
chosen = {}
for d in (*three, "ECL"):
    options = [r for (name, _), r in candidate.items() if name == d and float(r["test_mse"]) <= 1.015 * float(candidate[d, "C0"]["test_mse"])]
    chosen[d] = min(options, key=lambda r: float(r["infer_ms_per_batch"]))
expect(EXPERIMENTS, "the fastest of four candidates whose test MSE exceeds that of the base candidate by at most 1.5\\%. It uses eight denoiser evaluations per forecast.",
       all(r["timed_in_table"] == "1" and r["nfe"] == "8" for r in chosen.values()))
ratio = [latency(d, "CoDeF") / latency(d, "iTransformer") for d in (*three, "ECL")]
expect(DISCUSSION, f"At inference the model takes {f(min(ratio), 0)} to {f(max(ratio), 0)} times as long as iTransformer, and it needs the most memory on ECL.")
scaling = {(int(r["channels"]), r["model"]): r for r in bt.read("channel_scaling.csv")}
ends = [float(scaling[c, "CoDeF"]["infer_ms_per_batch"]) for c in (7, 862)]
expect(EXPERIMENTS, f"grows by a factor of {f(ends[1] / ends[0], 2)}, from {f(ends[0])} to {f(ends[1])} ms")
memory = {m: float(r["peak_infer_vram_mb"]) for (c, m), r in scaling.items() if c == 862}
expect(EXPERIMENTS, f"Its memory at 862 variables is {f(memory['CoDeF'], 0)} MB, below iTransformer, PatchTST and Crossformer and above TimeBridge.",
       memory["TimeBridge"] < memory["CoDeF"] < min(memory[m] for m in ("iTransformer", "PatchTST", "Crossformer")))
expect(EXPERIMENTS, "In absolute terms only Crossformer is slower at this size.", [m for (c, m), r in scaling.items() if c == 862 and float(r["infer_ms_per_batch"]) > ends[1]] == ["Crossformer"])

# --------------------------------------------------------------- router and gate
weight = lambda d, *names: sum(float(mechanism[d]["w_" + n]) for n in names)
expect(EXPERIMENTS, f"The trend expert receives {f(weight('Weather', 'trend'), 2)} of the weight on Weather. The cross-variate and the spectral expert share {f(weight('ECL', 'variate', 'spectral'), 2)} on ECL, "
       f"and the cross-variate and the burst expert share {f(weight('CESNET', 'variate', 'burst'), 2)} on CESNET. Less plausible is the weight of {f(weight('Exchange', 'spectral'), 2)} for the spectral expert on Exchange")
pairs_only = [d for d in mechanism if sum(weight(d, n) == 0 for n in ("trend", "spectral", "variate", "burst")) == 2]
expect(EXPERIMENTS, "Exchange, ETTh2 and Illness use top-2 routing, and there two experts have zero weight in every window.", sorted(pairs_only) == ["ETTh2", "Exchange", "Illness"])
gates = {d: float(r["gate_mean"]) for d, r in mechanism.items()}
closed, opened = [gates[d] for d in ("Exchange", "ETTm1", "ETTh2")], [gates[d] for d in ("Solar", "ECL", "Illness", "CESNET")]
expect(EXPERIMENTS, f"stays between {f(min(closed), 2)} and {f(max(closed), 2)} on Exchange, ETTm1 and ETTh2, where the base forecast is hard to improve, and opens to between {f(min(opened), 2)} and {f(max(opened), 2)} on Solar, ECL, Illness and CESNET")
low = sorted(band(d) for d in ("Illness", "CESNET"))
expect(EXPERIMENTS, f"by about {f(band('ECL'), 0)}\\% on ECL and Solar, by {f(band('Weather'), 0)}\\% on Weather and by {f(low[0], 0)}\\% to {f(low[1], 0)}\\% on Illness and CESNET, and leaves Exchange and ETTm1 unchanged",
       f(band("ECL"), 0) == f(band("Solar"), 0) and all(abs(band(d)) < 0.5 for d in ("Exchange", "ETTm1")))
upper = {d: max(band(d, "band_mid"), band(d, "band_high")) for d in mechanism}
expect(DISCUSSION, f"It removes up to {f(max(band(d) for d in mechanism), 0)}\\% of the error in the lower third of the frequencies and less than 5\\% above it.", max(upper.values()) < 5)
expect(EXPERIMENTS, f"In the upper two thirds the reductions stay below 5\\% everywhere and below 1\\% on {WORDS[sum(v < 1 for v in upper.values())]} datasets.", max(upper.values()) < 5)

# -------------------------------------------------------------------- case study
case = {(r["Model"], int(r["Pred_Len"])): r for r in bt.read("cesnet_case_study.csv")}
column = lambda key, h: {m: float(r[key]) for (m, horizon), r in case.items() if horizon == h}
horizons = (96, 192, 336)
expect(EXPERIMENTS, "TimesNet has the lowest MSE and MAE at all three horizons, TimeBridge also has lower MSE than CoDeF at each of them, and CoDeF has the highest burst MSE of all models at $H=96$.",
       all(min(column(key, h), key=column(key, h).get) == "TimesNet" for key in ("Full_MSE", "Full_MAE") for h in horizons)
       and all(column("Full_MSE", h)["TimeBridge"] < column("Full_MSE", h)["CoDeF"] for h in horizons) and max(column("Burst10_MSE", 96), key=column("Burst10_MSE", 96).get) == "CoDeF")
expect(EXPERIMENTS, "The mean peak error exceeds 2.9 standard deviations for every model.", min(float(r["Peak_Error"]) for r in case.values()) > 2.9)
expect(EXPERIMENTS, "Crossformer has the smallest peak error and the highest recall, but its overall MSE is the highest",
       all(min(column("Peak_Error", h), key=column("Peak_Error", h).get) == "Crossformer" and max(column("SOC_Recall", h), key=column("SOC_Recall", h).get) == "Crossformer"
           and max(column("Full_MSE", h), key=column("Full_MSE", h).get) == "Crossformer" for h in horizons))
coupling = [column("Coupling_Fidelity", h) for h in horizons]
place = [sum(round(v, 3) > round(c["CoDeF"], 3) for v in c.values()) for c in coupling]
values = [c["CoDeF"] for c in coupling]
expect(EXPERIMENTS, "It is second or tied for second behind PatchTST at the shorter horizons and first at $H=336$, and its value changes by less than 0.01 between horizons.",
       place == [1, 1, 0] and max(values) - min(values) < 0.01)

# -------------------------------------------------------------------- highlights
with zipfile.ZipFile(os.path.join(ROOT, "highlights.docx")) as fh:
    document = fh.read("word/document.xml").decode("utf-8")
bullets = ["".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p)) for p in re.findall(r"<w:p[ >].*?</w:p>", document, flags=re.S) if "<w:numPr>" in p]
sources["highlights"] = " | ".join(bullets)
if 3 <= len(bullets) <= 5 and max(map(len, bullets)) <= 85:
    passed += 1
else:
    failed.append(("highlights", "Elsevier asks for 3 to 5 bullets of at most 85 characters", str([len(b) for b in bullets])))
expect("highlights", f"Lowest MSE in {first_mse} of {len(cells)} settings when configurations are chosen on test error")
expect("highlights", f"With selection by validation loss the mean MSE rank moves from {f(rank36[0]['CoDeF'])} to {f(val_rank[0])}")
expect("highlights", f"Removing the residual branch raises MSE by {f(residual['ECL', 96], 0)}% on electricity data at horizon 96")

# --------------------------------------------------------------- generated tables
with tempfile.TemporaryDirectory() as folder:
    final_folder, bt.TABLES = bt.TABLES, folder
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        bt.main()
    finally:
        sys.stdout.close()
        sys.stdout = out
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as a, open(os.path.join(final_folder, name), encoding="utf-8") as b:
            if a.read() == b.read():
                passed += 1
            else:
                failed.append(("tables", "out of date, run build_tables.py", name))

print(f"{passed} checks passed, {len(failed)} failed")
for where, problem, detail in failed:
    print(f"- {where}: {problem}\n    {detail}")
sys.exit(bool(failed))
