"""Derive per-seed tables and the statistical tests from results/all_metrics.json.

No model is trained and no dataset is needed. Run from the repository root:
    python analysis/derive_tables.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEEDS = json.loads((ROOT / "config/experiment_config.json").read_text())["seeds"]
METRICS = ["accuracy", "macro_f1", "ece", "nll", "aurc"]

data = json.loads((RES / "all_metrics.json").read_text())
raw, scaled, temps = data["raw"], data["temperature_scaled"], data["temperatures"]


def write(name, header, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# Fitted temperatures: one per model, strategy, and seed
write("fitted_temperatures.csv", ["model", "strategy", "seed", "temperature"],
      [[*k.split("__"), s, t] for k in temps for s, t in zip(SEEDS, temps[k])])

# Per-seed metrics before and after temperature scaling
write("per_seed_metrics.csv", ["model", "strategy", "seed", "outputs", *METRICS],
      [[*k.split("__"), s, label, *[run[m] for m in METRICS]]
       for label, block in (("raw", raw), ("temperature_scaled", scaled))
       for k in block for s, run in zip(SEEDS, block[k])])

# Two-sided paired t-tests on raw outputs, paired by seed, Holm-adjusted over the
# 12 distinct comparisons. Class weighting duplicates subsampling and is not counted.
pairs = [("DistilBERT__subsampling", "BiLSTM__subsampling"),
         ("DistilBERT__focal", "BiLSTM__focal"),
         ("DistilBERT__focal", "DistilBERT__subsampling"),
         ("BiLSTM__focal", "BiLSTM__subsampling")]
tests = []
for a, b in pairs:
    for m in ("macro_f1", "ece", "aurc"):
        x = np.array([r[m] for r in raw[a]])
        y = np.array([r[m] for r in raw[b]])
        t, p = stats.ttest_rel(x, y)
        tests.append([a, b, m, x.mean(), y.mean(), (x - y).mean(), t, p,
                      stats.shapiro(x - y).pvalue])
order = sorted(range(len(tests)), key=lambda i: tests[i][7])
running = 0.0
holm = {}
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(tests) - rank) * tests[i][7]))
    holm[i] = running
write("statistical_tests.csv",
      ["config_a", "config_b", "metric", "mean_a", "mean_b", "mean_difference",
       "t", "p_two_sided", "shapiro_p", "p_holm"],
      [[*r[:3], *[f"{v:.6g}" for v in r[3:]], f"{holm[i]:.6g}"]
       for i, r in enumerate(tests)])
print("Wrote fitted_temperatures.csv, per_seed_metrics.csv, statistical_tests.csv")
