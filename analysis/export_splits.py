"""Export the exact data split used in the study. No model is trained.

The subset and split functions are read directly from emotion_reliability.py, so the
original sampling code is reused unchanged. The public dataset is downloaded from the
Hugging Face Hub. Run from the repository root:
    python analysis/export_splits.py

Writes splits/balanced_subset_split.csv with one row per message in the balanced subset:
    partition       train or held_out
    position        row position within that partition
    dataset_row     row index in dair-ai/emotion, "unsplit" configuration
    label           integer class label (see config/experiment_config.json)

The held-out positions match those in splits/calibration_evaluation_halves.csv.
"""
import ast
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
WANTED_VARS = {"EMOTIONS", "NUM_CLASSES", "PER_CLASS_SUBSAMPLE", "TEST_FRAC"}
WANTED_FUNCS = {"load_balanced_subset", "stratified_split"}

tree = ast.parse((ROOT / "emotion_reliability.py").read_text(encoding="utf-8"))
keep, seen = [], set()
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in WANTED_FUNCS:
        keep.append(node)
    elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if name in WANTED_VARS and name not in seen:
            keep.append(node)
            seen.add(name)
ns = {"np": np, "pd": pd, "load_dataset": load_dataset}
exec(compile(ast.Module(body=keep, type_ignores=[]), "emotion_reliability.py", "exec"), ns)

subset = ns["load_balanced_subset"](seed=0)
train, held_out = ns["stratified_split"](subset, seed=0)

# Exact duplicates are dropped by keeping the first occurrence, so text identifies a row.
source = list(load_dataset("dair-ai/emotion", "unsplit")["train"]["text"])
first_row = {}
for i, text in enumerate(source):
    first_row.setdefault(text, i)

# Check the dataset size, then check that class counts in the evaluation halves match the
# saved confusion counts.
if (len(source), len(first_row)) != (416809, 393822):
    raise SystemExit(f"Unexpected dataset size: {len(source)} rows, {len(first_row)} unique. "
                     "The dataset version differs from the one used. No file was written.")
halves = pd.read_csv(ROOT / "splits/calibration_evaluation_halves.csv")
counts = [np.bincount(held_out.label.to_numpy()[g.held_out_position.to_numpy()],
                      minlength=ns["NUM_CLASSES"])
          for _, g in halves[halves.half == "evaluation"].groupby("seed")]
cm = pd.read_csv(ROOT / "results/confusion_counts.csv")
cm = cm[(cm.model == "BiLSTM") & (cm.strategy == "subsampling")]
expected = cm.groupby("true").mean_count.sum().reindex(ns["EMOTIONS"]).to_numpy()
if not np.allclose(np.mean(counts, axis=0), expected, atol=0.05):
    raise SystemExit("Class counts do not match the saved results. The dataset or library "
                     "versions may differ. No file was written.")

out = ROOT / "splits/balanced_subset_split.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["partition", "position", "dataset_row", "label"])
    for name, frame in (("train", train), ("held_out", held_out)):
        for pos, (text, label) in enumerate(zip(frame.text, frame.label)):
            w.writerow([name, pos, first_row[text], int(label)])
print(f"Dataset size and evaluation class counts match the saved results. Wrote {out.relative_to(ROOT)}")
