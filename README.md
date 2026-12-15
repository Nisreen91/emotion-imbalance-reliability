# Beyond Accuracy: Predictive Reliability Across Model Architectures and Training Strategies in Fine-Grained Emotion Classification

[![SSRN](https://img.shields.io/badge/SSRN-7212702-blue)](https://ssrn.com/abstract=7212702)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7212702-blue)](https://doi.org/10.2139/ssrn.7212702)

This repository contains the code for the study:

**Beyond Accuracy: Predictive Reliability Across Model Architectures and Training Strategies in Fine-Grained Emotion Classification**

## Paper

The preprint is available on **SSRN**:

**Nisreen Albzour**  
*Beyond Accuracy: Reliability of Imbalance-Handling Strategies for Fine-Grained Emotion Classification*  
SSRN, July 31, 2026.

- **SSRN:** https://ssrn.com/abstract=7212702
- **DOI:** https://doi.org/10.2139/ssrn.7212702

## Overview

This study compares **BiLSTM** and **DistilBERT** for six-class emotion classification from social-media text, with reliability treated as a primary evaluation criterion.

Beyond conventional predictive performance, the study evaluates probability calibration and selective-prediction reliability under different imbalance-handling strategies.

The experiments evaluate three strategies:

- Balanced subsampling
- Class weighting
- Focal loss

Post-hoc **temperature scaling** is also applied to investigate whether miscalibration introduced during training can be corrected after model fitting.

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Macro-F1
- Expected Calibration Error (ECE)
- Negative Log-Likelihood (NLL)
- Area Under the Risk-Coverage Curve (AURC)
- Reliability diagrams
- Risk-coverage analysis

## Dataset

The experiments use the publicly available `dair-ai/emotion` dataset from the Hugging Face Hub.

The dataset contains six emotion categories:

`joy`, `sadness`, `anger`, `fear`, `love`, and `surprise`.

The dataset is downloaded automatically by the code and is not redistributed in this repository.

## Models

Two model architectures are evaluated:

- Bidirectional Long Short-Term Memory network (**BiLSTM**)
- **DistilBERT** (`distilbert-base-uncased`)

## Reliability Analysis

The study evaluates model reliability through:

- Probability calibration
- Expected Calibration Error
- Negative Log-Likelihood
- Temperature scaling
- Selective prediction
- Risk-coverage analysis

## Repository Contents

| Path | Contents |
|---|---|
| `emotion_reliability.py` | Original experimental pipeline, exported from Google Colab (unchanged) |
| `config/experiment_config.json` | All experimental settings, transcribed from the pipeline |
| `splits/calibration_evaluation_halves.csv` | Held-out positions used for calibration and evaluation, for each seed |
| `results/` | Outputs saved by the original run, plus tables derived from them |
| `analysis/derive_tables.py` | Rebuilds the derived tables and statistical tests from the saved results |
| `analysis/export_splits.py` | Exports the exact balanced subset and train/held-out split |
| `requirements.txt` | Required packages |

## Experimental Design

- **Data:** 416,809 messages, reduced to 393,822 after exact de-duplication. The balanced subset has 25,200 messages (4,200 per class).
- **Split:** a fixed stratified split with 20,160 training and 5,040 held-out messages. For each seed, the held-out set is divided at random into a calibration half (2,520), used only to fit the temperature, and an evaluation half (2,520), used for all reported metrics.
- **Runs:** 2 models x 3 strategies x 5 seeds (13, 42, 123, 7, 99) = 30 trained models.
- **Class weighting:** the weights are uniform on the balanced subset, so its results are identical to balanced subsampling.

## Results

Mean over five seeds on the evaluation half. `±` is the standard deviation with denominator n = 5. The last two columns show ECE after temperature scaling and the mean fitted temperature.

| Model | Strategy | Accuracy | Macro-F1 | ECE | NLL | AURC | ECE (scaled) | T |
|---|---|---|---|---|---|---|---|---|
| DistilBERT | subsampling | 0.961 ± 0.005 | 0.961 ± 0.005 | 0.015 ± 0.005 | 0.116 ± 0.011 | 0.003 ± 0.000 | 0.012 | 1.11 |
| DistilBERT | weights | 0.961 ± 0.005 | 0.961 ± 0.005 | 0.015 ± 0.005 | 0.116 ± 0.011 | 0.003 ± 0.000 | 0.012 | 1.11 |
| DistilBERT | focal | 0.959 ± 0.005 | 0.959 ± 0.005 | 0.067 ± 0.004 | 0.164 ± 0.009 | 0.004 ± 0.001 | 0.015 | 0.65 |
| BiLSTM | subsampling | 0.812 ± 0.040 | 0.812 ± 0.039 | 0.084 ± 0.037 | 0.609 ± 0.066 | 0.079 ± 0.009 | 0.062 | 0.88 |
| BiLSTM | weights | 0.812 ± 0.040 | 0.812 ± 0.039 | 0.084 ± 0.037 | 0.609 ± 0.066 | 0.079 ± 0.009 | 0.062 | 0.88 |
| BiLSTM | focal | 0.844 ± 0.017 | 0.844 ± 0.016 | 0.184 ± 0.027 | 0.614 ± 0.057 | 0.064 ± 0.011 | 0.061 | 0.59 |

Holm-adjusted tests show that focal loss significantly increases ECE for both models (DistilBERT p = 0.002, BiLSTM p = 0.021), with no significant difference in macro-F1 or AURC. All 12 comparisons are in `results/statistical_tests.csv`.

## Result Files

**Saved by the original run**

| File | Contents | Manuscript item |
|---|---|---|
| `all_metrics.json` | All metrics and fitted temperatures for every run | Source for all results |
| `summary_metrics.csv`, `summary_pretty.csv` | Mean and standard deviation of raw metrics | Table 4 |
| `temperature_scaling.csv` | Metrics before and after temperature scaling | Table 5 |
| `reliability_diagrams.png` | Reliability diagrams (seed 13) | Figure 3 |
| `risk_coverage.png` | Risk-coverage curves (seed 13) | Figure 4 |
| `confusion_matrices.png` | Confusion matrices (seed 13) | Figure 5 |
| `confusion_counts.csv` | Confusion counts averaged over five seeds | Section 4.6 |
| `confidence_gap.csv` | Exploratory confidence gaps (seed 13 only) | Not used in the manuscript |

**Derived by `analysis/derive_tables.py`**

| File | Contents |
|---|---|
| `fitted_temperatures.csv` | Fitted temperature for each model, strategy, and seed |
| `per_seed_metrics.csv` | Main metrics for each run, before and after scaling |
| `statistical_tests.csv` | Two-sided paired t-tests, Shapiro-Wilk p-values, and Holm-adjusted p-values |

## Reproducing the Study

Install the packages:

```bash
pip install -r requirements.txt
```

**1. Rebuild the derived tables and statistical tests.** No training or dataset is needed.

```bash
python analysis/derive_tables.py
```

**2. Export the exact data split.** This downloads the public dataset but trains no model. It writes `splits/balanced_subset_split.csv`, which maps every message to its row in `dair-ai/emotion`.

```bash
python analysis/export_splits.py
```

**3. Re-run the full experiments.** The original run took about 21 minutes on an NVIDIA A100-SXM4-40GB GPU in Google Colab.

```bash
python emotion_reliability.py
```

Run this step in a separate copy of the repository, because it overwrites the saved files in `results/`. The script was written for Colab. Outside Colab, it stops at the `google.colab` download step, after all results have been saved.

## Reproducibility Notes

- The balanced subset and stratified split use a fixed random seed of 0.
- Package versions were not recorded for the original run, so small numerical differences are possible when retraining.
- `emotion_reliability.py` requires pandas below version 3 (set in `requirements.txt`).
- Trained model weights and per-message predictions were not saved.
- The dataset text is not redistributed. Please obtain it from the [Hugging Face Hub](https://huggingface.co/datasets/dair-ai/emotion).

## Author

Nisreen Albzour, School of Systems Science and Industrial Engineering, Binghamton University
