# Beyond Accuracy: Reliability of Imbalance-Handling Strategies for Fine-Grained Emotion Classification

[![SSRN](https://img.shields.io/badge/SSRN-7212702-blue)](https://ssrn.com/abstract=7212702)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7212702-blue)](https://doi.org/10.2139/ssrn.7212702)

This repository contains the code for the study:

**Beyond Accuracy: Reliability of Imbalance-Handling Strategies for Fine-Grained Emotion Classification**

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

## Running the Code

The full experimental pipeline is provided in:

```text
emotion_reliability.py
