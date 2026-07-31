# Beyond Accuracy: Reliability of Imbalance-Handling Strategies for Fine-Grained Emotion Classification

This repository contains the code for the study:

**Beyond Accuracy: Reliability of Imbalance-Handling Strategies for Fine-Grained Emotion Classification**

## Overview

This study compares BiLSTM and DistilBERT for six-class emotion classification from social-media text, with reliability treated as a primary evaluation criterion.

The experiments evaluate three imbalance-handling strategies:

- Balanced subsampling
- Class weighting
- Focal loss

## Evaluation Metrics

- Accuracy
- Macro-F1
- Expected Calibration Error (ECE)
- Negative Log-Likelihood (NLL)
- Area Under the Risk-Coverage Curve (AURC)
- Reliability diagrams
- Temperature scaling

## Dataset

The experiments use the publicly available `dair-ai/emotion` dataset from the Hugging Face Hub.

The dataset is downloaded automatically by the code and is not redistributed in this repository.

## Models

- Bidirectional Long Short-Term Memory network (BiLSTM)
- DistilBERT

## Running the Code

The full experimental pipeline is provided in:

```text
emotion_reliability.py
