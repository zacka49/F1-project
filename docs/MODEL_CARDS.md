# Model Cards

## Shared task

The research models receive fixed-length lap sequences and return three values:

- expected pace delta;
- pace uncertainty as a positive standard deviation;
- probability of a pit stop within three laps.

The training objective combines Gaussian negative log likelihood for pace with weighted binary cross-entropy for pit probability. Models share input/output contracts, but their architectures differ. The current figures therefore compare end-to-end implementations; they do not isolate the causal effect of framework choice.

## Keras LSTM

**Purpose:** readable high-level baseline and rapid experimentation.

**Architecture:** explicit sequence and mask inputs, masked LSTM with 24 hidden units, a 24-unit dense layer, a two-value pace head (mean/log-variance), and a sigmoid pit head.

**Skills:** Keras Functional API, masking, multi-output compilation, custom loss, `fit`/`predict`, `.keras` persistence, reload parity.

**Risks:** recurrent processing is sequential; zero-masking must match preprocessing; a short smoke run is not calibrated validation.

## Native PyTorch temporal Transformer

**Purpose:** flexible research implementation with explicit mechanics.

**Architecture:** feature projection to 16 dimensions, learned positional embeddings, one Transformer encoder layer, two attention heads, 32-unit feed-forward block, last-valid-token pooling, and a three-value output head.

**Skills:** `TensorDataset`, `DataLoader`, explicit training/evaluation modes, padding masks, AdamW, multi-task loss, gradient clipping, state-dict persistence.

**Risks:** attention can overfit a small lap dataset; positional and padding semantics must be tested; probabilities need calibration on held-out races.

## Native TensorFlow temporal CNN

**Purpose:** demonstrate lower-level TensorFlow separately from high-level Keras.

**Architecture:** `tf.Module` with explicitly created variables, two causal convolution stages (second stage dilated), masked temporal processing, and three output values.

**Skills:** `tf.data`, `GradientTape`, `tf.function`, native variables/ops, checkpoint restore, SavedModel export.

**Risks:** causal padding/dilation is easy to implement incorrectly; the current compact network prioritises demonstrability over tuning; native Windows execution is CPU-only for current TensorFlow.

## Transparent demo heuristic

The customer scenario page uses an explicit compound-specific degradation curve and tyre-age-based pit probability. It is intentionally not presented as learned intelligence. Its role is to make the product runnable and explainable while preventing synthetic one-epoch models from being mistaken for credible strategy recommenders.

## Smoke evidence (one epoch)

| Model | Pace MAE | Pit Brier | Mean uncertainty | Artifact | Latency/sample |
|---|---:|---:|---:|---:|---:|
| Keras LSTM | 1.2659 | 0.2279 | 0.9791 | 103,099 B | 3.5893 ms |
| PyTorch Transformer | 1.3351 | 0.3764 | 2.0703 | 16,317 B | 0.8473 ms |
| TensorFlow TCN | 1.2659 | 0.2435 | 0.9718 | 7,665 B | 0.4570 ms |

These are measurements on the same fictional rows used for fitting after one epoch. Latency is hardware/run dependent. The table verifies that training, prediction, persistence, uncertainty, and reporting execute; it must not be used to claim real-race superiority.

## Required next research step

Build a multi-season feature bundle, train on complete 2022–2023 races, select settings on 2024, and evaluate once on untouched 2025 races. Report MAE/RMSE, log loss, Brier score, calibration plots, circuit/compound/tyre-age slices, latency, and sensitivity to pit-loss assumptions.

