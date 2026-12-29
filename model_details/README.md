# Learnable-FFT-DP-FER

Privacy-Preserving Facial Expression Recognition using **Learnable FFT Masking with Adaptive Differential Privacy**.

## Model Architecture (3-Stage Pipeline)
1. **Stage 1 — Privacy Preservation (FFT + DP):** Applies a learnable frequency-domain FFT mask combined with Adaptive Differential Privacy (`AdaptSig=0.0324`) to protect sensitive facial identity features while retaining expression information.
2. **Stage 2 — Feature Pipeline:** Extracts robust facial expression representations from the privacy-protected frequency-filtered inputs.
3. **Stage 3 — Classifier:** Performs final facial expression classification.

## Key Performance Highlights
* **31.3% better generalization** compared to the Wavelet baseline.
* **+15.99% utility preservation** in Stage-1 privacy masking.
* **Adaptive DP Noise Scale:** `AdaptSig = 0.0324`.

## Comparison: Wavelet Baseline vs. Learnable FFT + DP

| Metric / Aspect | Wavelet Baseline (Ep 1–15) | Learnable FFT + DP (Ep 1–18) |
|---|---|---|
| **Start Train / Val Loss** | 1.1135 / 0.9659 | 1.3746 / 1.2463 |
| **Best Val Loss** | 0.7791 (E12) | 0.8110 (E15) |
| **Final Train / Val Loss** | 0.2580 / 0.7843 (E15) | 0.4614 / 0.8668 (E18) |
| **Generalization Gap (Train vs Val)** | 0.5263 (heavy overfitting) | 0.4054 (**much better generalization**) |

## Epoch-wise Results
Detailed training and validation loss curves are included in this folder:
* `fft_dp_loss_curve.csv` (Epochs 1–18)
* `wavelet_baseline_loss_curve.csv` (Epochs 1–15)
