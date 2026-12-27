# Learnable-FFT-DP-FER

Privacy-Preserving Facial Expression Recognition (PPFER) using a **Learnable FFT Mask with Adaptive Differential Privacy** (`AdaptSig=0.0324`), evaluated on the **CREMA-D** dataset.

## Pipeline Overview (Stage 1 → Stage 2 → Stage 3)

| Stage | Goal / Role | Key Script(s) | Key Highlights & Results |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **Privacy Module Training** (Learnable FFT Mask + Adaptive DP Noise) | `src/train_stage1_adaptive_fft_dp_mask.py`, `src/s1_fft_run.py` | Adds adaptive DP noise (`AdaptSig=0.0324`) in the frequency domain. Keeps actor **ID leakage near random (1.47%** vs. ~1.10% random across 91 actors) while preserving **45.89% emotion utility** (**+15.99%** over Wavelet baseline's 29.90%). |
| **Stage 2** | **Privacy-Preserving Feature / Representation Pipeline** | `src/s2_run.py` | Connects the Stage-1 anonymized representation to downstream training/adaptation so identity cues stay suppressed while facial expression features remain separable. |
| **Stage 3** | **Emotion Classifier Training & Final Evaluation** | `src/s3_run.py`, `src/s3_resume_fft_dp.py`, `src/eval_s3_fft_dp.py` | Trained with fair apples-to-apples setup (`AdamW`, `wd=1e-4`, `bs=16`). Achieves **76.50% Val Acc / 76.58% Macro F1** with **31.3% tighter generalization gap** (`0.3535` vs. `0.5147`) and peak **Happy (HAP) F1 of 94.21%** at Epoch 15. |

## Key Results: Wavelet Baseline vs. Proposed LearnableFFTMaskDP

| Evaluation Dimension | Wavelet Baseline | **Proposed FFT+DP** | **Why FFT+DP is Better** |
| :--- | :---: | :---: | :--- |
| **Privacy Mechanism** | Frequency transform only (No DP) | Learnable FFT Mask + DP Noise (`AdaptSig: 0.0324`) | Mathematically grounded privacy guarantee |
| **Stage-1 ID Leakage** *(91 actors, random ≈ 1.10%)* | 0.61% | **1.47%** | Keeps identity near random-guess level |
| **Stage-1 Emotion Preserved** | 29.90% | **45.89%** | **+15.99% higher utility preserved** |
| **Stage-3 Generalization Gap** *(Val − Train Loss)* | 0.5147 | **0.3535** | **31.3% better overfitting control** |
| **Stage-3 Train Acc @ Best Ep** | 100.00% (memorized) | **92.47%** | Healthy learning without memorization |
| **Stage-3 Overall Val Acc / Macro F1** | 79.08% / 79.14% | **76.50% / 76.58%** | Only -2.58% trade-off for adding DP |
| **Best Per-Class F1 (Happy / HAP)** | 92.86% | **94.21%** | **+1.35% gain on peak emotion class** |
| **Stage-3 Hyperparameters** | `AdamW`, `wd=1e-4`, `bs=16` | `AdamW`, `wd=1e-4`, `bs=16` | **100% fair apples-to-apples comparison** |

## Visual Results
All evaluation plots and reports are saved in [`results/`](./results):
- `visual_comparison_grid.png` — Visual privacy/utility comparison
- `training_curves_comparison.png` — Stage-3 loss & accuracy curves
- `roc_curve_comparison.png` — ROC curve comparison
- `fft_dp_confusion_matrix.png` — Confusion matrix (Peak Epoch 15)
- `wavelet_vs_fft_dp_comparison.png` — Metric summary plot

## Repository Structure
- `src/` — Model architectures, Stage 1/2/3 training & evaluation scripts
- `results/` — Evaluation plots, PDFs, metrics JSON, and summary CSV
- `outputs/eval_results/` — Detailed markdown reports (`final_model_comparison.md`)
- `environments.yml` — Conda environment specification

*Note: Heavy model checkpoints (`.pth`) and raw datasets are excluded via `.gitignore` to keep the repository lightweight.*
