# Stage-1 Comparison: Wavelet U-Net Baseline vs LearnableFFTMaskDP U-Net

**Dataset:** CREMA-D (1,630 Validation Clips, 91 Actors)  
**Training:** 15 Epochs, Effective Batch Size = 16  
**Random-guess ID Acc (91 actors):** ~1.10%

## 1. Key Summary (Best / Final Checkpoints)

| Metric | Wavelet U-Net Baseline (Ep 15) | Wavelet Peak Emo (Ep 4) | LearnableFFTMaskDP (Ep 14 Best) | LearnableFFTMaskDP (Ep 15 Final) |
| :--- | :---: | :---: | :---: | :---: |
| **ID Acc** (lower = better privacy) | 0.61% | 2.70% | **1.47%** | 3.62% |
| **Emo Acc** (higher = better utility) | 29.90% | 35.05% | **45.89%** | **47.36%** |
| **Val Mask Mean** | N/A | N/A | 0.774 | 0.816 |
| **AdaptSig** | N/A | N/A | 0.0324 | 0.0290 |
| **Log File** | `src/s1_console.log` | `src/s1_console.log` | `src/train_fft_dp_unet.log` | `src/train_fft_dp_unet.log` |

**Takeaway:** `LearnableFFTMaskDP` achieves **+15.99% higher Emotion Accuracy** (45.89% vs 29.90%) at the best checkpoint while keeping Identity Accuracy near random guessing (1.47% vs 1.10% random baseline).

## 2. Baseline Reference (Stage 3 Final - Wavelet Pipeline)
- **Checkpoint:** `outputs/train-[2026-11-24]-[14:18]/s3_best_model.pth`
- **Overall Accuracy:** 79.08%
- **Macro F1-Score:** 79.14%
- **Per-Class F1:** HAP 92.86% | DIS 88.21% | ANG 78.50% | NEU 77.80% | FEA 71.60% | SAD 65.85%

## 3. Epoch-by-Epoch Stage-1 Validation Table

| Epoch | Wavelet ID Acc | Wavelet Emo Acc | FFT-DP ID Acc | FFT-DP Emo Acc | FFT-DP Val Loss | FFT-DP Mask |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.10% | 28.00% | 6.50% | **52.52%** | 8.0963 | 0.319 |
| 2 | 1.16% | 29.63% | 4.91% | 37.42% | 4.3124 | 0.193 |
| 3 | 2.63% | 32.20% | 5.09% | 33.80% | 4.1440 | 0.177 |
| 4 | 2.70% | 35.05% | 7.55% | 35.52% | 4.1402 | 0.178 |
| 5 | 1.41% | 29.14% | 2.39% | 35.34% | 3.8805 | 0.234 |
| 6 | 1.90% | 28.77% | 4.23% | 37.12% | 3.7897 | 0.419 |
| 7 | 2.14% | 34.83% | 3.25% | 26.87% | 3.7889 | 0.441 |
| 8 | 1.72% | 26.13% | 7.55% | 47.30% | 3.9786 | 0.601 |
| 9 | 1.10% | 29.17% | 3.44% | 39.69% | 3.4597 | 0.629 |
| 10 | 1.10% | 28.58% | 1.29% | 37.30% | 3.4865 | 0.652 |
| 11 | 1.47% | 28.92% | 2.70% | 45.09% | 3.4242 | 0.684 |
| 12 | 2.08% | 26.41% | 6.50% | 50.98% | 3.8119 | 0.684 |
| 13 | 1.23% | 25.43% | **1.23%** | 40.80% | 3.3472 | 0.708 |
| 14 | 1.84% | 22.73% | **1.47%** | **45.89%** | **3.3355** | 0.774 |
| 15 | **0.61%** | 29.90% | 3.62% | 47.36% | 3.6097 | 0.816 |
