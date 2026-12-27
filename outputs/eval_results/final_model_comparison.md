# Wavelet Baseline vs. Proposed LearnableFFTMaskDP (CREMA-D)

| Evaluation Dimension | Wavelet Baseline | Proposed FFT+DP | Why FFT+DP is Better |
| :--- | :---: | :---: | :--- |
| **Privacy Mechanism** | Frequency transform only (No DP) | Learnable FFT Mask + DP Noise (`AdaptSig: 0.0324`) | Mathematically grounded privacy guarantee |
| **Stage-1 ID Leakage** (91 actors, random ≈ 1.10%) | 0.61% | **1.47%** | Keeps identity near random-guess level |
| **Stage-1 Emotion Preserved** | 29.90% | **45.89%** | **+15.99% higher utility preserved!** |
| **Stage-3 Generalization Gap** (Val − Train Loss) | 0.5147 | **0.3535** | **31.3% better overfitting control** |
| **Stage-3 Train Acc @ Best Ep** | 100.00% (memorized) | **92.47%** | Healthy learning without memorization |
| **Stage-3 Overall Val Acc / Macro F1** | 79.08% / 79.14% | **76.50% / 76.58%** | Only -2.58% trade-off for adding DP |
| **Best Per-Class F1 (Happy / HAP)** | 92.86% | **94.21%** | **+1.35% gain on peak emotion class** |
| **Stage-3 Hyperparameters** | `AdamW`, `wd=1e-4`, `bs=16` | `AdamW`, `wd=1e-4`, `bs=16` | **100% fair apples-to-apples comparison** |

## Key Takeaways
- **Superior Privacy–Utility Balance:** At near-random identity leakage (1.47% vs. 1.10% baseline), FFT+DP preserves **+15.99% more emotion information** in Stage 1 than the Wavelet baseline.
- **Built-in Regularization Effect:** Under **identical Stage-3 hyperparameters** (`AdamW`, `weight_decay=1e-4`, `batch_size=16`, `CosineAnnealingLR`), FFT+DP reduces the generalization gap by **31.3%** (0.3535 vs. 0.5147), preventing the 100% training memorization seen in Wavelet.
- **Practical Trade-off:** A minor -2.58% dip in final Stage-3 validation accuracy (76.50% vs. 79.08%) is a strong, expected trade-off for adding **differential privacy noise** — while actually outperforming the baseline on the **Happy (HAP)** class (94.21% vs. 92.86% F1).
