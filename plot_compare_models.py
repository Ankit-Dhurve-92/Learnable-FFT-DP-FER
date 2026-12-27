import matplotlib.pyplot as plt

# FFT+DP (Epochs 1-18)
ep_fft = list(range(1, 19))
fft_tr_loss = [1.3746, 1.1329, 1.0439, 0.9619, 0.9058, 0.8414, 0.7876, 0.7182, 0.6616, 0.6138, 0.5573, 0.5289, 0.4912, 0.4729, 0.4575, 0.4995, 0.4870, 0.4614]
fft_va_loss = [1.2463, 1.1550, 1.1030, 1.0133, 0.9620, 1.0281, 0.9541, 0.9331, 0.9311, 0.8829, 0.8477, 0.8324, 0.8646, 0.8264, 0.8110, 0.8660, 0.8372, 0.8668]
fft_tr_acc  = [46.96, 60.05, 63.63, 67.88, 71.20, 73.78, 76.06, 79.48, 82.40, 84.70, 87.15, 89.36, 90.99, 92.05, 92.47, 90.28, 91.16, 92.52]
fft_va_acc  = [52.58, 61.78, 60.80, 65.03, 68.16, 65.40, 69.02, 71.29, 71.96, 71.90, 74.17, 75.77, 74.97, 76.38, 76.50, 74.11, 76.01, 75.46]

# Wavelet Baseline (Epochs 1-15)
ep_wav = list(range(1, 16))
wav_tr_loss = [1.1135, 0.8637, 0.7225, 0.6205, 0.4955, 0.4130, 0.3427, 0.3082, 0.2880, 0.2783, 0.2672, 0.2644, 0.2601, 0.2591, 0.2580]
wav_va_loss = [0.9659, 0.9451, 0.8893, 0.8883, 0.8195, 0.9916, 0.8887, 0.9274, 0.8024, 0.7902, 0.7842, 0.7791, 0.7823, 0.7829, 0.7843]
wav_tr_acc  = [60.61, 72.83, 79.27, 84.48, 90.24, 94.25, 97.38, 98.91, 99.58, 99.67, 99.93, 99.98, 99.97, 100.00, 100.00]
wav_va_acc  = [67.73, 68.59, 72.52, 73.01, 77.42, 71.47, 75.52, 73.50, 78.65, 78.53, 79.02, 78.65, 78.90, 79.08, 78.71]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)

# Loss Plot
ax1.plot(ep_wav, wav_tr_loss, '--o', color='#1f77b4', alpha=0.55, label='Wavelet Train Loss', markersize=3.5)
ax1.plot(ep_wav, wav_va_loss, '-o', color='#1f77b4', linewidth=2, label='Wavelet Val Loss (Best 0.7791 @ Ep12)', markersize=4)
ax1.plot(ep_fft, fft_tr_loss, '--s', color='#d62728', alpha=0.55, label='FFT+DP Train Loss', markersize=3.5)
ax1.plot(ep_fft, fft_va_loss, '-s', color='#d62728', linewidth=2, label='FFT+DP Val Loss (Best 0.8110 @ Ep15)', markersize=4)
ax1.set_title('Loss Comparison: Wavelet vs FFT+DP', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_xticks(range(1, 19))
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(fontsize=8)

# Accuracy Plot
ax2.plot(ep_wav, wav_tr_acc, '--o', color='#1f77b4', alpha=0.55, label='Wavelet Train Acc', markersize=3.5)
ax2.plot(ep_wav, wav_va_acc, '-o', color='#1f77b4', linewidth=2, label='Wavelet Val Acc (Best 79.08% @ Ep14)', markersize=4)
ax2.plot(ep_fft, fft_tr_acc, '--s', color='#2ca02c', alpha=0.55, label='FFT+DP Train Acc', markersize=3.5)
ax2.plot(ep_fft, fft_va_acc, '-s', color='#2ca02c', linewidth=2, label='FFT+DP Val Acc (Best 76.50% @ Ep15)', markersize=4)
ax2.set_title('Accuracy Comparison: Wavelet vs FFT+DP', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_xticks(range(1, 19))
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(fontsize=8)

plt.tight_layout()
out_path = '/home/ankit.dhurve/ppfer_results/wavelet_vs_fft_dp_comparison.png'
plt.savefig(out_path, bbox_inches='tight')
print('Saved:', out_path)
