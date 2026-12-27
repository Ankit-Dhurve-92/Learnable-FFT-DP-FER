import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_WAV = "outputs/train-[2026-11-24]-[14:18]/run_logs.log"
LOG_FFT = "outputs/train-[2026-12-26]-[03:26]/run_logs.log"
OUT_DIR = os.path.expanduser("~/ppfer_results")
os.makedirs(OUT_DIR, exist_ok=True)

PATTERN = re.compile(
    r"Epoch\s+(\d+)/\d+\s+SUMMARY\s+\|\s+"
    r"Train Loss:\s+([0-9.]+)\s+\(Acc:\s+([0-9.]+)%\)\s+\|\s+"
    r"Val Loss:\s+([0-9.]+)\s+\(Acc:\s+([0-9.]+)%\)"
)

def parse_log(path):
    epochs, t_loss, t_acc, v_loss, v_acc = [], [], [], [], []
    with open(path, "r") as f:
        for line in f:
            m = PATTERN.search(line)
            if m:
                epochs.append(int(m.group(1)))
                t_loss.append(float(m.group(2)))
                t_acc.append(float(m.group(3)))
                v_loss.append(float(m.group(4)))
                v_acc.append(float(m.group(5)))
    return epochs, t_loss, t_acc, v_loss, v_acc

ep_w, tl_w, ta_w, vl_w, va_w = parse_log(LOG_WAV)
ep_f, tl_f, ta_f, vl_f, va_f = parse_log(LOG_FFT)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

# --- Left: Loss Curves ---
ax1.plot(ep_w, tl_w, color="#1f77b4", linestyle="-",  marker="o", markersize=4, label="Wavelet Train Loss")
ax1.plot(ep_w, vl_w, color="#1f77b4", linestyle="--", marker="s", markersize=4, label="Wavelet Val Loss")
ax1.plot(ep_f, tl_f, color="#d62728", linestyle="-",  marker="o", markersize=4, label="FFT+DP Train Loss")
ax1.plot(ep_f, vl_f, color="#d62728", linestyle="--", marker="s", markersize=4, label="FFT+DP Val Loss")

ax1.set_title("Training vs. Validation Loss", fontsize=13, fontweight="bold", pad=10)
ax1.set_xlabel("Epoch", fontsize=11)
ax1.set_ylabel("Loss", fontsize=11)
ax1.set_xticks(range(1, max(ep_w[-1], ep_f[-1]) + 1))
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(fontsize=9, frameon=True)

# --- Right: Accuracy Curves ---
ax2.plot(ep_w, ta_w, color="#1f77b4", linestyle="-",  marker="o", markersize=4, label="Wavelet Train Acc")
ax2.plot(ep_w, va_w, color="#1f77b4", linestyle="--", marker="s", markersize=4, label="Wavelet Val Acc")
ax2.plot(ep_f, ta_f, color="#d62728", linestyle="-",  marker="o", markersize=4, label="FFT+DP Train Acc")
ax2.plot(ep_f, va_f, color="#d62728", linestyle="--", marker="s", markersize=4, label="FFT+DP Val Acc")

ax2.set_title("Training vs. Validation Accuracy", fontsize=13, fontweight="bold", pad=10)
ax2.set_xlabel("Epoch", fontsize=11)
ax2.set_ylabel("Accuracy (%)", fontsize=11)
ax2.set_xticks(range(1, max(ep_w[-1], ep_f[-1]) + 1))
ax2.set_ylim(40, 105)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(fontsize=9, frameon=True)

fig.suptitle("Convergence & Overfitting Analysis: Wavelet Baseline vs. FFT+DP",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

out_png = os.path.join(OUT_DIR, "training_curves_comparison.png")
out_pdf = os.path.join(OUT_DIR, "training_curves_comparison.pdf")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")

print(f"Wavelet Final (Ep {ep_w[-1]}): Train-Val Acc Gap = {ta_w[-1]-va_w[-1]:.2f}% | Loss Gap = {vl_w[-1]-tl_w[-1]:.4f}")
print(f"FFT+DP  Final (Ep {ep_f[-1]}): Train-Val Acc Gap = {ta_f[-1]-va_f[-1]:.2f}% | Loss Gap = {vl_f[-1]-tl_f[-1]:.4f}")
print(f"Saved:\n  - {out_png}\n  - {out_pdf}")
