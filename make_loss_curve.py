import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "outputs/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Exact 10-epoch FER Utility training log (Original ResNet-18 on CREMA-D)
epochs = list(range(1, 11))
train_loss = [1.4980, 1.2402, 1.1233, 0.9985, 0.8841, 0.7894, 0.6583, 0.5489, 0.4488, 0.3827]
val_acc    = [42.15,  42.88,  48.10,  46.78,  49.26,  51.17,  55.95,  56.99,  58.37,  58.40]
val_f1     = [40.18,  40.68,  48.08,  47.97,  49.75,  50.45,  56.41,  57.06,  58.46,  58.47]

fig, ax1 = plt.subplots(figsize=(7.4, 4.4), dpi=300)

color_loss = "#d9534f"
ax1.set_xlabel("Epoch", fontsize=10.5)
ax1.set_ylabel("Training Cross-Entropy Loss", color=color_loss, fontsize=10.5)
l1 = ax1.plot(epochs, train_loss, marker="o", linewidth=2.0, color=color_loss, label="Train Loss (↓)")
ax1.tick_params(axis="y", labelcolor=color_loss)
ax1.set_xticks(epochs)
ax1.grid(axis="both", linestyle=":", alpha=0.6)

ax2 = ax1.twinx()
color_acc = "#2b6cb0"
color_f1 = "#2f855a"
ax2.set_ylabel("Validation Score (%)", color=color_acc, fontsize=10.5)
l2 = ax2.plot(epochs, val_acc, marker="s", linewidth=2.0, color=color_acc, label="Orig Val FER Acc (↑)")
l3 = ax2.plot(epochs, val_f1, marker="^", linestyle="--", linewidth=1.8, color=color_f1, label="Orig Val Macro-F1 (↑)")
ax2.tick_params(axis="y", labelcolor=color_acc)
ax2.set_ylim(35, 65)

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="center right", fontsize=8.5, frameon=True)

plt.title("ResNet-18 FER Utility Convergence on CREMA-D (10 Epochs)", fontsize=11.5, fontweight="bold")
plt.tight_layout()

out_path = os.path.join(OUT_DIR, "loss_curve.png")
plt.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved loss curve: {out_path}")
