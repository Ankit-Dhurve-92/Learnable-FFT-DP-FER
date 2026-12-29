import os
import csv
import glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CREMA_BASE = "/home/ankit.dhurve/datasets/CREMA-D"
RAW_DIR = os.path.join(CREMA_BASE, "clips")
if not os.path.isdir(RAW_DIR):
    RAW_DIR = os.path.join(CREMA_BASE, "raw_clips")
WAV_DIR = os.path.join(CREMA_BASE, "s3_clips")
FFT_DIR = os.path.join(CREMA_BASE, "s3_clips_fft_dp")
OUT_DIR = "outputs/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def make_bar_chart():
    stages = ["Original\n(No Mask)", "Wavelet\nBaseline", "FFT+DP\n(Ours)"]
    bb_id = [100.00, 99.97, 14.39]
    fer_acc = [58.40, 39.17, 35.52]

    x = np.arange(len(stages))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    b1 = ax.bar(x - width/2, bb_id, width, label="Black-Box ID Acc (↓ better privacy)", color="#d9534f")
    b2 = ax.bar(x + width/2, fer_acc, width, label="FER Utility Acc (↑ better utility)", color="#2b6cb0")

    ax.axhline(1.099, color="#333333", linestyle="--", linewidth=1.2, label="Random Guess ID (1.099%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_title("Privacy–Utility Tradeoff on CREMA-D (91 Actors, 6 Emotions)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=10)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "privacy_utility_barchart.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved bar chart: {out_path}")


def make_qualitative_grid():
    test_csv = os.path.join(CREMA_BASE, "test_identity.csv")
    selected = []
    seen_actors = set()
    with open(test_csv, "r") as f:
        for row in csv.DictReader(f):
            cid = row["clip_name"].strip().zfill(5)
            actor = row["label"].strip()
            if actor in seen_actors:
                continue
            r_dir = os.path.join(RAW_DIR, cid)
            w_dir = os.path.join(WAV_DIR, cid)
            f_dir = os.path.join(FFT_DIR, cid)
            if os.path.isdir(r_dir) and os.path.isdir(w_dir) and os.path.isdir(f_dir):
                rf = sorted(glob.glob(os.path.join(r_dir, "*.jpg")))
                wf = sorted(glob.glob(os.path.join(w_dir, "*.jpg")))
                ff = sorted(glob.glob(os.path.join(f_dir, "*.jpg")))
                if rf and wf and ff:
                    selected.append((cid, rf[len(rf)//2], wf[len(wf)//2], ff[len(ff)//2]))
                    seen_actors.add(actor)
            if len(selected) == 4:
                break

    if not selected:
        print("No matching frames found for qualitative grid.")
        return

    fig, axes = plt.subplots(len(selected), 3, figsize=(6.5, 2.2 * len(selected)), dpi=300)
    col_titles = ["Original (No Mask)", "Wavelet (s3_clips)", "FFT+DP (Ours)"]

    for r_idx, (cid, rf, wf, ff) in enumerate(selected):
        for c_idx, p in enumerate((rf, wf, ff)):
            ax = axes[r_idx, c_idx] if len(selected) > 1 else axes[c_idx]
            img = Image.open(p).convert("RGB").resize((128, 128))
            ax.imshow(img)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.text(-8, 64, f"Clip {cid}", va="center", ha="right", fontsize=8.5, rotation=90)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "qualitative_grid.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved qualitative grid: {out_path}")


if __name__ == "__main__":
    make_bar_chart()
    make_qualitative_grid()
