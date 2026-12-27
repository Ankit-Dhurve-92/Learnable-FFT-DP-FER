import os, random
import cv2
import matplotlib.pyplot as plt

BASE = "/home/ankit.dhurve/datasets/CREMA-D"
OUT_DIR = os.path.expanduser("~/ppfer_results")
os.makedirs(OUT_DIR, exist_ok=True)

orig_dir = os.path.join(BASE, "clips")
wav_dir = os.path.join(BASE, "s3_clips")
fft_dir = os.path.join(BASE, "s3_clips_fft_dp")

common_clips = sorted(
    set(os.listdir(orig_dir)) &
    set(os.listdir(wav_dir)) &
    set(os.listdir(fft_dir))
)

random.seed(42)
num_samples = 4
selected_clips = random.sample(common_clips, min(num_samples * 3, len(common_clips)))

samples = []
for clip in selected_clips:
    o_frames = set(os.listdir(os.path.join(orig_dir, clip)))
    w_frames = set(os.listdir(os.path.join(wav_dir, clip)))
    f_frames = set(os.listdir(os.path.join(fft_dir, clip)))
    common_frames = sorted(o_frames & w_frames & f_frames)
    if common_frames:
        frame = common_frames[len(common_frames) // 2]
        samples.append((clip, frame))
    if len(samples) == num_samples:
        break

fig, axes = plt.subplots(len(samples), 3, figsize=(10, 3.2 * len(samples)))
titles = ["Original (No Mask)", "Wavelet Baseline", "FFT+DP (Proposed)"]

for row, (clip, frame) in enumerate(samples):
    paths = [
        os.path.join(orig_dir, clip, frame),
        os.path.join(wav_dir, clip, frame),
        os.path.join(fft_dir, clip, frame),
    ]
    for col, p in enumerate(paths):
        ax = axes[row, col] if len(samples) > 1 else axes[col]
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.axis("off")
        if row == 0:
            ax.set_title(titles[col], fontsize=13, fontweight="bold", pad=10)
        if col == 0:
            ax.text(-0.08, 0.5, f"Clip {clip}", transform=ax.transAxes,
                    fontsize=11, va="center", ha="right", rotation=90)

plt.tight_layout()
out_png = os.path.join(OUT_DIR, "visual_comparison_grid.png")
out_pdf = os.path.join(OUT_DIR, "visual_comparison_grid.pdf")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved:\n  - {out_png}\n  - {out_pdf}")
