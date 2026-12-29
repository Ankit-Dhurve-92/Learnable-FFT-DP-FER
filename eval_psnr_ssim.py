import os
import csv
import glob
import json
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

CREMA_BASE = "/home/ankit.dhurve/datasets/CREMA-D"
TEST_CSV = os.path.join(CREMA_BASE, "test_identity.csv")

RAW_DIR = os.path.join(CREMA_BASE, "clips")
if not os.path.isdir(RAW_DIR):
    RAW_DIR = os.path.join(CREMA_BASE, "raw_clips")

TARGETS = [
    ("Wavelet Baseline (s3_clips)", os.path.join(CREMA_BASE, "s3_clips")),
    ("FFT+DP New (s3_clips_fft_dp)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
]


def load_clip_ids(csv_path):
    ids = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["clip_name"].strip().zfill(5))
    return sorted(set(ids))


def main():
    clip_ids = load_clip_ids(TEST_CSV)
    print(f"Loaded {len(clip_ids)} test clips from {TEST_CSV}")

    results = {}
    for name, target_dir in TARGETS:
        psnr_vals, ssim_vals = [], []
        for cid in clip_ids:
            raw_c = os.path.join(RAW_DIR, cid)
            tgt_c = os.path.join(target_dir, cid)
            if not (os.path.isdir(raw_c) and os.path.isdir(tgt_c)):
                continue
            raw_frames = sorted(glob.glob(os.path.join(raw_c, "*.jpg")))
            tgt_frames = sorted(glob.glob(os.path.join(tgt_c, "*.jpg")))
            if not raw_frames or not tgt_frames:
                continue
            # Compare middle frame per clip for fast & representative metrics
            rf = raw_frames[len(raw_frames) // 2]
            tf = tgt_frames[len(tgt_frames) // 2]
            img_r = np.array(Image.open(rf).convert("RGB").resize((112, 112)))
            img_t = np.array(Image.open(tf).convert("RGB").resize((112, 112)))
            psnr_vals.append(psnr(img_r, img_t, data_range=255))
            try:
                s = ssim(img_r, img_t, multichannel=True, data_range=255)
            except TypeError:
                s = ssim(img_r, img_t, multichannel=True, data_range=255)
            ssim_vals.append(s)

        results[name] = {
            "clips": len(psnr_vals),
            "psnr_mean": float(np.mean(psnr_vals)) if psnr_vals else 0.0,
            "psnr_std": float(np.std(psnr_vals)) if psnr_vals else 0.0,
            "ssim_mean": float(np.mean(ssim_vals)) if ssim_vals else 0.0,
            "ssim_std": float(np.std(ssim_vals)) if ssim_vals else 0.0,
        }

    lines = [
        "=" * 76,
        "IMAGE DISTORTION METRICS vs ORIGINAL (CREMA-D Test Clips)",
        "=" * 76,
        f"{'Model / Stage':<32} {'Clips':>6} {'PSNR (dB)':>18} {'SSIM':>16}",
        "-" * 76,
    ]
    for name, _ in TARGETS:
        r = results[name]
        lines.append(
            f"{name:<32} {r['clips']:>6} "
            f"{r['psnr_mean']:>7.2f} ± {r['psnr_std']:<6.2f} "
            f"{r['ssim_mean']:>6.4f} ± {r['ssim_std']:<6.4f}"
        )
    lines.append("=" * 76)

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs("outputs/eval_results", exist_ok=True)
    with open("outputs/eval_results/psnr_ssim_summary.txt", "w") as f:
        f.write(report + "\n")
    with open("outputs/eval_results/psnr_ssim_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to outputs/eval_results/psnr_ssim_summary.{txt,json}")


if __name__ == "__main__":
    main()
