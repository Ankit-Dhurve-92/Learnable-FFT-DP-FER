import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import csv, glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from eval_privacy import build_identity_model, is_3d_model
from train_params import BASE_DIR

CREMA_BASE = "/home/ankit.dhurve/datasets/CREMA-D"

def read_test_csv():
    mapping = {}
    with open(os.path.join(CREMA_BASE, "test_identity.csv"), "r") as f:
        for row in csv.DictReader(f):
            mapping[row["clip_name"].strip().zfill(5)] = int(row["label"].strip())
    return mapping

class ClipDataset(Dataset):
    def __init__(self, folder, clip_map, num_frames=16):
        self.samples = []
        self.num_frames = num_frames
        for cid, label in clip_map.items():
            d = os.path.join(folder, cid)
            if not os.path.isdir(d):
                continue
            frames = sorted(glob.glob(os.path.join(d, "*.jpg")))
            if not frames:
                continue
            # Evenly sample 16 frames (same as paper's 16-frame clip eval)
            idxs = [int(i * (len(frames) - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
            self.samples.append(([frames[i] for i in idxs], label))
        self.tfm = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        paths, label = self.samples[i]
        imgs = [self.tfm(Image.open(p).convert("RGB")) for p in paths]
        return torch.stack(imgs, dim=0), label  # (T, C, H, W), label

@torch.no_grad()
def evaluate_folder(model, folder, clip_map, device, use_3d):
    ds = ClipDataset(folder, clip_map, num_frames=16)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    clip_top1, clip_top5, frame_top1 = 0, 0, 0
    total_clips, total_frames = 0, 0

    for images, id_targets in loader:
        id_targets = id_targets.long().to(device, non_blocking=True)
        B, T, C, H, W = images.shape

        if use_3d:
            x = images.permute(0, 2, 1, 3, 4).contiguous().to(device, non_blocking=True)
            clip_logits = model(x).float()
            clip_probs = torch.softmax(clip_logits, dim=1)
            frame_top1 += (clip_probs.argmax(dim=1) == id_targets).sum().item() * T
            total_frames += B * T
        else:
            x = images.reshape(B * T, C, H, W).contiguous().to(device, non_blocking=True)
            frame_logits = model(x).float()
            frame_probs = torch.softmax(frame_logits, dim=1).view(B, T, -1)

            expanded = id_targets.unsqueeze(1).expand(B, T)
            frame_top1 += (frame_probs.argmax(dim=2) == expanded).sum().item()
            total_frames += B * T

            clip_probs = frame_probs.mean(dim=1)

        clip_top1 += (clip_probs.argmax(dim=1) == id_targets).sum().item()
        k = min(5, clip_probs.shape[1])
        top5 = clip_probs.topk(k, dim=1).indices
        clip_top5 += (top5 == id_targets.unsqueeze(1)).any(dim=1).sum().item()
        total_clips += B

    return {
        "total_clips": total_clips,
        "clip_top1": 100.0 * clip_top1 / max(total_clips, 1),
        "clip_top5": 100.0 * clip_top5 / max(total_clips, 1),
        "frame_top1": 100.0 * frame_top1 / max(total_frames, 1),
    }

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(BASE_DIR, "pretrained_weights", "c_hpr_identity.pth")
    print(f"Loading paper checkpoint: {ckpt_path}")
    model, num_classes = build_identity_model(ckpt_path, device)
    use_3d = is_3d_model(model)
    print(f"Mode: {'3D Video' if use_3d else '2D Frame-wise'} | Classes: {num_classes}\n")

    test_map = read_test_csv()
    stages = [
        ("Raw Face Clips (Original)", os.path.join(CREMA_BASE, "clips")),
        ("Wavelet Baseline (s3_clips)", os.path.join(CREMA_BASE, "s3_clips")),
        ("FFT+DP New (s3_clips_fft_dp)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
    ]

    results = {}
    for name, folder in stages:
        print(f"Evaluating: {name}...")
        results[name] = evaluate_folder(model, folder, test_map, device, use_3d)

    raw_top1 = results["Raw Face Clips (Original)"]["clip_top1"]

    lines = [
        "=" * 92,
        "PAPER-METHOD PRIVACY COMPARISON (c_hpr_identity.pth | 16-Frame Clip-Level Eval)",
        f"Random Guess Baseline (91 actors): {100.0/91:.3f}%",
        "=" * 92,
        f"{'Model / Stage':<34} {'Clip Top-1':>11} {'Clip Top-5':>11} {'Frame Top-1':>12} {'PLR (vs Raw)':>13}",
        "-" * 92,
    ]
    for name, _ in stages:
        r = results[name]
        plr = (r["clip_top1"] / raw_top1) if raw_top1 > 0 else 0.0
        lines.append(
            f"{name:<34} {r['clip_top1']:>10.2f}% {r['clip_top5']:>10.2f}% {r['frame_top1']:>11.2f}% {plr:>13.4f}"
        )
    lines.append("=" * 92)

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs("outputs/eval_results", exist_ok=True)
    out_txt = "outputs/eval_results/privacy_comparison_paper_method.txt"
    out_json = "outputs/eval_results/privacy_comparison_paper_method.json"
    with open(out_txt, "w") as f:
        f.write(report + "\n")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to:\n  - {out_txt}\n  - {out_json}")

if __name__ == "__main__":
    main()
