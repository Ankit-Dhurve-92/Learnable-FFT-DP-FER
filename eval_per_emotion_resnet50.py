import os
import csv
import glob
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

CREMA_BASE = os.path.expanduser("~/datasets/CREMA-D")
CKPT_PATH = "pretrained_weights/cremad_fer_controller.pth"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
NUM_CLASSES = 6
CLASS_NAMES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]


def read_split_csv(path):
    mapping = {}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            cid = row["clip_name"].strip().zfill(5)
            mapping[cid] = int(row["label"].strip())
    return mapping


class CremaClipDataset(Dataset):
    def __init__(self, folder, clip_map, num_frames=4):
        self.samples = []
        self.num_frames = num_frames
        self.tfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        for cid, label in clip_map.items():
            d = os.path.join(folder, cid)
            if not os.path.isdir(d):
                continue
            frames = sorted(glob.glob(os.path.join(d, "*.jpg")))
            if not frames:
                continue
            if len(frames) >= num_frames:
                idxs = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
                picked = [frames[i] for i in idxs]
            else:
                picked = frames + [frames[-1]] * (num_frames - len(frames))
            self.samples.append((picked, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        paths, label = self.samples[idx]
        imgs = torch.stack([self.tfm(Image.open(p).convert("RGB")) for p in paths], dim=0)
        return imgs, label


@torch.no_grad()
def evaluate_clip_per_class(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        B, T, C, H, W = imgs.shape
        x = imgs.view(B * T, C, H, W).to(DEVICE, non_blocking=True)
        out = model(x).view(B, T, -1).mean(dim=1)
        preds = out.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    per_class_acc, f1s = [], []
    for c in range(NUM_CLASSES):
        total = cm[c].sum()
        correct = cm[c, c]
        per_class_acc.append(100.0 * correct / total if total > 0 else 0.0)
        tp = correct
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    return {
        "overall_acc": float(100.0 * (preds == labels).mean()),
        "macro_f1": float(100.0 * np.mean(f1s)),
        "per_class_acc": per_class_acc,
        "total_clips": int(len(labels)),
    }


def main():
    test_csv = os.path.join(CREMA_BASE, "test_emotion.csv")
    test_map = read_split_csv(test_csv)

    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    state = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model = model.to(DEVICE)

    targets = [
        ("Original (No Mask)", os.path.join(CREMA_BASE, "clips")),
        ("Wavelet Baseline", os.path.join(CREMA_BASE, "s3_clips")),
        ("FFT+DP (Ours)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
    ]

    results = {}
    for label, folder in targets:
        ds = CremaClipDataset(folder, test_map, num_frames=4)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        print(f"Evaluating {label} ({len(ds)} clips)...")
        results[label] = evaluate_clip_per_class(model, loader)

    header = f"{'Emotion':<10} {'Original (%)':>14} {'Wavelet (%)':>14} {'FFT+DP (%)':>14}"
    lines = [
        "=" * 56,
        "PER-EMOTION ACCURACY — ResNet-50 (cremad_fer_controller.pth)",
        "=" * 56,
        header,
        "-" * 56,
    ]
    for i, emo in enumerate(CLASS_NAMES):
        lines.append(
            f"{emo:<10} "
            f"{results['Original (No Mask)']['per_class_acc'][i]:>13.2f}% "
            f"{results['Wavelet Baseline']['per_class_acc'][i]:>13.2f}% "
            f"{results['FFT+DP (Ours)']['per_class_acc'][i]:>13.2f}%"
        )
    lines.append("-" * 56)
    lines.append(
        f"{'Overall':<10} "
        f"{results['Original (No Mask)']['overall_acc']:>13.2f}% "
        f"{results['Wavelet Baseline']['overall_acc']:>13.2f}% "
        f"{results['FFT+DP (Ours)']['overall_acc']:>13.2f}%"
    )
    lines.append(
        f"{'Macro-F1':<10} "
        f"{results['Original (No Mask)']['macro_f1']:>13.2f}% "
        f"{results['Wavelet Baseline']['macro_f1']:>13.2f}% "
        f"{results['FFT+DP (Ours)']['macro_f1']:>13.2f}%"
    )
    lines.append("=" * 56)

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs("outputs/eval_results", exist_ok=True)
    with open("outputs/eval_results/per_emotion_resnet50.txt", "w") as f:
        f.write(report + "\n")
    with open("outputs/eval_results/per_emotion_resnet50.json", "w") as f:
        json.dump({"classes": CLASS_NAMES, "results": results}, f, indent=2)
    print("\nSaved to outputs/eval_results/per_emotion_resnet50.{txt,json}")


if __name__ == "__main__":
    main()
