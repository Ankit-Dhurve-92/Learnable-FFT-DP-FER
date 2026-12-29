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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CREMA_BASE = "/home/ankit.dhurve/datasets/CREMA-D"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 64
LR = 3e-4

# Standard CREMA-D 6-emotion order
CLASS_NAMES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]


def find_csv(candidates):
    for name in candidates:
        p = os.path.join(CREMA_BASE, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find any of {candidates} in {CREMA_BASE}")


def read_split_csv(path):
    mapping = {}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            cid = row["clip_name"].strip().zfill(5)
            mapping[cid] = int(row["label"].strip())
    return mapping


class CremaFrameDataset(Dataset):
    def __init__(self, folder, clip_map, frames_per_clip=3, is_train=True):
        self.samples = []
        for cid, label in clip_map.items():
            d = os.path.join(folder, cid)
            if not os.path.isdir(d):
                continue
            frames = sorted(glob.glob(os.path.join(d, "*.jpg")))
            if not frames:
                continue
            if len(frames) <= frames_per_clip:
                picked = frames
            else:
                idxs = [
                    int(i * (len(frames) - 1) / (frames_per_clip - 1))
                    for i in range(frames_per_clip)
                ]
                picked = [frames[i] for i in idxs]
            for p in picked:
                self.samples.append((p, label))

        if is_train:
            self.tfm = transforms.Compose([
                transforms.Resize((112, 112)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.tfm = transforms.Compose([
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        return self.tfm(Image.open(p).convert("RGB")), label


def build_resnet18(num_classes):
    try:
        model = models.resnet18(pretrained=True)
    except TypeError:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate_per_class(model, loader, num_classes):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        preds = model(imgs).argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)
    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    per_class_acc = []
    f1s = []
    for c in range(num_classes):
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
        "confusion_matrix": cm.tolist(),
        "total_frames": int(len(labels)),
    }


def save_confusion_matrix(cm, class_names, title, out_path):
    cm_arr = np.array(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label="Recall / Accuracy (%)")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=9.5)
    ax.set_yticklabels(class_names, fontsize=9.5)
    ax.set_xlabel("Predicted Emotion", fontsize=10.5)
    ax.set_ylabel("True Emotion", fontsize=10.5)
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    color="white" if val > 50 else "black", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved confusion matrix: {out_path}")


def save_per_emotion_barchart(results, class_names, out_path):
    x = np.arange(len(class_names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)

    series = [
        ("Original (No Mask)", "#2b6cb0"),
        ("Wavelet Baseline", "#dd6b20"),
        ("FFT+DP (Ours)", "#2f855a"),
    ]
    for idx, (label, color) in enumerate(series):
        vals = results[label]["per_class_acc"]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width()/2, h),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_ylabel("Per-Class Accuracy (%)", fontsize=10.5)
    ax.set_title("Per-Emotion Recognition Accuracy on CREMA-D", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved per-emotion bar chart: {out_path}")


def main():
    os.makedirs("outputs/eval_results", exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)

    train_csv = find_csv(["train_emotion.csv", "train_fer.csv", "train.csv"])
    test_csv = find_csv(["test_emotion.csv", "test_fer.csv", "test.csv"])
    train_map = read_split_csv(train_csv)
    test_map = read_split_csv(test_csv)
    num_classes = max(max(train_map.values()), max(test_map.values())) + 1
    names = CLASS_NAMES[:num_classes] if num_classes <= len(CLASS_NAMES) else [f"C{i}" for i in range(num_classes)]

    raw_folder = os.path.join(CREMA_BASE, "clips")
    if not os.path.isdir(raw_folder):
        raw_folder = os.path.join(CREMA_BASE, "raw_clips")

    targets = [
        ("Original (No Mask)", raw_folder),
        ("Wavelet Baseline", os.path.join(CREMA_BASE, "s3_clips")),
        ("FFT+DP (Ours)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
    ]

    ckpt_path = "outputs/eval_results/fer_resnet18_utility.pth"
    model = build_resnet18(num_classes)

    if os.path.isfile(ckpt_path):
        print(f"Loading cached checkpoint: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    else:
        print(f"Training ResNet-18 FER model for {EPOCHS} epochs...")
        train_ds = CremaFrameDataset(raw_folder, train_map, frames_per_clip=3, is_train=True)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        for ep in range(1, EPOCHS + 1):
            model.train()
            running_loss = 0.0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * labels.size(0)
            scheduler.step()
            print(f"  Epoch {ep:02d}/{EPOCHS:02d} | Train Loss: {running_loss / max(len(train_ds), 1):.4f}", flush=True)

        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved model checkpoint to {ckpt_path}")

    results = {}
    for label, folder in targets:
        ds = CremaFrameDataset(folder, test_map, frames_per_clip=2, is_train=False)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        results[label] = evaluate_per_class(model, loader, num_classes)

    header = f"{'Emotion':<10} {'Original (%)':>14} {'Wavelet (%)':>14} {'FFT+DP (%)':>14}"
    lines = [
        "=" * 56,
        "PER-EMOTION ACCURACY TABLE (CREMA-D Test Clips)",
        "=" * 56,
        header,
        "-" * 56,
    ]
    for i, emo in enumerate(names):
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

    with open("outputs/eval_results/per_emotion_accuracy.txt", "w") as f:
        f.write(report + "\n")
    with open("outputs/eval_results/per_emotion_accuracy.json", "w") as f:
        json.dump({"classes": names, "results": results}, f, indent=2)

    save_confusion_matrix(
        results["FFT+DP (Ours)"]["confusion_matrix"],
        names,
        "Confusion Matrix — FFT+DP (Ours) on CREMA-D",
        "outputs/figures/confusion_matrix_fft_dp.png",
    )
    save_per_emotion_barchart(
        results,
        names,
        "outputs/figures/per_emotion_barchart.png",
    )


if __name__ == "__main__":
    main()
