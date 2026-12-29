import os
import csv
import glob
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

CREMA_BASE = "/home/ankit.dhurve/datasets/CREMA-D"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 64
LR = 3e-4


def find_csv(candidates):
    for name in candidates:
        p = os.path.join(CREMA_BASE, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"Could not find any of {candidates} in {CREMA_BASE}. "
        f"Available CSVs: {sorted(glob.glob(os.path.join(CREMA_BASE, '*.csv')))}"
    )


def read_split_csv(path):
    mapping = {}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["clip_name"].strip().zfill(5)
            label = int(row["label"].strip())
            mapping[cid] = label
    return mapping


def compute_macro_f1(preds, labels, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 100.0 * sum(f1s) / max(len(f1s), 1)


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
        img = Image.open(p).convert("RGB")
        return self.tfm(img), label


def build_resnet18(num_classes):
    try:
        model = models.resnet18(pretrained=True)
    except TypeError:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate(model, loader, num_classes):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        logits = model(imgs)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    acc = 100.0 * (all_preds == all_labels).float().mean().item()
    macro_f1 = compute_macro_f1(all_preds, all_labels, num_classes)
    return {"acc": acc, "macro_f1": macro_f1, "total_frames": int(all_labels.size(0))}


def main():
    train_csv = find_csv(["train_emotion.csv", "train_fer.csv", "train.csv"])
    test_csv = find_csv(["test_emotion.csv", "test_fer.csv", "test.csv"])
    print(f"Using train CSV: {train_csv}")
    print(f"Using test CSV : {test_csv}")

    train_map = read_split_csv(train_csv)
    test_map = read_split_csv(test_csv)
    num_classes = max(max(train_map.values()), max(test_map.values())) + 1
    print(f"Detected {num_classes} emotion classes | Train clips: {len(train_map)} | Test clips: {len(test_map)}")

    raw_folder = os.path.join(CREMA_BASE, "clips")
    if not os.path.isdir(raw_folder):
        raw_folder = os.path.join(CREMA_BASE, "raw_clips")

    targets = [
        ("Original (No Mask)", raw_folder),
        ("Wavelet Baseline (s3_clips)", os.path.join(CREMA_BASE, "s3_clips")),
        ("FFT+DP New (s3_clips_fft_dp)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
    ]

    print(f"\nTraining ResNet-18 FER Utility Model on Original: {raw_folder}")
    train_ds = CremaFrameDataset(raw_folder, train_map, frames_per_clip=3, is_train=True)
    orig_test_ds = CremaFrameDataset(raw_folder, test_map, frames_per_clip=2, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    orig_test_loader = DataLoader(orig_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = build_resnet18(num_classes=num_classes)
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
        train_loss = running_loss / max(len(train_ds), 1)
        res = evaluate(model, orig_test_loader, num_classes)
        print(f"  Epoch {ep:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} | Orig Val Acc: {res['acc']:.2f}% | Macro-F1: {res['macro_f1']:.2f}%", flush=True)

    results = {}
    for name, folder in targets:
        ds = CremaFrameDataset(folder, test_map, frames_per_clip=2, is_train=False)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        results[name] = evaluate(model, loader, num_classes)

    lines = [
        "=" * 78,
        f"CREMA-D EMOTION RECOGNITION (FER) UTILITY SUMMARY ({num_classes} Classes)",
        "=" * 78,
        f"{'Model / Stage':<34} {'FER Acc (%)':>14} {'Macro-F1 (%)':>14} {'Frames':>10}",
        "-" * 78,
    ]
    for name, _ in targets:
        r = results[name]
        lines.append(f"{name:<34} {r['acc']:>13.2f}% {r['macro_f1']:>13.2f}% {r['total_frames']:>10}")
    lines.append("=" * 78)

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs("outputs/eval_results", exist_ok=True)
    out_txt = "outputs/eval_results/emotion_utility_summary.txt"
    out_json = "outputs/eval_results/emotion_utility_summary.json"
    with open(out_txt, "w") as f:
        f.write(report + "\n")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to:\n  - {out_txt}\n  - {out_json}")


if __name__ == "__main__":
    main()
