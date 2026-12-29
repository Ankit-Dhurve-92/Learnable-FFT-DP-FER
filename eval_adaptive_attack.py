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
EPOCHS = 8
BATCH_SIZE = 64
LR = 3e-4


def read_split_csv(csv_name):
    mapping = {}
    path = os.path.join(CREMA_BASE, csv_name)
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
                idxs = [int(i * (len(frames) - 1) / (frames_per_clip - 1)) for i in range(frames_per_clip)]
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


def build_resnet18(num_classes=91):
    try:
        model = models.resnet18(pretrained=True)
    except TypeError:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    top1, top5, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        logits = model(imgs)
        preds = logits.argmax(dim=1)
        top1 += (preds == labels).sum().item()
        _, tk = logits.topk(5, dim=1)
        top5 += (tk == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += labels.size(0)
    return {
        "top1": 100.0 * top1 / max(total, 1),
        "top5": 100.0 * top5 / max(total, 1),
        "total_frames": total,
    }


def run_adaptive_attack(name, folder, train_map, test_map):
    print(f"\n{'=' * 70}")
    print(f"ADAPTIVE ATTACK: {name}")
    print(f"Folder: {folder}")
    print(f"{'=' * 70}", flush=True)

    train_ds = CremaFrameDataset(folder, train_map, frames_per_clip=3, is_train=True)
    test_ds = CremaFrameDataset(folder, test_map, frames_per_clip=2, is_train=False)
    print(f"Train frames: {len(train_ds)} | Test frames: {len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = build_resnet18(num_classes=91)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_top1, best_res = 0.0, None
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
        res = evaluate(model, test_loader)
        print(f"  Epoch {ep:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} | Test Top-1: {res['top1']:.2f}% | Test Top-5: {res['top5']:.2f}%", flush=True)
        if res["top1"] >= best_top1:
            best_top1 = res["top1"]
            best_res = res

    return best_res


def main():
    train_map = read_split_csv("train_identity.csv")
    test_map = read_split_csv("test_identity.csv")

    targets = [
        ("Wavelet Baseline (s3_clips)", os.path.join(CREMA_BASE, "s3_clips")),
        ("FFT+DP New (s3_clips_fft_dp)", os.path.join(CREMA_BASE, "s3_clips_fft_dp")),
    ]

    results = {}
    for name, folder in targets:
        results[name] = run_adaptive_attack(name, folder, train_map, test_map)

    lines = [
        "=" * 78,
        "ADAPTIVE (WHITE-BOX) 91-WAY RESNET-18 IDENTITY ATTACK SUMMARY",
        f"Random Guess Baseline (91 actors): {100.0 / 91:.3f}%",
        "=" * 78,
        f"{'Model / Stage':<34} {'Adaptive Top-1':>15} {'Adaptive Top-5':>15}",
        "-" * 78,
    ]
    for name, _ in targets:
        r = results[name]
        lines.append(f"{name:<34} {r['top1']:>14.2f}% {r['top5']:>14.2f}%")
    lines.append("=" * 78)

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs("outputs/eval_results", exist_ok=True)
    out_txt = "outputs/eval_results/adaptive_attack_summary.txt"
    out_json = "outputs/eval_results/adaptive_attack_summary.json"
    with open(out_txt, "w") as f:
        f.write(report + "\n")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to:\n  - {out_txt}\n  - {out_json}")


if __name__ == "__main__":
    main()
