import os, glob, csv, random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BASE = "/home/ankit.dhurve/datasets/CREMA-D"
FOLDERS = {
    "Original (No Mask)": os.path.join(BASE, "clips"),
    "Wavelet Baseline": os.path.join(BASE, "s3_clips"),
    "FFT+DP (New)": os.path.join(BASE, "s3_clips_fft_dp"),
}

def read_split_csv(csv_name):
    mapping = {}
    with open(os.path.join(BASE, csv_name), "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["clip_name"].strip().zfill(5)
            lbl = row["label"].strip()
            mapping[cid] = lbl
    return mapping

train_map = read_split_csv("train_identity.csv")
test_map = read_split_csv("test_identity.csv")
all_actors = sorted(list(set(list(train_map.values()) + list(test_map.values()))))
actor_to_idx = {a: i for i, a in enumerate(all_actors)}
num_classes = len(all_actors)
print(f"Train clips: {len(train_map)} | Test clips: {len(test_map)} | Unique Actors: {num_classes} | Random Guess: {100.0/num_classes:.3f}%")

def load_items(folder, clip_map, max_frames=3):
    items = []
    for cid, aid in clip_map.items():
        full_dir = os.path.join(folder, cid)
        if not os.path.isdir(full_dir):
            continue
        frames = sorted(glob.glob(os.path.join(full_dir, "*.jpg")))
        if not frames:
            continue
        step = max(1, len(frames) // max_frames)
        picks = frames[::step][:max_frames]
        for p in picks:
            items.append((p, actor_to_idx[aid]))
    return items

train_items = load_items(FOLDERS["Original (No Mask)"], train_map, max_frames=3)
test_orig = load_items(FOLDERS["Original (No Mask)"], test_map, max_frames=2)
test_wav = load_items(FOLDERS["Wavelet Baseline"], test_map, max_frames=2)
test_fft = load_items(FOLDERS["FFT+DP (New)"], test_map, max_frames=2)

print(f"Loaded Frames -> Train Orig: {len(train_items)} | Test Orig: {len(test_orig)} | Wavelet: {len(test_wav)} | FFT+DP: {len(test_fft)}")

tfm = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

class ActorDataset(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return tfm(Image.open(p).convert("RGB")), y

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

train_loader = DataLoader(ActorDataset(train_items), batch_size=64, shuffle=True, num_workers=2)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
crit = nn.CrossEntropyLoss()

print("\nTraining 91-way Identity Attacker on Original faces (8 epochs)...")
for ep in range(1, 9):
    model.train()
    loss_sum, corr, tot = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        loss_sum += loss.item()
        corr += (out.argmax(1) == y).sum().item()
        tot += y.size(0)
    sched.step()
    print(f"  Epoch {ep}/8 | Loss: {loss_sum/len(train_loader):.4f} | Train Acc: {100.0*corr/tot:5.2f}%")

@torch.no_grad()
def evaluate(name, items):
    model.eval()
    loader = DataLoader(ActorDataset(items), batch_size=64, shuffle=False, num_workers=2)
    c1, c5, tot = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        _, p5 = out.topk(5, dim=1)
        c1 += (p5[:, 0] == y).sum().item()
        c5 += (p5 == y.unsqueeze(1)).any(dim=1).sum().item()
        tot += y.size(0)
    print(f"==> {name:20s} | Top-1 Acc: {100.0*c1/tot:6.2f}% | Top-5 Acc: {100.0*c5/tot:6.2f}% | Random Guess: {100.0/num_classes:.3f}%")

print("\n--- 91-WAY ACTOR IDENTIFICATION RESULTS ---")
evaluate("Original (No Mask)", test_orig)
evaluate("Wavelet Baseline", test_wav)
evaluate("FFT+DP (New)", test_fft)
