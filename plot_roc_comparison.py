import os, glob, csv, random
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from facenet_pytorch import InceptionResnetV1

BASE = "/home/ankit.dhurve/datasets/CREMA-D"
OUT_DIR = os.path.expanduser("~/ppfer_results")
os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# Load clip_name -> actor_id mapping
clip_to_actor = {}
for csv_name in ["train_identity.csv", "test_identity.csv"]:
    csv_path = os.path.join(BASE, csv_name)
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_to_actor[row["clip_name"].strip().zfill(5)] = row["label"].strip()

def get_embedding(path):
    frame = cv2.imread(path)
    if frame is None:
        return None
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (160, 160))
    tensor = torch.tensor(img).permute(2, 0, 1).float() / 255.0
    tensor = (tensor - 0.5) / 0.5
    with torch.no_grad():
        emb = model(tensor.unsqueeze(0).to(device))
    return emb.cpu().numpy()[0]

def compute_roc_data(folder, name, num_pairs=500):
    files = glob.glob(os.path.join(folder, "*", "*.jpg"))
    by_actor = {}
    for f in files:
        clip = os.path.basename(os.path.dirname(f))
        if clip in clip_to_actor:
            aid = clip_to_actor[clip]
            by_actor.setdefault(aid, {}).setdefault(clip, []).append(f)

    actors = [a for a, clips in by_actor.items() if len(clips) >= 2]
    same_sims, diff_sims = [], []
    random.seed(42)

    # Same actor, DIFFERENT clips
    for _ in range(num_pairs):
        a = random.choice(actors)
        c1, c2 = random.sample(list(by_actor[a].keys()), 2)
        e1 = get_embedding(random.choice(by_actor[a][c1]))
        e2 = get_embedding(random.choice(by_actor[a][c2]))
        if e1 is not None and e2 is not None:
            same_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    # Different actors
    for _ in range(num_pairs):
        a1, a2 = random.sample(actors, 2)
        c1 = random.choice(list(by_actor[a1].keys()))
        c2 = random.choice(list(by_actor[a2].keys()))
        e1 = get_embedding(random.choice(by_actor[a1][c1]))
        e2 = get_embedding(random.choice(by_actor[a2][c2]))
        if e1 is not None and e2 is not None:
            diff_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    y_true = [1] * len(same_sims) + [0] * len(diff_sims)
    y_score = same_sims + diff_sims
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = fpr[eer_idx] * 100
    print(f"[{name}] AUC: {auc:.4f} | EER: {eer:.2f}%")
    return fpr, tpr, auc, eer, fpr[eer_idx], tpr[eer_idx]

methods = [
    (os.path.join(BASE, "clips"), "Original (No Mask)", "#d62728", "-"),
    (os.path.join(BASE, "s3_clips"), "Wavelet Baseline", "#1f77b4", "--"),
    (os.path.join(BASE, "s3_clips_fft_dp"), "FFT+DP (Proposed)", "#2ca02c", "-"),
]

# Publication-quality plot settings
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 300,
})

fig, ax = plt.subplots(figsize=(6.8, 5.6))

for folder, label, color, linestyle in methods:
    fpr, tpr, auc, eer, eer_fpr, eer_tpr = compute_roc_data(folder, label, num_pairs=500)
    ax.plot(
        fpr, tpr,
        color=color, linestyle=linestyle, linewidth=2.2,
        label=f"{label} (AUC = {auc:.4f}, EER = {eer:.2f}%)"
    )
    # Mark EER point
    ax.scatter([eer_fpr], [eer_tpr], color=color, s=45, zorder=5, edgecolor="white", linewidth=0.8)

# Random guess diagonal (ideal privacy)
ax.plot([0, 1], [0, 1], color="#666666", linestyle=":", linewidth=1.6, label="Random Guess (Ideal Privacy, AUC = 0.50)")

ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])
ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (TPR)")
ax.set_title("Face Verification ROC Curve (CREMA-D, 91 Actors Cross-Clip)")
ax.grid(True, linestyle="--", alpha=0.45)
ax.legend(loc="lower right", frameon=True, framealpha=0.95)

plt.tight_layout()
png_path = os.path.join(OUT_DIR, "roc_curve_comparison.png")
pdf_path = os.path.join(OUT_DIR, "roc_curve_comparison.pdf")
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
print(f"\nSaved:\n  - {png_path}\n  - {pdf_path}")
