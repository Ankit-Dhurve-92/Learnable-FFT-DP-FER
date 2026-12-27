import os, glob, csv, random
import cv2
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from facenet_pytorch import InceptionResnetV1

BASE = "/home/ankit.dhurve/datasets/CREMA-D"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# Load clip_name -> actor_id mapping from both CSVs
clip_to_actor = {}
for csv_name in ["train_identity.csv", "test_identity.csv"]:
    csv_path = os.path.join(BASE, csv_name)
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_to_actor[row["clip_name"].strip().zfill(5)] = row["label"].strip()

print(f"Total clips mapped: {len(clip_to_actor)} | Unique Actors: {len(set(clip_to_actor.values()))}")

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

def evaluate_privacy(folder, name, num_pairs=500):
    files = glob.glob(os.path.join(folder, "*", "*.jpg"))
    by_actor = {}
    for f in files:
        clip = os.path.basename(os.path.dirname(f))
        if clip in clip_to_actor:
            aid = clip_to_actor[clip]
            by_actor.setdefault(aid, {}).setdefault(clip, []).append(f)

    actors = [a for a, clips in by_actor.items() if len(clips) >= 2]
    print(f"\n[{name}] Real Actors with >=2 clips: {len(actors)}")

    same_sims, diff_sims = [], []
    random.seed(42)

    # Same actor, DIFFERENT clips
    for _ in range(num_pairs):
        a = random.choice(actors)
        c1, c2 = random.sample(list(by_actor[a].keys()), 2)
        f1 = random.choice(by_actor[a][c1])
        f2 = random.choice(by_actor[a][c2])
        e1, e2 = get_embedding(f1), get_embedding(f2)
        if e1 is not None and e2 is not None:
            same_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    # Different actors
    for _ in range(num_pairs):
        a1, a2 = random.sample(actors, 2)
        c1 = random.choice(list(by_actor[a1].keys()))
        c2 = random.choice(list(by_actor[a2].keys()))
        f1 = random.choice(by_actor[a1][c1])
        f2 = random.choice(by_actor[a2][c2])
        e1, e2 = get_embedding(f1), get_embedding(f2)
        if e1 is not None and e2 is not None:
            diff_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    y_true = [1] * len(same_sims) + [0] * len(diff_sims)
    y_score = same_sims + diff_sims
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.abs(fnr - fpr))] * 100

    same_arr, diff_arr = np.array(same_sims), np.array(diff_sims)
    ver_acc = (np.sum(same_arr > 0.5) + np.sum(diff_arr <= 0.5)) / len(y_true) * 100
    print(f"==> {name:18s} | Same: {same_arr.mean():.4f} | Diff: {diff_arr.mean():.4f} | Acc@0.5: {ver_acc:.2f}% | AUC: {auc:.4f} | EER: {eer:.2f}%")

evaluate_privacy(os.path.join(BASE, "clips"), "Original (No Mask)")
evaluate_privacy(os.path.join(BASE, "s3_clips"), "Wavelet Baseline")
evaluate_privacy(os.path.join(BASE, "s3_clips_fft_dp"), "FFT+DP (New)")
