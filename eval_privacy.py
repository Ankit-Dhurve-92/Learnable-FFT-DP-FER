import os, glob, random
import cv2
import torch
import numpy as np
from facenet_pytorch import InceptionResnetV1

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

def get_embedding(path):
    if path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
    else:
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

def get_actor_id(path):
    # CREMA-D subfolder ya filename se actor ID nikalna (e.g. 1001_DFA_ANG_XX)
    parent = os.path.basename(os.path.dirname(path))
    base = os.path.basename(path)
    return base.split("_")[0] if "_" in base else parent

def evaluate_privacy(folder, name, num_pairs=300):
    exts = ("*.mp4", "*.avi", "*.jpg", "*.jpeg", "*.png")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, "**", e), recursive=True))
    print(f"\n[{name}] Total files found: {len(files)}")
    if len(files) < 10:
        print(f"  --> Enough files not found in {folder}")
        return

    by_actor = {}
    for f in files:
        aid = get_actor_id(f)
        by_actor.setdefault(aid, []).append(f)
    actors = [a for a, v in by_actor.items() if len(v) >= 2]
    print(f"[{name}] Actors with >=2 clips: {len(actors)}")

    same_sims, diff_sims = [], []
    random.seed(42)

    for _ in range(num_pairs):
        a = random.choice(actors)
        v1, v2 = random.sample(by_actor[a], 2)
        e1, e2 = get_embedding(v1), get_embedding(v2)
        if e1 is not None and e2 is not None:
            same_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    for _ in range(num_pairs):
        a1, a2 = random.sample(actors, 2)
        v1, v2 = random.choice(by_actor[a1]), random.choice(by_actor[a2])
        e1, e2 = get_embedding(v1), get_embedding(v2)
        if e1 is not None and e2 is not None:
            diff_sims.append(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

    same_sims, diff_sims = np.array(same_sims), np.array(diff_sims)
    thresh = 0.5
    ver_acc = (np.sum(same_sims > thresh) + np.sum(diff_sims <= thresh)) / (len(same_sims) + len(diff_sims)) * 100
    print(f"==> {name:18s} | Same-Actor Sim: {same_sims.mean():.4f} | Diff-Actor Sim: {diff_sims.mean():.4f} | Face Verif Acc: {ver_acc:.2f}%")

BASE = "/home/ankit.dhurve/datasets/CREMA-D"
evaluate_privacy(os.path.join(BASE, "clips"), "Original (No Mask)")
evaluate_privacy(os.path.join(BASE, "s3_clips"), "Wavelet Baseline")
evaluate_privacy(os.path.join(BASE, "s3_clips_fft_dp"), "FFT+DP (New)")
