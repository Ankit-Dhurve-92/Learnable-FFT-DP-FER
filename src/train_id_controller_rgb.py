import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_params
train_params.s1_video_clip_dir = os.path.expanduser("~/datasets/CREMA-D/clips")
train_params.train_identity_file = os.path.expanduser("~/datasets/CREMA-D/train_identity.csv")
train_params.train_emotion_file = os.path.expanduser("~/datasets/CREMA-D/train_emotion.csv")
train_params.test_identity_file = os.path.expanduser("~/datasets/CREMA-D/test_identity.csv")
train_params.test_emotion_file = os.path.expanduser("~/datasets/CREMA-D/test_emotion.csv")

from loader import Cremad


def train_id_rgb(save_path="pretrained_weights/c_id_rgb.pth", epochs=8):
    print("\n=== Training Full-RGB Identity Controller (91 classes) ===")
    device = torch.device("cuda:0")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 91)
    model = nn.DataParallel(model.to(device), device_ids=[0, 1])

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    train_ds = Cremad('train', 1)
    val_ds = Cremad('validation', 1)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=8, pin_memory=True)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0
        for imgs, labels in train_loader:
            B, T, C, H, W = imgs.shape
            x = imgs[:, ::4, :, :, :].reshape(-1, C, H, W).to(device)
            lbl = labels[:, 0].unsqueeze(1).repeat(1, 4).reshape(-1).to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, lbl)
            loss.backward()
            optimizer.step()

            correct += (out.argmax(1) == lbl).sum().item()
            total += lbl.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                B, T, C, H, W = imgs.shape
                x = imgs[:, ::4, :, :, :].reshape(-1, C, H, W).to(device)
                lbl = labels[:, 0].to(device)

                out = model(x).view(B, 4, -1).mean(dim=1)
                val_correct += (out.argmax(1) == lbl).sum().item()
                val_total += B

        train_acc = 100.0 * correct / total
        val_acc = 100.0 * val_correct / val_total
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}% | Val Clip Acc: {val_acc:.2f}%")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.module.state_dict(), save_path)

    print(f"Saved best RGB Identity Controller (Val Acc: {best_acc:.2f}%) -> {save_path}")


if __name__ == "__main__":
    os.makedirs("pretrained_weights", exist_ok=True)
    train_id_rgb()