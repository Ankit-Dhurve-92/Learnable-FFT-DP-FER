import os
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.utils import save_image
from torchvision.io import decode_image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

from train_params import (
    batch_size, learning_rate, num_epochs, num_workers, gpu_ids,
    log_path, tensorboard_log_path, output_path_time,
    s1_video_clip_dir, s2_video_clip_dir, image_size
)
from loader import Cremad


class LearnableFrequencyMask(nn.Module):
    """
    Replaces fixed Wavelet Transform (DWT/IDWT) with differentiable 2D FFT
    + a lightweight CNN gating network generating a dynamic [0, 1] soft mask per frame.
    """
    def __init__(self, in_channels=3, hidden_dim=32):
        super().__init__()
        self.mask_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [B, C, H, W]
        fft_x = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
        magnitude = torch.log1p(torch.abs(fft_x))
        mask = self.mask_net(magnitude)
        masked_fft = fft_x * mask
        unshifted = torch.fft.ifftshift(masked_fft, dim=(-2, -1))
        out = torch.fft.ifft2(unshifted, norm="ortho").real
        return out, mask


def load_rgb_resnet(num_classes, weight_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    return model


class SolverFFT:
    def __init__(
        self,
        id_ckpt="pretrained_weights/c_id_rgb.pth",
        emo_ckpt="pretrained_weights/cremad_fer_controller.pth",
    ):
        self.batch_size = max(1, batch_size // 2)
        self.num_epochs = num_epochs
        self.num_workers = num_workers
        self.lr = learning_rate
        self.gpu_ids = [0]
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Option 1: Learnable Adaptive Frequency Masking
        self.freq_mask = nn.DataParallel(
            LearnableFrequencyMask(in_channels=3, hidden_dim=32).to(self.device),
            device_ids=self.gpu_ids,
        )

        # Frozen full-RGB controllers
        self.c_id = nn.DataParallel(
            load_rgb_resnet(91, id_ckpt, self.device).to(self.device),
            device_ids=self.gpu_ids,
        )
        self.c_emo = nn.DataParallel(
            load_rgb_resnet(6, emo_ckpt, self.device).to(self.device),
            device_ids=self.gpu_ids,
        )
        for p in self.c_id.parameters():
            p.requires_grad = False
        for p in self.c_emo.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.Adam(self.freq_mask.parameters(), lr=self.lr)

        self.train_ds = Cremad('train', 1)
        self.train_loader = torch.utils.data.DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
        )
        self.val_ds = Cremad('validation', 1)
        self.val_loader = torch.utils.data.DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )

        self.output_path_time = output_path_time + "_fft"
        os.makedirs(self.output_path_time, exist_ok=True)
        self.tensorboard_log_path = tensorboard_log_path + "_fft"
        self.s2_fft_dir = s2_video_clip_dir.rstrip("/") + "_fft"

    def _compute_loss(self, id_logits, emo_logits, emo_labels, orig_imgs, filt_imgs,
                      id_w=1.0, emo_w=1.0, rec_w=2.0):
        # 1. Hide identity (push ID distribution toward uniform)
        log_probs_id = F.log_softmax(id_logits, dim=1)
        uniform_target = torch.full_like(log_probs_id, 1.0 / id_logits.size(1))
        id_kl = F.kl_div(log_probs_id, uniform_target, reduction='batchmean')

        # 2. Preserve expression (minimize emotion CE loss)
        emo_ce = F.cross_entropy(emo_logits, emo_labels)

        # 3. Visual structure reconstruction
        rec_l1 = F.l1_loss(filt_imgs, orig_imgs)

        total = id_w * id_kl + emo_w * emo_ce + rec_w * rec_l1
        return total, id_kl.item(), emo_ce.item(), rec_l1.item()

    def train(self, epoch: int, writer: SummaryWriter):
        losses, id_accs, emo_accs = [], [], []
        self.freq_mask.train()
        self.c_id.eval()
        self.c_emo.eval()

        for i, (imgs, labels) in enumerate(self.train_loader):
            B, T, C, H, W = imgs.shape
            imgs_flat = imgs.view(B * T, C, H, W).to(self.device)
            id_labels = labels[:, 0].to(self.device)
            emo_labels = labels[:, 1].to(self.device)

            self.optimizer.zero_grad()
            filt_imgs, mask = self.freq_mask(imgs_flat)

            id_logits = self.c_id(filt_imgs).view(B, T, -1).mean(dim=1)
            emo_logits = self.c_emo(filt_imgs).view(B, T, -1).mean(dim=1)

            loss, id_kl, emo_ce, rec_l1 = self._compute_loss(
                id_logits, emo_logits, emo_labels, imgs_flat, filt_imgs
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.freq_mask.parameters(), max_norm=1.0)
            self.optimizer.step()

            id_acc = (id_logits.argmax(1) == id_labels).float().mean().item() * 100.0
            emo_acc = (emo_logits.argmax(1) == emo_labels).float().mean().item() * 100.0
            losses.append(loss.item())
            id_accs.append(id_acc)
            emo_accs.append(emo_acc)

            if i % 150 == 0:
                msg = (
                    f"S1-FFT Epoch {epoch+1}/{self.num_epochs} | Step {i}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f} (ID_KL: {id_kl:.3f}, Emo_CE: {emo_ce:.3f}, L1: {rec_l1:.3f}) | "
                    f"ID Acc: {id_acc:.1f}% | Emo Acc: {emo_acc:.1f}% | Mask mean: {mask.mean().item():.3f}"
                )
                print(msg)
                logging.info(msg)

        return sum(losses) / len(losses), sum(id_accs) / len(id_accs), sum(emo_accs) / len(emo_accs)

    def eval(self, epoch: int, writer: SummaryWriter):
        losses, id_accs, emo_accs = [], [], []
        self.freq_mask.eval()
        self.c_id.eval()
        self.c_emo.eval()

        with torch.no_grad():
            for imgs, labels in self.val_loader:
                B, T, C, H, W = imgs.shape
                imgs_flat = imgs.view(B * T, C, H, W).to(self.device)
                id_labels = labels[:, 0].to(self.device)
                emo_labels = labels[:, 1].to(self.device)

                filt_imgs, _ = self.freq_mask(imgs_flat)
                id_logits = self.c_id(filt_imgs).view(B, T, -1).mean(dim=1)
                emo_logits = self.c_emo(filt_imgs).view(B, T, -1).mean(dim=1)

                loss, _, _, _ = self._compute_loss(
                    id_logits, emo_logits, emo_labels, imgs_flat, filt_imgs
                )
                id_acc = (id_logits.argmax(1) == id_labels).float().mean().item() * 100.0
                emo_acc = (emo_logits.argmax(1) == emo_labels).float().mean().item() * 100.0
                losses.append(loss.item())
                id_accs.append(id_acc)
                emo_accs.append(emo_acc)

        val_loss = sum(losses) / len(losses)
        val_id = sum(id_accs) / len(id_accs)
        val_emo = sum(emo_accs) / len(emo_accs)

        writer.add_scalar('S1_FFT_Val/Total_Loss', val_loss, epoch)
        writer.add_scalar('S1_FFT_Val/ID_Privacy_Acc', val_id, epoch)
        writer.add_scalar('S1_FFT_Val/Emo_Acc', val_emo, epoch)
        return val_loss, val_id, val_emo

    def export_stage2_clips(self):
        print(f"\n=== Exporting Stage-1 FFT Anonymized Clips -> {self.s2_fft_dir} ===")
        logging.info(f"Exporting Stage-1 FFT clips to {self.s2_fft_dir}")
        os.makedirs(self.s2_fft_dir, exist_ok=True)
        self.freq_mask.eval()

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        tf = transforms.Compose([
            transforms.ConvertImageDtype(torch.float),
            transforms.Resize((image_size, image_size)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        clip_names = sorted(os.listdir(s1_video_clip_dir))
        with torch.no_grad():
            for idx, cname in enumerate(clip_names):
                src_dir = os.path.join(s1_video_clip_dir, cname)
                if not os.path.isdir(src_dir):
                    continue
                dst_dir = os.path.join(self.s2_fft_dir, cname)
                os.makedirs(dst_dir, exist_ok=True)
                frame_files = sorted([f for f in os.listdir(src_dir) if f.endswith(".jpg")])
                if not frame_files:
                    continue
                if len(frame_files) > 16:
                    step = len(frame_files) // 16
                    frame_files = frame_files[::step][:16]

                imgs = torch.stack([decode_image(os.path.join(src_dir, f), mode='RGB') for f in frame_files])
                imgs = tf(imgs).to(self.device)

                recon, _ = self.freq_mask(imgs)
                recon_denorm = torch.clamp(recon * std + mean, 0.0, 1.0)

                for f_i, img_t in enumerate(recon_denorm):
                    save_image(img_t, os.path.join(dst_dir, f"{f_i+1:04d}.jpg"))

                if (idx + 1) % 1000 == 0 or (idx + 1) == len(clip_names):
                    print(f"Exported {idx+1}/{len(clip_names)} clips to {self.s2_fft_dir}")

    def run(self):
        writer = SummaryWriter(log_dir=self.tensorboard_log_path)
        best_loss = float('inf')
        ckpt_path = os.path.join(self.output_path_time, 'fft_mask_best.pth')
        prev_ckpt = "./outputs/train-[2026-12-21]-[14:35]_fft/fft_mask_best.pth"
        if os.path.exists(prev_ckpt):
            ckpt = torch.load(prev_ckpt, map_location=self.device, weights_only=True)
            target = self.freq_mask.module if hasattr(self.freq_mask, "module") else self.freq_mask
            target.load_state_dict(ckpt)
            print(f"Resumed weights from {prev_ckpt}", flush=True)

        for epoch in range(self.num_epochs):
            tr_l, tr_id, tr_emo = self.train(epoch, writer)
            va_l, va_id, va_emo = self.eval(epoch, writer)

            summary = (
                f"Epoch {epoch+1}/{self.num_epochs} SUMMARY | "
                f"Val Loss: {va_l:.4f} | ID Acc (lower=better privacy): {va_id:.2f}% | "
                f"Emo Acc (higher=better utility): {va_emo:.2f}%"
            )
            print(summary)
            logging.info(summary)

            if not math.isnan(va_l) and va_l < best_loss:
                best_loss = va_l
                torch.save(self.freq_mask.module.state_dict(), ckpt_path)

        writer.close()
        self.freq_mask.module.load_state_dict(torch.load(ckpt_path))
        self.export_stage2_clips()
        print("Stage 1 FFT Training & Export 100% Completed!")
        logging.info("Stage 1 FFT Training & Export 100% Completed!")


if __name__ == "__main__":
    logging.basicConfig(filename=log_path, filemode='w', level=logging.INFO, format='%(asctime)s: %(message)s')
    solver = SolverFFT()
    solver.run()