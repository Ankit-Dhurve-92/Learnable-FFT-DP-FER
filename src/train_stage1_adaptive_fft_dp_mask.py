import argparse
import logging
import math
import os
import sys
import types
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.utils import save_image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

# Mock pytorch_wavelets so loader.py doesn't fail if unused
sys.modules['pytorch_wavelets'] = types.SimpleNamespace(DWTForward=None, DWTInverse=None)

# PyTorch 1.7.1 / torchvision compatibility patch for decode_image
import torchvision.io as _tvio
_orig_di = _tvio.decode_image
def _compat_decode_image(x, mode=None):
    if isinstance(x, str):
        arr = np.array(Image.open(x).convert("RGB"))
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return _orig_di(x)
_tvio.decode_image = _compat_decode_image

from train_params import (
    batch_size, learning_rate, num_epochs, num_workers,
    log_path, tensorboard_log_path, output_path_time,
    s1_video_clip_dir, s2_video_clip_dir, image_size
)
from loader import Cremad


class LearnableFFTMaskDP(nn.Module):
    """
    PyTorch 1.7.1 compatible differentiable 2D Real FFT (torch.rfft / torch.irfft)
    with dynamic CNN mask [0, 1] + Selective Adaptive Differential Privacy noise.
    """
    def __init__(self, in_channels=3, hidden_dim=32, init_sigma=0.05, min_sigma=0.02, apply_dp_eval=True):
        super().__init__()
        self.min_sigma = min_sigma
        self.apply_dp_eval = apply_dp_eval

        from models import get_unet
        self.mask_net = get_unet()

        extra = max(init_sigma - min_sigma, 1e-4)
        init_val = math.log(math.exp(extra) - 1.0)
        self.raw_sigma = nn.Parameter(torch.full((1, in_channels, 1, 1), init_val))

    def forward(self, x):
        Freq = torch.rfft(x, signal_ndim=2, normalized=True, onesided=True)
        magnitude = torch.log1p(torch.sqrt(Freq[..., 0] ** 2 + Freq[..., 1] ** 2 + 1e-8))

        # U-Net expects even H, W; handle rfft onesided odd width (e.g. 113)
        orig_h, orig_w = magnitude.shape[-2:]
        pad_h = orig_h if orig_h % 16 == 0 else ((orig_h // 16) + 1) * 16
        pad_w = orig_w if orig_w % 16 == 0 else ((orig_w // 16) + 1) * 16
        mag_in = F.interpolate(magnitude, size=(pad_h, pad_w), mode='bilinear', align_corners=False)
        mask_raw = torch.sigmoid(self.mask_net(mag_in))
        mask = F.interpolate(mask_raw, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
        sigma = self.min_sigma + F.softplus(self.raw_sigma)
        adaptive_sigma = (1.0 - mask) * sigma

        mask_c = mask.unsqueeze(-1)
        adapt_c = adaptive_sigma.unsqueeze(-1)

        if self.training or self.apply_dp_eval:
            noise = torch.randn_like(Freq) * adapt_c
            F_priv = (Freq * mask_c) + noise
        else:
            F_priv = Freq * mask_c

        out = torch.irfft(
            F_priv,
            signal_ndim=2,
            normalized=True,
            onesided=True,
            signal_sizes=x.shape[-2:],
        )
        return out, mask, sigma, adaptive_sigma


def load_rgb_resnet(num_classes, weight_path, device):
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    return model


class SolverFFTDP:
    def __init__(self, args):
        self.args = args
        self.batch_size = args.batch_size if args.batch_size > 0 else batch_size
        self.num_epochs = args.epochs if args.epochs > 0 else num_epochs
        self.num_workers = num_workers
        self.lr = args.lr if args.lr > 0 else learning_rate
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        self.freq_mask = LearnableFFTMaskDP(
            in_channels=3,
            hidden_dim=32,
            init_sigma=args.init_sigma,
            min_sigma=args.min_sigma,
            apply_dp_eval=True,
        ).to(self.device)

        self.c_id = load_rgb_resnet(91, args.id_ckpt, self.device).to(self.device)
        self.c_emo = load_rgb_resnet(6, args.emo_ckpt, self.device).to(self.device)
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

        self.output_path_time = output_path_time + "_fft_dp"
        os.makedirs(self.output_path_time, exist_ok=True)
        self.tensorboard_log_path = tensorboard_log_path + "_fft_dp"
        self.s2_fft_dir = s2_video_clip_dir.rstrip("/")

    def _compute_loss(self, id_logits, emo_logits, emo_labels, orig_imgs, filt_imgs, sigma):
        # 1. Hide identity (push ID distribution toward uniform)
        log_probs_id = F.log_softmax(id_logits, dim=1)
        uniform_target = torch.full_like(log_probs_id, 1.0 / id_logits.size(1))
        id_kl = F.kl_div(log_probs_id, uniform_target, reduction='batchmean')

        # 2. Preserve expression (CrossEntropy — unlike wavelet baseline's uniform KL bug)
        emo_ce = F.cross_entropy(emo_logits, emo_labels)

        # 3. Visual structure reconstruction (matched with wavelet rec_weight=2.5)
        rec_l1 = F.l1_loss(filt_imgs, orig_imgs)

        # 4. Differential Privacy bonus
        dp_bonus = torch.log(sigma).mean()

        total = (
            self.args.w_id * id_kl
            + self.args.w_emo * emo_ce
            + self.args.w_l1 * rec_l1
            - self.args.w_dp * dp_bonus
        )
        return total, id_kl.item(), emo_ce.item(), rec_l1.item()

    def train(self, epoch: int):
        losses, id_accs, emo_accs = [], [], []
        self.freq_mask.train()
        self.c_id.eval()
        self.c_emo.eval()

        self.optimizer.zero_grad()
        accum = max(1, getattr(self.args, "accum_steps", 1))
        for i, (imgs, labels) in enumerate(self.train_loader):
            B, T, C, H, W = imgs.shape
            imgs_flat = imgs.view(B * T, C, H, W).to(self.device)
            id_labels = labels[:, 0].to(self.device)
            emo_labels = labels[:, 1].to(self.device)

            with torch.cuda.amp.autocast():
                filt_imgs, mask, sigma, adaptive_sigma = self.freq_mask(imgs_flat)
                id_logits = self.c_id(filt_imgs).view(B, T, -1).mean(dim=1)
                emo_logits = self.c_emo(filt_imgs).view(B, T, -1).mean(dim=1)
                loss, id_kl, emo_ce, rec_l1 = self._compute_loss(
                    id_logits, emo_logits, emo_labels, imgs_flat, filt_imgs, sigma
                )

            (loss / accum).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(self.train_loader):
                torch.nn.utils.clip_grad_norm_(self.freq_mask.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()

            id_acc = (id_logits.argmax(1) == id_labels).float().mean().item() * 100.0
            emo_acc = (emo_logits.argmax(1) == emo_labels).float().mean().item() * 100.0
            losses.append(loss.item())
            id_accs.append(id_acc)
            emo_accs.append(emo_acc)

            if i % 150 == 0:
                msg = (
                    f"S1-FFT-DP Epoch {epoch+1}/{self.num_epochs} | Step {i}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f} (ID_KL: {id_kl:.3f}, Emo_CE: {emo_ce:.3f}, L1: {rec_l1:.3f}) | "
                    f"ID Acc: {id_acc:.1f}% | Emo Acc: {emo_acc:.1f}% | "
                    f"Mask: {mask.mean().item():.3f} | AdaptSig: {adaptive_sigma.mean().item():.4f}"
                )
                print(msg, flush=True)
                logging.info(msg)

        return sum(losses) / len(losses), sum(id_accs) / len(id_accs), sum(emo_accs) / len(emo_accs)

    def eval(self, epoch: int, writer: SummaryWriter):
        losses, id_accs, emo_accs, sigmas, masks = [], [], [], [], []
        self.freq_mask.eval()
        self.c_id.eval()
        self.c_emo.eval()

        with torch.no_grad():
            for imgs, labels in self.val_loader:
                B, T, C, H, W = imgs.shape
                imgs_flat = imgs.view(B * T, C, H, W).to(self.device)
                id_labels = labels[:, 0].to(self.device)
                emo_labels = labels[:, 1].to(self.device)

                filt_imgs, mask, sigma, adaptive_sigma = self.freq_mask(imgs_flat)
                id_logits = self.c_id(filt_imgs).view(B, T, -1).mean(dim=1)
                emo_logits = self.c_emo(filt_imgs).view(B, T, -1).mean(dim=1)

                loss, _, _, _ = self._compute_loss(
                    id_logits, emo_logits, emo_labels, imgs_flat, filt_imgs, sigma
                )
                id_acc = (id_logits.argmax(1) == id_labels).float().mean().item() * 100.0
                emo_acc = (emo_logits.argmax(1) == emo_labels).float().mean().item() * 100.0
                losses.append(loss.item())
                id_accs.append(id_acc)
                emo_accs.append(emo_acc)
                sigmas.append(adaptive_sigma.mean().item())
                masks.append(mask.mean().item())

        val_loss = sum(losses) / len(losses)
        val_id = sum(id_accs) / len(id_accs)
        val_emo = sum(emo_accs) / len(emo_accs)
        val_sig = sum(sigmas) / len(sigmas)
        val_mask = sum(masks) / len(masks)

        writer.add_scalar('S1_FFT_DP_Val/Total_Loss', val_loss, epoch)
        writer.add_scalar('S1_FFT_DP_Val/ID_Privacy_Acc', val_id, epoch)
        writer.add_scalar('S1_FFT_DP_Val/Emo_Acc', val_emo, epoch)
        writer.add_scalar('S1_FFT_DP_Val/AdaptSigma', val_sig, epoch)
        return val_loss, val_id, val_emo, val_mask, val_sig

    def export_stage2_clips(self):
        print(f"\n=== Exporting Stage-1 FFT-DP Anonymized Clips -> {self.s2_fft_dir} ===", flush=True)
        logging.info(f"Exporting Stage-1 FFT-DP clips to {self.s2_fft_dir}")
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
        skipped = 0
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

                try:
                    imgs = torch.stack([
                        torch.from_numpy(np.array(Image.open(os.path.join(src_dir, f)).convert("RGB")))
                        .permute(2, 0, 1).contiguous()
                        for f in frame_files
                    ])
                    imgs = tf(imgs).to(self.device)

                    recon, _, _, _ = self.freq_mask(imgs)
                    recon_denorm = torch.clamp(recon * std + mean, 0.0, 1.0)

                    for f_i, img_t in enumerate(recon_denorm):
                        save_image(img_t.cpu(), os.path.join(dst_dir, f"{f_i+1:04d}.jpg"))
                except Exception as e:
                    skipped += 1
                    logging.warning(f"Skipped {cname}: {e}")
                    continue

                if (idx + 1) % 1000 == 0 or (idx + 1) == len(clip_names):
                    print(f"Exported {idx+1}/{len(clip_names)} clips to {self.s2_fft_dir} (skipped: {skipped})", flush=True)

    def run(self):
        ckpt_path = self.args.resume_ckpt or os.path.join(self.output_path_time, 'fft_dp_mask_best.pth')

        if self.args.export_only:
            self.freq_mask.load_state_dict(torch.load(ckpt_path, map_location=self.device))
            print(f"Loaded checkpoint for export-only: {ckpt_path}", flush=True)
            self.export_stage2_clips()
            return

        writer = SummaryWriter(log_dir=self.tensorboard_log_path)
        best_loss = float('inf')

        for epoch in range(self.num_epochs):
            tr_l, tr_id, tr_emo = self.train(epoch)
            va_l, va_id, va_emo, va_mask, va_sig = self.eval(epoch, writer)

            summary = (
                f"Epoch {epoch+1}/{self.num_epochs} SUMMARY | "
                f"Val Loss: {va_l:.4f} | ID Acc (lower=better privacy): {va_id:.2f}% | "
                f"Emo Acc (higher=better utility): {va_emo:.2f}% | "
                f"Mask: {va_mask:.3f} | AdaptSig: {va_sig:.4f}"
            )
            print(summary, flush=True)
            logging.info(summary)

            if not math.isnan(va_l) and va_l < best_loss:
                best_loss = va_l
                torch.save(self.freq_mask.state_dict(), ckpt_path)
                print(f"Saved best checkpoint to {ckpt_path}", flush=True)

        writer.close()
        self.freq_mask.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        self.export_stage2_clips()
        print("Stage 1 FFT-DP Training & Export 100% Completed!", flush=True)
        logging.info("Stage 1 FFT-DP Training & Export 100% Completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=3)
    parser.add_argument("--accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    # Wavelet-matched defaults for stronger privacy
    parser.add_argument("--w_id", type=float, default=2.5)
    parser.add_argument("--w_emo", type=float, default=1.0)
    parser.add_argument("--w_l1", type=float, default=2.5)
    parser.add_argument("--w_dp", type=float, default=0.2)
    parser.add_argument("--min_sigma", type=float, default=0.02)
    parser.add_argument("--init_sigma", type=float, default=0.05)
    parser.add_argument("--id_ckpt", type=str, default="pretrained_weights/c_id_rgb.pth")
    parser.add_argument("--emo_ckpt", type=str, default="pretrained_weights/cremad_fer_controller.pth")
    parser.add_argument("--export_only", action="store_true")
    parser.add_argument("--resume_ckpt", type=str, default="")
    args = parser.parse_args()

    logging.basicConfig(filename=log_path, filemode='w', level=logging.INFO, format='%(asctime)s: %(message)s')
    solver = SolverFFTDP(args)
    solver.run()
