import os
import sys
import logging
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import get_r3d
from loader import Cremad
from train_params import (
    log_path, tensorboard_log_path, output_path_time,
    learning_rate, gpu_ids
)

CKPT_PATH = "outputs/train-[2026-12-26]-[03:26]/s3_best_model.pth"
EXTRA_EPOCHS = 10          # Epoch 16 to 25
RESUME_LR = learning_rate * 0.25
PATIENCE = 3
BEST_VAL_LOSS_INIT = 0.8110
BEST_VAL_ACC_INIT = 76.50


class S3ResumeSolver:
    def __init__(self):
        self.batch_size = 16
        os.makedirs(output_path_time, exist_ok=True)
        logging.basicConfig(
            filename=log_path, level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )

        self.model = get_r3d().to('cuda')
        state = torch.load(CKPT_PATH, map_location='cuda')
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        self.model.load_state_dict(state)
        print(f"Loaded weights from: {CKPT_PATH}", flush=True)

        if len(gpu_ids) > 1 and torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model, device_ids=gpu_ids)

        def _ls_ce(logits, target, eps=0.05):
            lp = torch.nn.functional.log_softmax(logits, dim=-1)
            return ((1.0 - eps) * torch.nn.functional.nll_loss(lp, target) + eps * (-lp.mean(dim=-1).mean()))

        self.criterion = _ls_ce
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=RESUME_LR, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=EXTRA_EPOCHS)
        self.scaler = torch.cuda.amp.GradScaler()

        self.train_ds = Cremad('train', 3)
        self.train_loader = torch.utils.data.DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=8, pin_memory=True, drop_last=True
        )
        self.val_ds = Cremad('validation', 3)
        self.val_loader = torch.utils.data.DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=8, pin_memory=True
        )
        print(f"Resume Ready | LR: {RESUME_LR:.2e} | Train: {len(self.train_ds)} | Val: {len(self.val_ds)}", flush=True)
        print(f"Output Dir: {output_path_time}", flush=True)

    def train(self, epoch_num: int, writer: SummaryWriter):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        for i, (images, labels) in enumerate(self.train_loader):
            videos = images.permute(0, 2, 1, 3, 4).contiguous().to('cuda', non_blocking=True)
            targets = labels[:, 1].to('cuda', non_blocking=True)

            self.optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits = self.model(videos)
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.size(0)

            if i % 100 == 0:
                print(
                    f"S3 Resume Epoch {epoch_num}/25 | Step {i}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f} | Running Acc: {100.0 * correct / total:.2f}%",
                    flush=True
                )

        avg_loss = total_loss / total
        avg_acc = 100.0 * correct / total
        writer.add_scalar('train_loss', avg_loss, epoch_num)
        writer.add_scalar('train_accuracy', avg_acc, epoch_num)
        return avg_loss, avg_acc

    def validate(self, epoch_num: int, writer: SummaryWriter):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                videos = images.permute(0, 2, 1, 3, 4).contiguous().to('cuda', non_blocking=True)
                targets = labels[:, 1].to('cuda', non_blocking=True)
                with torch.cuda.amp.autocast():
                    logits = self.model(videos)
                    loss = self.criterion(logits, targets)

                total_loss += loss.item() * targets.size(0)
                correct += (logits.argmax(1) == targets).sum().item()
                total += targets.size(0)

        avg_loss = total_loss / total
        avg_acc = 100.0 * correct / total
        writer.add_scalar('val_loss', avg_loss, epoch_num)
        writer.add_scalar('val_accuracy', avg_acc, epoch_num)
        return avg_loss, avg_acc

    def run(self):
        best_val_loss = BEST_VAL_LOSS_INIT
        best_val_acc = BEST_VAL_ACC_INIT
        no_improve = 0
        writer = SummaryWriter(tensorboard_log_path)

        for idx in range(EXTRA_EPOCHS):
            epoch_num = 16 + idx
            tr_loss, tr_acc = self.train(epoch_num, writer)
            va_loss, va_acc = self.validate(epoch_num, writer)
            self.scheduler.step()

            msg = (
                f"S3 Epoch {epoch_num}/25 SUMMARY | "
                f"Train Loss: {tr_loss:.4f} (Acc: {tr_acc:.2f}%) | "
                f"Val Loss: {va_loss:.4f} (Acc: {va_acc:.2f}%)"
            )
            print(msg, flush=True)
            logging.info(msg)

            # Save every epoch checkpoint
            state = self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict()
            ep_path = os.path.join(output_path_time, f's3_ep{epoch_num}.pth')
            torch.save(state, ep_path)

            # Early stopping & best model tracking on Val Loss
            if va_loss < best_val_loss - 1e-4:
                best_val_loss = va_loss
                best_val_acc = va_acc
                no_improve = 0
                best_path = os.path.join(output_path_time, 's3_best_model.pth')
                torch.save(state, best_path)
                print(f"--> New Best S3 Model Saved! Ep {epoch_num} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.2f}%", flush=True)
            else:
                no_improve += 1
                print(f"--> No Val Loss improvement ({no_improve}/{PATIENCE}) | Best Val Loss: {best_val_loss:.4f}", flush=True)
                if no_improve >= PATIENCE:
                    print(f"\nEarly Stopping triggered at Epoch {epoch_num}! Best was Val Loss: {best_val_loss:.4f} (Acc: {best_val_acc:.2f}%)", flush=True)
                    break

        print(f"\nResume Training Done! Best Val Loss: {best_val_loss:.4f} | Best Val Acc: {best_val_acc:.2f}%", flush=True)
        print(f"Best checkpoint saved in: {output_path_time}/s3_best_model.pth", flush=True)


if __name__ == '__main__':
    S3ResumeSolver().run()
