import os
import random
import json
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch import amp

try:
    import timm
    HAS_TIMM = True
except:
    HAS_TIMM = False
    from torchvision import models

def _worker_init(_): 
    try:
        import cv2
        cv2.setNumThreads(0)
    except:
        pass
# -----------------------------
# CONFIG
# -----------------------------
@dataclass
class CFG:
    data_root = "C:\\Users\\Admin\\Desktop\\MLG\\F_Dataset"
    train_dir = "train_frames"
    test_dir = "test_frames"

    train_real = "real"
    train_fake = "fake"

    image_size = 224
    batch_size = 16
    epochs = 20
    warmup_epochs = 2
    grad_accum_steps = 2
    lr = 3e-4
    weight_decay = 1e-4

    label_smoothing = 0.05
    dropout = 0.3

    num_workers = max(os.cpu_count() - 1, 2)
    mixed_precision = True
    use_balanced_sampler = True

    model_name = "tf_efficientnet_b2_ns"
    out_dir = "./deepfake_outputs"

CFG.data_root = CFG.data_root.replace("/", "\\")

# -----------------------------
# Data utilities
# -----------------------------
def list_images(root):
    items = []
    real_dir = os.path.join(root, "real")
    fake_dir = os.path.join(root, "fake")

    for base, label in [(real_dir, 0), (fake_dir, 1)]:
        for p, _, files in os.walk(base):
            for f in files:
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    items.append((os.path.join(p, f), label))
    return items


# -----------------------------
# Transforms
# -----------------------------
class RandomJPEG:
    def __init__(self, qmin=30, qmax=95, p=0.7):
        self.qmin, self.qmax, self.p = qmin, qmax, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        from io import BytesIO
        quality = random.randint(self.qmin, self.qmax)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

class GaussianNoise:
    def __init__(self, std_min=2, std_max=10, p=0.5):
        self.std_min, self.std_max, self.p = std_min, std_max, p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)                # float32
        std = np.float32(random.uniform(self.std_min, self.std_max))
        noise = np.random.normal(0.0, float(std), arr.shape).astype(np.float32)  # float32 noise
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

from torchvision import transforms as T
def get_train_transform(size):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.85, 1.0)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.25, 0.25, 0.2, 0.02),
        T.GaussianBlur(3, sigma=(0.1, 1.5)),
        RandomJPEG(p=0.7),
        GaussianNoise(p=0.4),
        T.ToTensor(),
        T.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225))
    ])

def get_test_transform(size):
    return T.Compose([
        T.Resize(int(size*1.1)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225))
    ])

# -----------------------------
# Dataset
# -----------------------------
class DeepfakeDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


# -----------------------------
# Model
# -----------------------------
class DeepfakeNet(nn.Module):
    def __init__(self, backbone="tf_efficientnet_b2_ns", dropout=0.3):
        super().__init__()
        if HAS_TIMM:
            self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")
            feat_dim = self.backbone.num_features
        else:
            from torchvision import models
            m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features).squeeze(1)
        return logits


# -----------------------------
# Smoothed loss
# -----------------------------
class BCEWithLogitsSmooth(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(logits, targets)


# -----------------------------
# Warmup + Cosine LR
# -----------------------------
class WarmupCosine:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr):
        self.opt = optimizer
        self.warm = warmup_epochs
        self.total = total_epochs
        self.base = base_lr

    def set(self, epoch):
        if epoch < self.warm:
            lr = self.base * (epoch + 1) / self.warm
        else:
            t = (epoch - self.warm) / max(1, self.total - self.warm)
            lr = 0.5 * self.base * (1 + math.cos(math.pi * t))

        for pg in self.opt.param_groups:
            pg["lr"] = lr
        return lr


# -----------------------------
# Train/Eval loops
# -----------------------------
def train_one_epoch(model, loader, opt, scaler, loss_fn, device):
    model.train()
    total_loss = 0
    preds, targs = [], []

    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with amp.autocast('cuda', enabled=CFG.mixed_precision):
            logits = model(imgs)
            loss = loss_fn(logits, labels)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        total_loss += loss.item()
        p = torch.sigmoid(logits).detach().cpu().numpy()
        preds.append(p)
        targs.append(labels.detach().cpu().numpy())

    preds = np.concatenate(preds)
    targs = np.concatenate(targs)

    try:
        auc = roc_auc_score(targs, preds)
    except:
        auc = np.nan
    acc = accuracy_score(targs, preds >= 0.5)
    f1 = f1_score(targs, preds >= 0.5)

    return total_loss / len(loader), acc, f1, auc


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    preds, targs = [], []

    for imgs, labels in tqdm(loader, desc="Valid", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(imgs)
        loss = loss_fn(logits, labels)

        total_loss += loss.item()
        p = torch.sigmoid(logits).cpu().numpy()
        preds.append(p)
        targs.append(labels.cpu().numpy())

    preds = np.concatenate(preds)
    targs = np.concatenate(targs)

    try:
        auc = roc_auc_score(targs, preds)
    except:
        auc = np.nan
    acc = accuracy_score(targs, preds >= 0.5)
    f1 = f1_score(targs, preds >= 0.5)

    return total_loss / len(loader), acc, f1, auc


# -----------------------------
# Main
# -----------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(CFG.out_dir, exist_ok=True)

    # Load paths
    train_path = os.path.join(CFG.data_root, CFG.train_dir)
    test_path = os.path.join(CFG.data_root, CFG.test_dir)

    train_items = list_images(train_path)
    val_items = list_images(test_path)

    print("Train images:", len(train_items))
    print("Test images:", len(val_items))

    # Transforms
    train_tf = get_train_transform(CFG.image_size)
    test_tf = get_test_transform(CFG.image_size)

    train_ds = DeepfakeDataset(train_items, train_tf)
    val_ds = DeepfakeDataset(val_items, test_tf)

    # Balanced sampler
    if CFG.use_balanced_sampler:
        labels = [l for _, l in train_items]
        counts = np.bincount(labels) + 1e-6
        weights = 1.0 / counts
        sample_weights = [weights[l] for l in labels]
        sampler = WeightedRandomSampler(sample_weights, len(labels), replacement=True)
        train_loader = DataLoader(
        train_ds,
        batch_size=CFG.batch_size,
        sampler=sampler,
        num_workers=CFG.num_workers,     
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2,               
        persistent_workers=False,       
        worker_init_fn=_worker_init,
    )
    else:
        train_loader = DataLoader(
        train_ds,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=CFG.num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2,
        persistent_workers=False,
        worker_init_fn=_worker_init,
    )
    val_loader = DataLoader(
    val_ds,
    batch_size=CFG.batch_size,
    shuffle=False,
    num_workers=max(1, CFG.num_workers // 2),
    pin_memory=True,
    drop_last=False,
    prefetch_factor=2,
    persistent_workers=False,
    worker_init_fn=_worker_init,
    )

    # Model, optimizer, scheduler
    model = DeepfakeNet(CFG.model_name, CFG.dropout).to(device)
    opt = AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = WarmupCosine(opt, CFG.warmup_epochs, CFG.epochs, CFG.lr)
    loss_fn = BCEWithLogitsSmooth(CFG.label_smoothing)
    scaler = amp.GradScaler('cuda', enabled=CFG.mixed_precision)

    best_auc = -1

    for epoch in range(CFG.epochs):
        lr = scheduler.set(epoch)

        tr_loss, tr_acc, tr_f1, tr_auc = train_one_epoch(model, train_loader, opt, scaler, loss_fn, device)
        va_loss, va_acc, va_f1, va_auc = validate(model, val_loader, loss_fn, device)

        print(f"\nEpoch {epoch+1}/{CFG.epochs} | LR={lr:.2e}")
        print(f"Train: loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f} auc={tr_auc:.4f}")
        print(f"Valid: loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f} auc={va_auc:.4f}")

        if va_auc > best_auc:
            best_auc = va_auc
            torch.save(model.state_dict(), os.path.join(CFG.out_dir, "best_model.pt"))
            print(f"Saved new best model (AUC={best_auc:.4f})")

    print("\nTraining finished.")
    print("Best AUC =", best_auc)


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.backends.cudnn.benchmark = True
    main()
