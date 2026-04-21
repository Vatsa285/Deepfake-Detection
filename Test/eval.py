# evaluation.py

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    accuracy_score, f1_score, precision_score, recall_score
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from PIL import Image
from Model_class import DeepfakeNet

# -----------------------------
# Config
# -----------------------------
MODEL_PATH = "C:\\Users\\Admin\\Desktop\\MLG\\deepfake_outputs\\best_model.pt"
DATA_ROOT = "C:\\Users\\Admin\\Desktop\\MLG\\F_Dataset\\test_frames"
MODEL_NAME = "tf_efficientnet_b2_ns"     # same as training
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = max(os.cpu_count() - 1, 2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Dataset
# -----------------------------
def list_test_items(root):
    items = []
    for label_name, label in [("real", 0), ("fake", 1)]:
        base = os.path.join(root, label_name)
        for p, _, files in os.walk(base):
            for f in files:
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    items.append((os.path.join(p, f), label))
    return items


class DeepfakeTestDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label


# -----------------------------
# Transforms
# -----------------------------
test_transform = T.Compose([
    T.Resize(int(IMAGE_SIZE * 1.1)),
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225))
])


# -----------------------------
# Load model
# -----------------------------
def load_model():
    model = DeepfakeNet(MODEL_NAME).to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


# -----------------------------
# Evaluation Loop
# -----------------------------
def evaluate():
    items = list_test_items(DATA_ROOT)
    print("Test samples:", len(items))

    ds = DeepfakeTestDataset(items, test_transform)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=True)

    model = load_model()

    preds = []
    trues = []

    with torch.no_grad():
        for imgs, labels in dl:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.numpy()

            logits = model(imgs)
            prob = torch.sigmoid(logits).cpu().numpy()

            preds.append(prob)
            trues.append(labels)

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    # -----------------------------
    # Metrics
    # -----------------------------
    auc = roc_auc_score(trues, preds)
    acc = accuracy_score(trues, preds >= 0.5)
    f1 = f1_score(trues, preds >= 0.5)
    precision = precision_score(trues, preds >= 0.5)
    recall = recall_score(trues, preds >= 0.5)

    print("\n=== Evaluation Metrics ===")
    print(f"AUC:       {auc:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    cm = confusion_matrix(trues, preds >= 0.5)
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(trues, preds >= 0.5, target_names=["real", "fake"]))

    # -----------------------------
    # ROC Curve
    # -----------------------------
    fpr, tpr, thresholds = roc_curve(trues, preds)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Deepfake Detection")
    plt.legend()
    plt.grid()
    plt.savefig("roc_curve.png", dpi=200)
    plt.close()

    print("\nROC curve saved as roc_curve.png")

    # -----------------------------
    # Optimal threshold (Youden's J)
    # -----------------------------
    youden_index = tpr - fpr
    best_idx = np.argmax(youden_index)
    best_threshold = thresholds[best_idx]

    print(f"\nOptimal threshold (Youden's J): {best_threshold:.4f}")

    return {
        "auc": auc,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": cm,
        "best_threshold": best_threshold
    }


if __name__ == "__main__":
    out = evaluate()
