import os
import time
import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import autocast, GradScaler

from src.data.ntu_2s_dataset import NTU_2S_AGCN_Dataset
from src.data.ntu_graph import NTUGraph
from src.models.agcn import TwoStreamAGCN

# =========================
# CONFIG
# =========================
DATA_DIR = "./data/ntu"
OUTPUT_DIR = "./output/2s_agcn"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_CLASSES = 60
NUM_FRAMES = 64
BATCH_SIZE = 16          # safe for RTX 3060
EPOCHS = 90              # 80–100 recommended
LR = 0.001
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.1
NUM_WORKERS = 0          # IMPORTANT for Windows stability

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BEST_CKPT = os.path.join(OUTPUT_DIR, "best_2s_agcn.pth")

# =========================
# METRICS
# =========================
def topk_accuracy(logits, labels, k=5):
    _, topk = logits.topk(k, dim=1)
    correct = topk.eq(labels.view(-1, 1))
    return correct.any(dim=1).float().mean().item()


# =========================
# TRAIN LOOP
# =========================
def train():
    print("\n===== STARTING FINAL 2s-AGCN TRAINING =====")
    print("Device:", DEVICE)

    # -------- Graphs --------
    graph = NTUGraph()
    A_joint = graph.A
    A_bone = graph.A

    # -------- Dataset --------
    full_dataset = NTU_2S_AGCN_Dataset(DATA_DIR, num_frames=NUM_FRAMES)

    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # -------- Model --------
    model = TwoStreamAGCN(
        num_classes=NUM_CLASSES,
        A_joint=A_joint,
        A_bone=A_bone
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scaler = GradScaler(enabled=DEVICE.type == "cuda")

    best_val_acc = 0.0

    # =========================
    # EPOCH LOOP
    # =========================
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        # ===== TRAIN =====
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for joint, bone, label in train_loader:
            joint = joint.to(DEVICE, non_blocking=True)
            bone = bone.to(DEVICE, non_blocking=True)
            label = label.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=DEVICE.type == "cuda"):
                logits = model(joint, bone)
                loss = criterion(logits, label)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * label.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == label).sum().item()
            total += label.size(0)

        train_loss /= total
        train_acc = 100.0 * correct / total

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_top5 = 0

        with torch.no_grad():
            for joint, bone, label in val_loader:
                joint = joint.to(DEVICE, non_blocking=True)
                bone = bone.to(DEVICE, non_blocking=True)
                label = label.to(DEVICE, non_blocking=True)

                with autocast(enabled=DEVICE.type == "cuda"):
                    logits = model(joint, bone)
                    loss = criterion(logits, label)

                val_loss += loss.item() * label.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == label).sum().item()
                val_top5 += topk_accuracy(logits, label) * label.size(0)
                val_total += label.size(0)

        val_loss /= val_total
        val_acc = 100.0 * val_correct / val_total
        val_top5 = 100.0 * val_top5 / val_total

        # ===== LOG =====
        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.3f} | Val Acc: {val_acc:.2f}% | "
            f"Top-5: {val_top5:.2f}% | "
            f"Time: {elapsed/60:.1f} min"
        )

        # ===== SAVE BEST =====
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                model.state_dict(),
                BEST_CKPT
            )
            print(f"✔ Best model saved ({best_val_acc:.2f}%)")

    print("\n===== TRAINING COMPLETE =====")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print("Model saved at:", BEST_CKPT)


# =========================
# ENTRY POINT (IMPORTANT)
# =========================
if __name__ == "__main__":
    train()
