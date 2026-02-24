"""
Training Pipeline — 10-Class Cross-Camera 2s-AGCN
===================================================

Training strategy:
    Phase 1 (epochs 1–10):   Freeze backbone, train only FC heads
    Phase 2 (epochs 11–60):  Unfreeze all, fine-tune end-to-end

Features:
    - Transfer learning from 60-class pretrained checkpoint
    - Cosine annealing LR with linear warmup
    - Label smoothing (0.1)
    - Mixed precision (FP16) on CUDA
    - Cross-subject or random split evaluation
    - Early stopping with patience
    - Best + last checkpoint saving
"""

import os
import sys
import time
import math
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torch.cuda.amp import autocast, GradScaler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.data.ntu_subset import NTUSubsetDataset, get_cross_subject_splits
from src.data.graph import NTUGraph
from src.models.agcn import (
    TwoStreamAGCN, load_pretrained_60cls,
    freeze_backbone, unfreeze_all,
)


def load_config(path: str = "./configs/default.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def cosine_lr(optimizer, epoch, total_epochs, warmup, base_lr):
    """Cosine annealing with linear warmup."""
    if epoch < warmup:
        lr = base_lr * (epoch + 1) / warmup
    else:
        progress = (epoch - warmup) / max(total_epochs - warmup, 1)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def train():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Paths ---
    data_dir = cfg["paths"]["ntu_data_dir"]
    pretrained_path = cfg["paths"]["pretrained_60cls"]
    save_dir = cfg["paths"]["model_save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    tcfg = cfg["training"]

    print("\n" + "=" * 60)
    print("  Cross-Camera 2s-AGCN Training (10 Classes)")
    print("=" * 60)
    print(f"  Device:       {device}")
    print(f"  Data:         {data_dir}")
    print(f"  Pretrained:   {pretrained_path}")
    print(f"  Epochs:       {tcfg['epochs']}")
    print(f"  Batch size:   {tcfg['batch_size']}")
    print(f"  LR:           {tcfg['learning_rate']}")
    print(f"  Freeze:       first {tcfg['freeze_backbone_epochs']} epochs")

    # --- Dataset ---
    # Use 'root' normalization (root-centering only) to match pretrained model's
    # expected data distribution.  The model's internal BatchNorm handles the rest.
    # Full cross-camera normalization is reserved for real-time inference.
    norm_mode = tcfg.get("normalize_mode", "root")
    train_ds = NTUSubsetDataset(
        data_dir, num_frames=cfg["data"]["num_frames"],
        normalize=norm_mode, augment=True,
        aug_max_deg=cfg["normalization"]["augmentation"]["random_rotation_range"],
    )
    val_ds = NTUSubsetDataset(
        data_dir, num_frames=cfg["data"]["num_frames"],
        normalize=norm_mode, augment=False,
    )

    print(f"\n  Total subset samples: {len(train_ds):,}")

    # Cross-subject split
    train_idx, test_idx = get_cross_subject_splits(train_ds)
    # Further split test into val + test
    np.random.shuffle(test_idx)
    val_count = len(test_idx) // 2
    val_idx = test_idx[:val_count]
    test_idx_final = test_idx[val_count:]

    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)

    print(f"  Train: {len(train_subset):,}  Val: {len(val_subset):,}  "
          f"Test: {len(test_idx_final):,}")

    train_loader = DataLoader(
        train_subset, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg["num_workers"], pin_memory=True,
    )

    # --- Model ---
    graph = NTUGraph()
    model = TwoStreamAGCN(
        num_classes=cfg["model"]["num_classes"],
        A_joint=graph.A, A_bone=graph.A,
    ).to(device)

    # Transfer learning
    if os.path.exists(pretrained_path):
        model = load_pretrained_60cls(model, pretrained_path, device)
    else:
        print(f"[WARN] Pretrained checkpoint not found: {pretrained_path}")
        print("       Training from scratch.")

    # --- Optimizer ---
    criterion = nn.CrossEntropyLoss(
        label_smoothing=tcfg.get("label_smoothing", 0.0)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
    )
    scaler = GradScaler(enabled=(device.type == "cuda" and tcfg["mixed_precision"]))

    best_val_acc = 0.0
    patience_counter = 0

    # Save test indices for later evaluation
    np.save(os.path.join(save_dir, "test_indices.npy"), np.array(test_idx_final))

    # --- Training loop ---
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()

        # Phase control: freeze / unfreeze backbone
        if epoch == 1:
            freeze_backbone(model)
        elif epoch == tcfg["freeze_backbone_epochs"] + 1:
            unfreeze_all(model)

        lr = cosine_lr(
            optimizer, epoch - 1, tcfg["epochs"],
            tcfg["warmup_epochs"], tcfg["learning_rate"],
        )

        # === TRAIN ===
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for joint, bone, label in train_loader:
            joint = joint.to(device, non_blocking=True)
            bone = bone.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type == "cuda" and tcfg["mixed_precision"])):
                logits = model(joint, bone)
                loss = criterion(logits, label)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * label.size(0)
            train_correct += (logits.argmax(1) == label).sum().item()
            train_total += label.size(0)

        train_acc = 100.0 * train_correct / max(train_total, 1)

        # === VALIDATE ===
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for joint, bone, label in val_loader:
                joint = joint.to(device, non_blocking=True)
                bone = bone.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)

                with autocast(enabled=(device.type == "cuda")):
                    logits = model(joint, bone)
                    loss = criterion(logits, label)

                val_loss += loss.item() * label.size(0)
                val_correct += (logits.argmax(1) == label).sum().item()
                val_total += label.size(0)

        val_acc = 100.0 * val_correct / max(val_total, 1)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:03d}/{tcfg['epochs']}  "
            f"LR={lr:.6f}  "
            f"Train: {train_acc:5.1f}%  Val: {val_acc:5.1f}%  "
            f"Loss: {train_loss / max(train_total,1):.4f}/{val_loss / max(val_total,1):.4f}  "
            f"[{elapsed:.0f}s]"
        )

        # === SAVE ===
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": cfg,
            }, os.path.join(save_dir, "best_model.pth"))
            print(f"           ** Best model saved ({val_acc:.1f}%)")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= tcfg["early_stopping_patience"]:
            print(f"\n  Early stopping at epoch {epoch} (patience={tcfg['early_stopping_patience']})")
            break

    # Save last checkpoint
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "val_acc": val_acc,
    }, os.path.join(save_dir, "last_model.pth"))

    print("\n" + "=" * 60)
    print(f"  Training complete. Best val accuracy: {best_val_acc:.1f}%")
    print(f"  Checkpoints: {save_dir}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    train()
