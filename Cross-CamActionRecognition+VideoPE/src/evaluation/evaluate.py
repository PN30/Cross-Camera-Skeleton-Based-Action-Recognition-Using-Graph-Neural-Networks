"""
Conference-Grade Evaluation Suite
==================================

Comprehensive evaluation for cross-camera skeleton action recognition:

1. **Cross-subject evaluation**: Train/test split per NTU protocol
2. **Cross-view evaluation**:   Train on cameras {1,2}, test on camera 3
3. **Per-class metrics**:       Precision, recall, F1 per action
4. **Confusion matrix**:        Full + normalized heatmaps
5. **Temporal stability**:      Measure prediction consistency over time
6. **Robustness analysis**:     Accuracy under synthetic view perturbation

Outputs:
    - Console summary
    - Saved plots (confusion matrix, per-class bars, stability)
    - Text report file
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, cohen_kappa_score, matthews_corrcoef,
)
import warnings
warnings.filterwarnings("ignore")

from src.data.ntu_subset import (
    NTUSubsetDataset, SUBSET_NAMES,
    get_cross_view_splits, get_cross_subject_splits,
)
from src.data.graph import NTUGraph, NTU_BONES
from src.normalization.cross_camera_norm import compute_bone_vectors
from src.models.agcn import TwoStreamAGCN


# =========================================================================
# CONFIG
# =========================================================================
NUM_CLASSES = 10
NUM_FRAMES = 64
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt_path: str) -> TwoStreamAGCN:
    graph = NTUGraph()
    model = TwoStreamAGCN(NUM_CLASSES, graph.A, graph.A).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def evaluate_loader(model, loader):
    """Run inference on a DataLoader, return predictions + labels + probs."""
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for joint, bone, label in loader:
            joint = joint.to(DEVICE)
            bone = bone.to(DEVICE)
            logits = model(joint, bone)
            probs = torch.softmax(logits, dim=1)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(label.numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def print_metrics(preds, labels, title=""):
    """Print comprehensive metrics."""
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    pm, rm, f1m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    kappa = cohen_kappa_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)

    print(f"\n  {title}")
    print(f"  {'─' * 50}")
    print(f"  Accuracy:          {acc * 100:6.2f}%")
    print(f"  Weighted F1:       {f1:.4f}")
    print(f"  Macro F1:          {f1m:.4f}")
    print(f"  Cohen's Kappa:     {kappa:.4f}")
    print(f"  Matthews MCC:      {mcc:.4f}")

    return {"acc": acc, "wf1": f1, "mf1": f1m, "kappa": kappa, "mcc": mcc}


def plot_confusion_matrix(labels, preds, save_path, title="Confusion Matrix"):
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    names = [SUBSET_NAMES[i] for i in range(NUM_CLASSES)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor("white")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=names, yticklabels=names)
    axes[0].set_title(f"{title} (Counts)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1],
                xticklabels=names, yticklabels=names, vmin=0, vmax=1)
    axes[1].set_title(f"{title} (Normalized)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_per_class_metrics(labels, preds, save_path):
    """Bar chart of per-class precision, recall, F1."""
    p, r, f1, sup = precision_recall_fscore_support(
        labels, preds, average=None, labels=range(NUM_CLASSES), zero_division=0
    )
    names = [SUBSET_NAMES[i] for i in range(NUM_CLASSES)]
    x = np.arange(NUM_CLASSES)

    fig, ax = plt.subplots(figsize=(14, 5))
    w = 0.25
    ax.bar(x - w, p, w, label="Precision", color="#2196F3", alpha=0.85)
    ax.bar(x, r, w, label="Recall", color="#FF5722", alpha=0.85)
    ax.bar(x + w, f1, w, label="F1-Score", color="#4CAF50", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Metrics", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def temporal_stability_analysis(model, dataset, indices, save_path, n_samples=50):
    """Measure prediction consistency across overlapping windows.

    For each sample, slide a window frame-by-frame and measure how
    often the prediction changes.  Lower flip rate = more stable.

    Metric: flip_rate = # prediction changes / # predictions per sample
    """
    print("\n  Running temporal stability analysis...")

    np.random.seed(42)
    chosen = np.random.choice(indices, min(n_samples, len(indices)), replace=False)
    flip_rates = []

    for idx in chosen:
        joint, bone, label = dataset[idx]
        T = joint.shape[1]

        if T < 32:
            continue

        preds = []
        # Slide window of 32 frames with stride 1
        for start in range(0, T - 32 + 1, 1):
            j_clip = joint[:, start:start + 32, :].unsqueeze(0).to(DEVICE)
            b_clip = bone[:, start:start + 32, :].unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = model(j_clip, b_clip)
                pred = logits.argmax(1).item()
            preds.append(pred)

        if len(preds) < 2:
            continue

        flips = sum(1 for i in range(1, len(preds)) if preds[i] != preds[i - 1])
        flip_rates.append(flips / (len(preds) - 1))

    if len(flip_rates) == 0:
        print("  No valid samples for stability analysis.")
        return

    mean_flip = np.mean(flip_rates)
    std_flip = np.std(flip_rates)

    print(f"  Temporal Flip Rate:  {mean_flip:.4f} +/- {std_flip:.4f}")
    print(f"  (Lower is better. 0.0 = perfectly stable)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(flip_rates, bins=20, color="#607D8B", alpha=0.85, edgecolor="white")
    ax.axvline(mean_flip, color="red", linestyle="--", linewidth=2,
               label=f"Mean: {mean_flip:.3f}")
    ax.set_xlabel("Flip Rate")
    ax.set_ylabel("Count")
    ax.set_title("Temporal Stability (Prediction Flip Rate)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def robustness_rotation_test(model, dataset, indices, save_path, n_samples=200):
    """Test accuracy under synthetic Y-axis rotation perturbation.

    Applies rotations from 0° to 180° and measures accuracy drop.
    Models with good cross-camera normalization should be robust.
    """
    from src.normalization.cross_camera_norm import rotation_align_y

    print("\n  Running rotation robustness test...")

    angles = np.arange(0, 181, 15)
    acc_per_angle = []

    np.random.seed(42)
    chosen = np.random.choice(indices, min(n_samples, len(indices)), replace=False)

    for angle in angles:
        correct = 0
        total = 0
        theta = np.radians(angle)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

        for idx in chosen:
            joint, bone, label = dataset[idx]
            # Rotate joint stream
            j_np = joint.numpy().transpose(1, 2, 0)   # (T, V, 3)
            j_rot = np.einsum("tvc,dc->tvd", j_np, R)
            j_rot = torch.from_numpy(j_rot.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

            # Recompute bones on rotated joints
            b_rot_np = compute_bone_vectors(j_np @ R.T, NTU_BONES)
            b_rot = torch.from_numpy(
                b_rot_np.transpose(2, 0, 1).astype(np.float32)
            ).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                pred = model(j_rot, b_rot).argmax(1).item()

            if pred == label.item():
                correct += 1
            total += 1

        acc_per_angle.append(correct / max(total, 1))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(angles, [a * 100 for a in acc_per_angle], "o-",
            color="#E91E63", linewidth=2, markersize=6)
    ax.set_xlabel("Y-axis Rotation (degrees)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Robustness to Viewpoint Rotation", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")
    print(f"  Accuracy @ 0°: {acc_per_angle[0]*100:.1f}%  "
          f"@ 90°: {acc_per_angle[6]*100:.1f}%  "
          f"@ 180°: {acc_per_angle[-1]*100:.1f}%")


# =========================================================================
# MAIN
# =========================================================================
def evaluate(
    model_path: str = "./output/models/best_model.pth",
    data_dir: str = "../SkeletonGraph-ActionRecognition/data/ntu",
    output_dir: str = "./output/evaluation",
):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Cross-Camera 2s-AGCN — Evaluation Suite")
    print("=" * 60)

    model = load_model(model_path)
    print(f"[OK] Model loaded: {model_path}")

    dataset = NTUSubsetDataset(data_dir, num_frames=NUM_FRAMES, normalize="root", augment=False)
    print(f"[OK] Dataset: {len(dataset):,} samples (10 classes)")

    # ================================================================
    # 1. CROSS-SUBJECT EVALUATION
    # ================================================================
    print("\n" + "─" * 60)
    print("  1. Cross-Subject Evaluation")
    print("─" * 60)

    train_idx, test_idx = get_cross_subject_splits(dataset)
    test_loader = DataLoader(
        Subset(dataset, test_idx), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0,
    )
    preds, labels, probs = evaluate_loader(model, test_loader)
    cs_metrics = print_metrics(preds, labels, "Cross-Subject Results")

    plot_confusion_matrix(
        labels, preds,
        os.path.join(output_dir, "confusion_matrix_cross_subject.png"),
        "Cross-Subject Confusion Matrix",
    )
    plot_per_class_metrics(
        labels, preds,
        os.path.join(output_dir, "per_class_cross_subject.png"),
    )

    # ================================================================
    # 2. CROSS-VIEW EVALUATION
    # ================================================================
    print("\n" + "─" * 60)
    print("  2. Cross-View Evaluation")
    print("─" * 60)

    try:
        view_splits = get_cross_view_splits(dataset)
        # Train on views 1+2, test on view 3
        train_view_idx = view_splits[1] + view_splits[2]
        test_view_idx = view_splits[3]

        if len(test_view_idx) > 0:
            test_view_loader = DataLoader(
                Subset(dataset, test_view_idx), batch_size=BATCH_SIZE,
                shuffle=False, num_workers=0,
            )
            preds_v, labels_v, _ = evaluate_loader(model, test_view_loader)
            cv_metrics = print_metrics(preds_v, labels_v, "Cross-View (test=cam3)")

            plot_confusion_matrix(
                labels_v, preds_v,
                os.path.join(output_dir, "confusion_matrix_cross_view.png"),
                "Cross-View Confusion Matrix",
            )

            # Per-camera accuracy
            for cam_id in [1, 2, 3]:
                if len(view_splits[cam_id]) > 0:
                    cam_loader = DataLoader(
                        Subset(dataset, view_splits[cam_id]),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                    )
                    p, l, _ = evaluate_loader(model, cam_loader)
                    acc = accuracy_score(l, p)
                    print(f"  Camera {cam_id}: {acc * 100:.2f}% "
                          f"({len(view_splits[cam_id])} samples)")
        else:
            print("  [SKIP] No camera-3 samples found")
    except Exception as e:
        print(f"  [SKIP] Cross-view: {e}")

    # ================================================================
    # 3. TEMPORAL STABILITY
    # ================================================================
    print("\n" + "─" * 60)
    print("  3. Temporal Stability Analysis")
    print("─" * 60)

    temporal_stability_analysis(
        model, dataset, test_idx,
        os.path.join(output_dir, "temporal_stability.png"),
    )

    # ================================================================
    # 4. ROTATION ROBUSTNESS
    # ================================================================
    print("\n" + "─" * 60)
    print("  4. Rotation Robustness")
    print("─" * 60)

    robustness_rotation_test(
        model, dataset, test_idx,
        os.path.join(output_dir, "rotation_robustness.png"),
    )

    # ================================================================
    # 5. SAVE TEXT REPORT
    # ================================================================
    report_path = os.path.join(output_dir, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Cross-Camera Action Recognition - Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Dataset: {data_dir}\n")
        f.write(f"Classes: {NUM_CLASSES}\n")
        f.write(f"Frames: {NUM_FRAMES}\n\n")

        f.write("Cross-Subject Metrics:\n")
        for k, v in cs_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")

        f.write("\nPer-Class Report (Cross-Subject):\n")
        f.write(classification_report(
            labels, preds,
            target_names=[SUBSET_NAMES[i] for i in range(NUM_CLASSES)],
            zero_division=0,
        ))

    print(f"\n  Report saved: {report_path}")
    print("\n" + "=" * 60)
    print("  Evaluation complete.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="./output/models/best_model.pth")
    parser.add_argument("--data", default="../SkeletonGraph-ActionRecognition/data/ntu")
    parser.add_argument("--output", default="./output/evaluation")
    args = parser.parse_args()
    evaluate(args.model, args.data, args.output)
