import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, roc_auc_score, hamming_loss,
    cohen_kappa_score, matthews_corrcoef
)
import warnings
warnings.filterwarnings('ignore')

# ========================================
# CONFIG
# ========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "./output/2s_agcn/best_2s_agcn.pth"
DATA_DIR = "./data/ntu"
NUM_FRAMES = 64
BATCH_SIZE = 32
NUM_CLASSES = 60
VAL_SPLIT = 0.2

# NTU Action Classes
NTU_ACTION_NAMES = {
    0: "drink water", 1: "eat meal", 2: "eat snack", 3: "brush teeth",
    4: "brush hair", 5: "drop", 6: "pickup", 7: "throw", 8: "sit down",
    9: "stand up", 10: "clapping", 11: "reading", 12: "writing", 13: "tear up paper",
    14: "wear jacket", 15: "take off jacket", 16: "wear a shoe", 17: "take off a shoe",
    18: "wear on glasses", 19: "take off glasses", 20: "put on a hat", 21: "take off a hat",
    22: "cheer up", 23: "hand waving", 24: "kicking something", 25: "reach into pocket",
    26: "hopping", 27: "jump up", 28: "make a phone call", 29: "playing with phone",
    30: "typing", 31: "pointing", 32: "taking a selfie", 33: "check time",
    34: "rub two hands together", 35: "nod head", 36: "shake head", 37: "wipe face",
    38: "salute", 39: "put palms together", 40: "open a book", 41: "close a book",
    42: "put on a backpack", 43: "take off a backpack", 44: "throw from bottom up",
    45: "play with a yo-yo", 46: "play a game", 47: "cross hands in front",
    48: "sneeze/cough", 49: "staggering", 50: "falling", 51: "touch pocket",
    52: "playing with phone", 53: "pushing", 54: "pulling", 55: "dabbing",
    56: "fan self", 57: "punch", 58: "kick", 59: "cracking knuckles"
}

# ========================================
# LOAD MODULES
# ========================================
print("\n" + "="*80)
print("  2s-AGCN COMPREHENSIVE EVALUATION METRICS")
print("="*80)

try:
    from src.data.ntu_2s_dataset import NTU_2S_AGCN_Dataset
    from src.data.ntu_graph import NTUGraph
    from src.models.agcn import TwoStreamAGCN
    print("\n[✓] All modules imported successfully")
except Exception as e:
    print(f"\n[✗] Import Error: {e}")
    exit(1)

# ========================================
# LOAD DATA
# ========================================
print("[•] Loading dataset...")
try:
    dataset = NTU_2S_AGCN_Dataset(DATA_DIR, num_frames=NUM_FRAMES)
    print(f"[✓] Dataset loaded: {len(dataset):,} samples")
    
    # Split into train and validation
    val_size = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"[✓] Train set: {train_size:,} | Val set: {val_size:,}")
except Exception as e:
    print(f"[✗] Dataset Error: {e}")
    exit(1)

# ========================================
# LOAD MODEL
# ========================================
print("[•] Loading model...")
try:
    graph = NTUGraph()
    A_joint = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
    A_bone = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
    
    model = TwoStreamAGCN(
        num_classes=NUM_CLASSES,
        A_joint=A_joint,
        A_bone=A_bone
    ).to(DEVICE)
    
    if not os.path.exists(CKPT_PATH):
        print(f"[✗] Checkpoint not found: {CKPT_PATH}")
        exit(1)
    
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
        elif "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)
    
    model.eval()
    print("[✓] Model loaded successfully")
except Exception as e:
    print(f"[✗] Model Error: {e}")
    exit(1)

# ========================================
# CREATE DATA LOADERS
# ========================================
print("[•] Creating data loaders...")
try:
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    print(f"[✓] Validation loader created: {len(val_loader)} batches")
except Exception as e:
    print(f"[✗] DataLoader Error: {e}")
    exit(1)

# ========================================
# EVALUATION FUNCTION
# ========================================
def evaluate_model(model, data_loader, device):
    """
    Comprehensive model evaluation
    Returns predictions, ground truth, and probabilities
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_logits = []
    
    print("\n[•] Running inference on validation set...")
    
    with torch.no_grad():
        for batch_idx, (joint, bone, label) in enumerate(data_loader):
            joint = joint.to(device, non_blocking=True)
            bone = bone.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            
            # Forward pass
            logits = model(joint, bone)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            # Store results
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
            
            # Progress
            if (batch_idx + 1) % 10 == 0:
                print(f"  [{batch_idx + 1}/{len(data_loader)}] batches processed")
    
    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
        np.array(all_logits)
    )

# ========================================
# RUN EVALUATION
# ========================================
print("\n" + "="*80)
print("  RUNNING EVALUATION")
print("="*80)

preds, labels, probs, logits = evaluate_model(model, val_loader, DEVICE)

print(f"\n[✓] Evaluation complete!")
print(f"    Total predictions: {len(preds)}")
print(f"    Predictions shape: {preds.shape}")
print(f"    Ground truth shape: {labels.shape}")

# ========================================
# COMPUTE METRICS
# ========================================
print("\n" + "="*80)
print("  OVERALL METRICS")
print("="*80)

# Overall Accuracy
overall_acc = accuracy_score(labels, preds)
print(f"\n[Overall Accuracy]: {overall_acc*100:.2f}%")

# Top-5 Accuracy
top5_correct = sum(1 for i in range(len(labels)) 
                   if labels[i] in np.argsort(probs[i])[-5:])
top5_acc = top5_correct / len(labels)
print(f"[Top-5 Accuracy]:   {top5_acc*100:.2f}%")

# Precision, Recall, F1-Score
precision, recall, f1, _ = precision_recall_fscore_support(
    labels, preds, average='weighted', zero_division=0
)
print(f"[Weighted Precision]: {precision:.4f}")
print(f"[Weighted Recall]:    {recall:.4f}")
print(f"[Weighted F1-Score]:  {f1:.4f}")

# Macro averages
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
    labels, preds, average='macro', zero_division=0
)
print(f"\n[Macro Precision]:  {precision_macro:.4f}")
print(f"[Macro Recall]:     {recall_macro:.4f}")
print(f"[Macro F1-Score]:   {f1_macro:.4f}")

# Cohen's Kappa (inter-rater agreement)
kappa = cohen_kappa_score(labels, preds)
print(f"\n[Cohen's Kappa]:    {kappa:.4f} (Agreement measure)")

# Matthews Correlation Coefficient (multi-class)
mcc = matthews_corrcoef(labels, preds)
print(f"[Matthews MCC]:     {mcc:.4f}")

# ========================================
# PER-CLASS METRICS
# ========================================
print("\n" + "="*80)
print("  PER-CLASS METRICS (Top 10 & Bottom 10)")
print("="*80)

precision_per_class, recall_per_class, f1_per_class, support_per_class = \
    precision_recall_fscore_support(labels, preds, average=None, zero_division=0)

# Create per-class dataframe
per_class_metrics = []
for class_idx in range(NUM_CLASSES):
    per_class_metrics.append({
        'Class': class_idx,
        'Action': NTU_ACTION_NAMES.get(class_idx, f"Class {class_idx}"),
        'Precision': precision_per_class[class_idx],
        'Recall': recall_per_class[class_idx],
        'F1-Score': f1_per_class[class_idx],
        'Support': int(support_per_class[class_idx])
    })

# Sort by F1-Score
per_class_metrics_sorted = sorted(per_class_metrics, 
                                  key=lambda x: x['F1-Score'], 
                                  reverse=True)

print("\n[TOP 10 BEST PERFORMING CLASSES]")
print(f"{'Class':6} {'Action':30} {'Precision':11} {'Recall':11} {'F1-Score':11} {'Support':8}")
print("─" * 87)
for i, m in enumerate(per_class_metrics_sorted[:10]):
    print(f"{m['Class']:6d} {m['Action']:30} {m['Precision']:11.4f} "
          f"{m['Recall']:11.4f} {m['F1-Score']:11.4f} {m['Support']:8d}")

print("\n[TOP 10 WORST PERFORMING CLASSES]")
print(f"{'Class':6} {'Action':30} {'Precision':11} {'Recall':11} {'F1-Score':11} {'Support':8}")
print("─" * 87)
for i, m in enumerate(per_class_metrics_sorted[-10:]):
    print(f"{m['Class']:6d} {m['Action']:30} {m['Precision']:11.4f} "
          f"{m['Recall']:11.4f} {m['F1-Score']:11.4f} {m['Support']:8d}")

# ========================================
# CONFUSION MATRIX
# ========================================
print("\n[•] Computing confusion matrix...")
cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
print(f"[✓] Confusion matrix shape: {cm.shape}")

# ========================================
# VISUALIZATIONS
# ========================================
print("\n[•] Generating visualizations...")
os.makedirs("./output/evaluation", exist_ok=True)

# 1. Full Confusion Matrix Heatmap
fig, ax = plt.subplots(figsize=(20, 18))
sns.heatmap(cm, cmap='Blues', cbar=True, ax=ax, xticklabels=False, yticklabels=False)
ax.set_xlabel('Predicted Label', fontsize=14)
ax.set_ylabel('True Label', fontsize=14)
ax.set_title('Confusion Matrix - 2s-AGCN (60 Classes)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('./output/evaluation/confusion_matrix_full.png', dpi=150, bbox_inches='tight')
print("[✓] Saved: confusion_matrix_full.png")
plt.close()

# 2. Normalized Confusion Matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(20, 18))
sns.heatmap(cm_normalized, cmap='YlOrRd', cbar=True, ax=ax, 
            xticklabels=False, yticklabels=False, vmin=0, vmax=1)
ax.set_xlabel('Predicted Label', fontsize=14)
ax.set_ylabel('True Label', fontsize=14)
ax.set_title('Normalized Confusion Matrix - 2s-AGCN', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('./output/evaluation/confusion_matrix_normalized.png', dpi=150, bbox_inches='tight')
print("[✓] Saved: confusion_matrix_normalized.png")
plt.close()

# 3. Per-Class Metrics Bar Chart
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#f8f9fa')

classes_short = [f"C{i}" for i in range(NUM_CLASSES)]

axes[0].bar(classes_short, precision_per_class, color='#2E86AB', alpha=0.8)
axes[0].set_title('Precision per Class', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Precision', fontsize=12)
axes[0].set_ylim([0, 1.1])
axes[0].tick_params(axis='x', rotation=45, labelsize=8)
axes[0].grid(axis='y', alpha=0.3)

axes[1].bar(classes_short, recall_per_class, color='#A23B72', alpha=0.8)
axes[1].set_title('Recall per Class', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Recall', fontsize=12)
axes[1].set_ylim([0, 1.1])
axes[1].tick_params(axis='x', rotation=45, labelsize=8)
axes[1].grid(axis='y', alpha=0.3)

axes[2].bar(classes_short, f1_per_class, color='#F18F01', alpha=0.8)
axes[2].set_title('F1-Score per Class', fontsize=14, fontweight='bold')
axes[2].set_ylabel('F1-Score', fontsize=12)
axes[2].set_ylim([0, 1.1])
axes[2].tick_params(axis='x', rotation=45, labelsize=8)
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('./output/evaluation/per_class_metrics.png', dpi=150, bbox_inches='tight')
print("[✓] Saved: per_class_metrics.png")
plt.close()

# 4. Distribution of Support per Class
fig, ax = plt.subplots(figsize=(16, 6))
colors = plt.cm.viridis(np.linspace(0, 1, NUM_CLASSES))
bars = ax.bar(classes_short, support_per_class, color=colors, alpha=0.8)
ax.set_title('Sample Distribution per Class', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_xlabel('Class', fontsize=12)
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('./output/evaluation/class_distribution.png', dpi=150, bbox_inches='tight')
print("[✓] Saved: class_distribution.png")
plt.close()

# 5. Accuracy Distribution
fig, ax = plt.subplots(figsize=(16, 6))
class_accuracies = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
colors_acc = ['#2ecc71' if acc > 0.8 else '#f39c12' if acc > 0.6 else '#e74c3c' 
              for acc in class_accuracies]
ax.bar(classes_short, class_accuracies, color=colors_acc, alpha=0.8)
ax.axhline(y=overall_acc, color='red', linestyle='--', linewidth=2, label=f'Overall Acc: {overall_acc:.2%}')
ax.set_title('Per-Class Accuracy Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_xlabel('Class', fontsize=12)
ax.set_ylim([0, 1.1])
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('./output/evaluation/per_class_accuracy.png', dpi=150, bbox_inches='tight')
print("[✓] Saved: per_class_accuracy.png")
plt.close()

# ========================================
# SAVE DETAILED REPORT
# ========================================
print("\n[•] Generating detailed report...")

report_path = './output/evaluation/evaluation_report.txt'
with open(report_path, 'w') as f:
    f.write("="*80 + "\n")
    f.write("  2s-AGCN SKELETON ACTION RECOGNITION - EVALUATION REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("OVERALL METRICS\n")
    f.write("-"*80 + "\n")
    f.write(f"Overall Accuracy:      {overall_acc*100:.2f}%\n")
    f.write(f"Top-5 Accuracy:        {top5_acc*100:.2f}%\n")
    f.write(f"Weighted Precision:    {precision:.4f}\n")
    f.write(f"Weighted Recall:       {recall:.4f}\n")
    f.write(f"Weighted F1-Score:     {f1:.4f}\n")
    f.write(f"Macro Precision:       {precision_macro:.4f}\n")
    f.write(f"Macro Recall:          {recall_macro:.4f}\n")
    f.write(f"Macro F1-Score:        {f1_macro:.4f}\n")
    f.write(f"Cohen's Kappa:         {kappa:.4f}\n")
    f.write(f"Matthews MCC:          {mcc:.4f}\n\n")
    
    f.write("PER-CLASS METRICS\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Class':6} {'Action':30} {'Precision':11} {'Recall':11} {'F1-Score':11} {'Support':8}\n")
    f.write("-"*87 + "\n")
    
    for m in per_class_metrics_sorted:
        f.write(f"{m['Class']:6d} {m['Action']:30} {m['Precision']:11.4f} "
                f"{m['Recall']:11.4f} {m['F1-Score']:11.4f} {m['Support']:8d}\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("SCIKIT-LEARN CLASSIFICATION REPORT\n")
    f.write("="*80 + "\n\n")
    f.write(classification_report(labels, preds, 
                                  target_names=[NTU_ACTION_NAMES.get(i, f"Class {i}") 
                                               for i in range(NUM_CLASSES)]))

print(f"[✓] Saved: evaluation_report.txt")

# ========================================
# SUMMARY
# ========================================
print("\n" + "="*80)
print("  EVALUATION SUMMARY")
print("="*80)
print(f"\n[Overall Test Accuracy]:     {overall_acc*100:.2f}%")
print(f"[Top-5 Accuracy]:             {top5_acc*100:.2f}%")
print(f"[Weighted F1-Score]:          {f1:.4f}")
print(f"[Macro F1-Score]:             {f1_macro:.4f}")
print(f"[Cohen's Kappa]:              {kappa:.4f}")
print(f"[Matthews Correlation]:       {mcc:.4f}")
print(f"\n[Best Class]:  {per_class_metrics_sorted[0]['Action']} (F1: {per_class_metrics_sorted[0]['F1-Score']:.4f})")
print(f"[Worst Class]: {per_class_metrics_sorted[-1]['Action']} (F1: {per_class_metrics_sorted[-1]['F1-Score']:.4f})")
print(f"\n[Output Directory]: ./output/evaluation/")
print("="*80 + "\n")

print("[✓] ALL EVALUATIONS COMPLETE!\n")