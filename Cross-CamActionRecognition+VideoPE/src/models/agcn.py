"""
Adaptive Graph Convolutional Network (AGCN)
============================================

Two-Stream AGCN for skeleton-based action recognition.

Architecture:
    Joint stream:  raw 3D coordinates  → AGCN backbone → logits
    Bone stream:   bone direction vectors → AGCN backbone → logits
    Fusion:        score-level addition (no extra parameters)

Each stream:
    Input:  (N, 3, T, V)
    → BatchNorm1d on flattened (V*C, T)
    → 4× STGCNBlock  [3→64, 64→64, 64→128↓2, 128→256↓2]
    → AdaptiveAvgPool → FC → logits

STGCNBlock = AdaptiveGraphConv + TemporalConv + Residual

AdaptiveGraphConv:
    A_total = A_fixed + A_learned     (data-adaptive topology)
    Output = Σ_k  Conv(X) ⊗ A_total[k]

Supports:
    - Transfer learning from 60-class pretrained weights
    - Head replacement for N-class fine-tuning
    - Feature extraction mode (freeze backbone)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AdaptiveGraphConv(nn.Module):
    """Graph convolution with learnable adjacency residual.

    A_effective = A_fixed + A_learned

    The fixed component encodes skeleton topology; the learned
    component allows the model to discover task-specific dependencies
    (e.g., hand-to-opposite-knee for kicking).
    """

    def __init__(self, in_channels: int, out_channels: int, A: np.ndarray):
        super().__init__()
        self.K, self.V, _ = A.shape

        self.A_fixed = nn.Parameter(
            torch.tensor(A, dtype=torch.float32), requires_grad=False
        )
        self.A_learned = nn.Parameter(torch.zeros_like(self.A_fixed))

        self.conv = nn.Conv2d(in_channels, out_channels * self.K, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        A = self.A_fixed + self.A_learned
        x = self.conv(x)                           # (N, K*C', T, V)
        x = x.view(N, self.K, -1, T, V)            # (N, K, C', T, V)
        out = torch.einsum("nkctv,kvw->nctw", x, A)
        return F.relu(self.bn(out))


class STGCNBlock(nn.Module):
    """Spatial-Temporal GCN Block = GraphConv + TemporalConv + Residual.

    Temporal convolution uses kernel_size=9 with causal-friendly padding.
    Stride=2 blocks downsample the temporal dimension.
    """

    def __init__(self, in_ch: int, out_ch: int, A: np.ndarray, stride: int = 1):
        super().__init__()
        self.gcn = AdaptiveGraphConv(in_ch, out_ch, A)
        self.tcn = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (9, 1), padding=(4, 0), stride=(stride, 1)),
            nn.BatchNorm2d(out_ch),
        )
        self.residual = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


class AGCN(nn.Module):
    """Single-stream Adaptive GCN backbone.

    4 ST-GCN blocks:  3→64  64→64  64→128(↓2)  128→256(↓2)
    """

    def __init__(self, num_classes: int, A: np.ndarray):
        super().__init__()
        V = A.shape[1]
        self.data_bn = nn.BatchNorm1d(3 * V)

        self.layer1 = STGCNBlock(3, 64, A)
        self.layer2 = STGCNBlock(64, 64, A)
        self.layer3 = STGCNBlock(64, 128, A, stride=2)
        self.layer4 = STGCNBlock(128, 256, A, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=0.5)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        # Batch-norm across joint*channel dimension
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1)   # (N, C, T, V)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return 256-d feature vector (before final FC)."""
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.pool(x).flatten(1)


class TwoStreamAGCN(nn.Module):
    """Two-Stream Adaptive GCN (joint + bone, score-level fusion).

    Forward:  logits = joint_stream(joint) + bone_stream(bone)
    """

    def __init__(self, num_classes: int, A_joint: np.ndarray, A_bone: np.ndarray):
        super().__init__()
        self.joint_stream = AGCN(num_classes, A_joint)
        self.bone_stream = AGCN(num_classes, A_bone)

    def forward(
        self, joint: torch.Tensor, bone: torch.Tensor
    ) -> torch.Tensor:
        return self.joint_stream(joint) + self.bone_stream(bone)

    def extract_features(
        self, joint: torch.Tensor, bone: torch.Tensor
    ) -> torch.Tensor:
        """Return concatenated 512-d feature vector (256 per stream)."""
        fj = self.joint_stream.extract_features(joint)
        fb = self.bone_stream.extract_features(bone)
        return torch.cat([fj, fb], dim=1)


# =========================================================================
# Transfer Learning Utilities
# =========================================================================

def load_pretrained_60cls(
    model: TwoStreamAGCN,
    checkpoint_path: str,
    device: torch.device = torch.device("cpu"),
) -> TwoStreamAGCN:
    """Load 60-class pretrained weights, ignoring final FC layers.

    Strategy:
        1. Load full state_dict from checkpoint
        2. Remove keys matching *.fc.weight and *.fc.bias
        3. Load remaining weights with strict=False
        4. FC layers keep their random initialization (10-class head)

    Args:
        model: TwoStreamAGCN instance with 10-class heads
        checkpoint_path: path to 60-class .pth file
        device: target device

    Returns:
        Model with pretrained backbone + fresh classification head.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if isinstance(ckpt, dict):
        sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    else:
        sd = ckpt

    # Filter out classification heads
    filtered = {
        k: v for k, v in sd.items()
        if "fc.weight" not in k and "fc.bias" not in k
    }

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    print(f"[Transfer] Loaded {len(filtered)} params from 60-class model")
    print(f"[Transfer] Skipped FC layers ({len(missing)} missing keys expected)")

    return model


def freeze_backbone(model: TwoStreamAGCN):
    """Freeze all parameters except classification heads.

    Use during early fine-tuning epochs to prevent destroying
    pretrained representations.
    """
    for name, param in model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Freeze] Trainable: {trainable:,} / {total:,} params "
          f"({100 * trainable / total:.1f}%)")


def unfreeze_all(model: TwoStreamAGCN):
    """Unfreeze all parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    print("[Unfreeze] All parameters trainable")
