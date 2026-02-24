import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# Adaptive Graph Convolution
# =========================================================
class AdaptiveGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.K, self.V, _ = A.shape

        self.A_fixed = nn.Parameter(
            torch.tensor(A, dtype=torch.float32),
            requires_grad=False
        )

        self.A_learned = nn.Parameter(
            torch.zeros_like(self.A_fixed)
        )

        self.conv = nn.Conv2d(
            in_channels,
            out_channels * self.K,
            kernel_size=1
        )

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x: (N, C, T, V)
        N, C, T, V = x.shape

        A = self.A_fixed + self.A_learned          # (K, V, V)
        x = self.conv(x)                           # (N, K*C, T, V)
        x = x.view(N, self.K, -1, T, V)            # (N, K, C, T, V)

        out = torch.einsum("nkctv,kvw->nctw", x, A)
        out = self.bn(out)
        return F.relu(out)


# =========================================================
# ST-GCN Block
# =========================================================
class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1):
        super().__init__()

        self.gcn = AdaptiveGraphConv(in_channels, out_channels, A)
        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                padding=(4, 0),
                stride=(stride, 1)
            ),
            nn.BatchNorm2d(out_channels)
        )

        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        res = self.residual(x)
        x = self.gcn(x)
        x = self.tcn(x)
        return self.relu(x + res)


# =========================================================
# Single Stream AGCN
# =========================================================
class AGCN(nn.Module):
    def __init__(self, num_classes, A):
        super().__init__()

        self.data_bn = nn.BatchNorm1d(3 * A.shape[1])

        self.layer1 = STGCNBlock(3, 64, A)
        self.layer2 = STGCNBlock(64, 64, A)
        self.layer3 = STGCNBlock(64, 128, A, stride=2)
        self.layer4 = STGCNBlock(128, 256, A, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (N, 3, T, V)
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.fc(x)


# =========================================================
# ✅ TWO-STREAM AGCN (THIS IS WHAT TRAINING EXPECTS)
# =========================================================
class TwoStreamAGCN(nn.Module):
    def __init__(self, num_classes, A_joint, A_bone):
        super().__init__()

        self.joint_stream = AGCN(num_classes, A_joint)
        self.bone_stream = AGCN(num_classes, A_bone)

    def forward(self, joint, bone):
        out_joint = self.joint_stream(joint)
        out_bone = self.bone_stream(bone)
        return out_joint + out_bone
