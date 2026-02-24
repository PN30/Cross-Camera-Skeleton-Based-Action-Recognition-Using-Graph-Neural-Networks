import torch
import torch.nn as nn
from src.models.agcn_model import AGCN


class TwoStreamAGCN(nn.Module):
    """
    Two-Stream Adaptive GCN (Joint + Bone)
    """

    def __init__(self, num_classes=60):
        super().__init__()

        self.joint_stream = AGCN(num_classes=num_classes, in_channels=3)
        self.bone_stream  = AGCN(num_classes=num_classes, in_channels=3)

        # Fusion (late fusion, paper-style)
        self.fc = nn.Linear(num_classes * 2, num_classes)

    def forward(self, joint, bone):
        """
        joint: (N, 3, T, V)
        bone : (N, 3, T, V)
        """

        out_joint = self.joint_stream(joint)
        out_bone  = self.bone_stream(bone)

        out = torch.cat([out_joint, out_bone], dim=1)
        return self.fc(out)
