import torch
import torch.nn as nn

from src.models.st_agcn_block import STAGCNBlock
from src.data.ntu_graph import NTUGraph


class AGCN(nn.Module):
    """
    2s-AGCN Single Stream (Joint or Bone)
    """

    def __init__(self, num_classes=60, in_channels=3):
        super().__init__()

        # Load NTU graph
        graph = NTUGraph()
        A = torch.tensor(graph.A, dtype=torch.float32)

        self.register_buffer("A", A)

        # Data normalization
        self.data_bn = nn.BatchNorm1d(in_channels * 25)

        # =========================
        # ST-AGCN layers
        # =========================
        self.layers = nn.ModuleList([
            STAGCNBlock(in_channels, 64, A, residual=False),
            STAGCNBlock(64, 64, A),
            STAGCNBlock(64, 64, A),
            STAGCNBlock(64, 64, A),

            STAGCNBlock(64, 128, A, stride=2),
            STAGCNBlock(128, 128, A),
            STAGCNBlock(128, 128, A),

            STAGCNBlock(128, 256, A, stride=2),
            STAGCNBlock(256, 256, A),
            STAGCNBlock(256, 256, A),
        ])

        # Classifier
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        """
        x: (N, C, T, V)
        """

        N, C, T, V = x.shape

        # -------- Data BN --------
        x = x.permute(0, 3, 1, 2).contiguous()  # (N, V, C, T)
        x = x.view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T)
        x = x.permute(0, 2, 3, 1).contiguous()  # (N, C, T, V)

        # -------- ST-AGCN blocks --------
        for layer in self.layers:
            x = layer(x)

        # -------- Global pooling --------
        x = x.mean(dim=[2, 3])  # (N, 256)

        return self.fc(x)
