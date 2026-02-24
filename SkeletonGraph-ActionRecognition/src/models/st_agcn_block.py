import torch
import torch.nn as nn
from src.models.agcn import AdaptiveGraphConv


class STAGCNBlock(nn.Module):
    """
    Spatial-Temporal AGCN Block
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        A,
        stride=1,
        residual=True
    ):
        super().__init__()

        # 1️⃣ Spatial Graph Convolution
        self.gcn = AdaptiveGraphConv(
            in_channels=in_channels,
            out_channels=out_channels,
            A=A
        )

        # 2️⃣ Temporal Convolution (TCN)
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

        # 3️⃣ Residual connection
        if not residual:
            self.residual = lambda x: 0

        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x

        else:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)
                ),
                nn.BatchNorm2d(out_channels)
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        x: (N, C, T, V)
        """
        res = self.residual(x)
        x = self.gcn(x) 
        x = self.tcn(x)
        x = x + res
        return self.relu(x)
