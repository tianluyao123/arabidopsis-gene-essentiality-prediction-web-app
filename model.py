import torch
import torch.nn as nn
from torch_geometric.data import Data


class ResidualGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.linear(x)
        if x.size(0) > 1:
            x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x + residual


class SimpleModel(nn.Module):
    def __init__(self, main_feat_dim=640, bio_feat_dim=128, gcn_hidden=256,
                 gcn_layers=3, dropout=0.3):
        super().__init__()

        total_feat_dim = main_feat_dim + bio_feat_dim  # 640 + 128 = 768

        print(f"  - 模型输入维度：{total_feat_dim}（主特征{main_feat_dim} + 生物特征{bio_feat_dim}）")

        self.input_projection = nn.Sequential(
            nn.Linear(total_feat_dim, gcn_hidden),
            nn.BatchNorm1d(gcn_hidden),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.gcn_layers = nn.ModuleList()
        for i in range(gcn_layers):
            in_dim = gcn_hidden if i == 0 else gcn_hidden
            self.gcn_layers.append(ResidualGCNLayer(in_dim, gcn_hidden, dropout))

        self.classifier = nn.Sequential(
            nn.Linear(gcn_hidden, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, batch):
        x_main = batch.x_p.squeeze(1)

        if x_main.dtype != torch.float32:
            x_main = x_main.float()

        # 处理单样本BatchNorm问题
        if x_main.size(0) == 1:
            for m in self.input_projection.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
            for m in self.classifier.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

        x = self.input_projection(x_main)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        for gcn_layer in self.gcn_layers:
            x = gcn_layer(x)

        logits = self.classifier(x)
        return logits
