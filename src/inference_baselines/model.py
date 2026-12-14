# Adapted from TLOB f1c0af4d81067978914361766db0457a7d8b6a46. See LICENSE-TLOB.
from torch import nn
from torch.nn import functional as F
import torch
from .bin import BiN

class MLPLOB(nn.Module):
    def __init__(self,
                 hidden_dim: int,
                 num_layers: int,
                 seq_size: int,
                 num_features: int,
                 dataset_type: str,
                 intermediate_expansion: int = 4,
                 final_expansion: int = 2,
                 output_dim: int = 3,
                 feature_std_floor: float | None = None,
                 dropout: float = 0.0,
                 ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dataset_type = dataset_type
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.order_type_embedder = nn.Embedding(3, 1)
        self.first_layer = nn.Linear(num_features, hidden_dim)
        self.norm_layer = BiN(num_features, seq_size, feature_std_floor)
        self.layers.append(self.first_layer)
        self.layers.append(nn.GELU())
        for i in range(num_layers):
            if i != num_layers-1:
                self.layers.append(MLP(hidden_dim, hidden_dim*intermediate_expansion, hidden_dim))
                self.layers.append(MLP(seq_size, seq_size*intermediate_expansion, seq_size))
            else:
                self.layers.append(MLP(hidden_dim, hidden_dim*final_expansion, hidden_dim//4))
                self.layers.append(MLP(seq_size, seq_size*final_expansion, seq_size//4))

        total_dim = (hidden_dim//4)*(seq_size//4)
        self.final_layers = nn.ModuleList()
        while total_dim > 128:
            self.final_layers.append(nn.Linear(total_dim, total_dim//4))
            self.final_layers.append(nn.GELU())
            total_dim = total_dim//4
        self.final_layers.append(nn.Linear(total_dim, output_dim))

    def forward(self, input):
        if self.dataset_type == "LOBSTER":
            continuous_features = torch.cat([input[:, :, :41], input[:, :, 42:]], dim=2)
            order_type = input[:, :, 41].long()
            order_type_emb = self.order_type_embedder(order_type).detach()
            x = torch.cat([continuous_features, order_type_emb], dim=2)
        else:
            x = input
        x = x.permute(0, 2, 1)
        x = self.norm_layer(x)
        x = x.permute(0, 2, 1)
        for layer in self.layers:
            x = layer(x)
            x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], -1)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        for layer in self.final_layers:
            x = layer(x)
        return x


class MLP(nn.Module):
    def __init__(self,
                 start_dim: int,
                 hidden_dim: int,
                 final_dim: int
                 ) -> None:
        super().__init__()

        self.layer_norm = nn.LayerNorm(final_dim)
        self.fc = nn.Linear(start_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, final_dim)
        self.gelu = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.fc(x)
        x = self.gelu(x)
        x = self.fc2(x)
        if x.shape[2] == residual.shape[2]:
            x = x + residual
        x = self.layer_norm(x)
        x = self.gelu(x)
        return x
