import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_softmax, scatter_sum


class GlobalFeatureLearning(nn.Module):

    def __init__(self, in_channels, hidden_channels, k=16, temperature=1.0):
        super(GlobalFeatureLearning, self).__init__()
        self.k = k
        self.temperature = temperature
        self.hidden_channels = hidden_channels

        self.query_conv = nn.Linear(in_channels, hidden_channels)
        self.key_conv = nn.Linear(in_channels, hidden_channels)
        self.value_conv = nn.Linear(in_channels, hidden_channels)

        self.output_conv = nn.Linear(hidden_channels, hidden_channels)

        self.input_proj = nn.Linear(in_channels, hidden_channels) if in_channels != hidden_channels else None

        self.pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels)
        )

        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 4),
            nn.GELU(),
            nn.Linear(hidden_channels * 4, hidden_channels)
        )

    def forward(self, pos, features, batch):
        N = pos.shape[0]
        device = pos.device

        query = self.query_conv(features)
        key = self.key_conv(features)
        value = self.value_conv(features)

        pos_enc = self.pos_encoder(pos)

        query = query + pos_enc
        key = key + pos_enc


        radius = 1.0
        try:
            idx = ball_query(radius, self.k, pos, pos, mode="partial_dense",
                           batch_x=batch, batch_y=batch)
        except Exception as e:
            if N <= self.k:
                idx = torch.arange(N, device=device).unsqueeze(1).expand(-1, N)
            else:
                idx = torch.arange(N, device=device).unsqueeze(1).expand(-1, self.k)

        query_local = query[idx]
        key_local = key[idx]
        value_local = value[idx]

        attention_scores_local = torch.sum(query_local * key_local, dim=-1) / (self.hidden_channels ** 0.5)

        if batch is not None:
            batch_local = batch[idx]
            batch_self = batch.unsqueeze(1)
            batch_mask_local = (batch_local == batch_self).float()
            attention_scores_local = attention_scores_local * batch_mask_local + (1 - batch_mask_local) * (-1e9)

        attention_weights_local = F.softmax(attention_scores_local / self.temperature, dim=-1)

        attended_features_local = torch.sum(attention_weights_local.unsqueeze(-1) * value_local, dim=1)

        if self.input_proj is not None:
            residual = self.input_proj(features)
        else:
            residual = features
        output = self.norm1(residual + self.output_conv(attended_features_local))

        output = self.norm2(output + self.ffn(output))

        return output


class PositionalFeatureEnhancing(nn.Module):

    def __init__(self, out_channels, latent_dim=64, num_scales=3, gate_hidden=64, energy_alpha=1.0,
                 kernel_sizes=None, dilations=None):
        super(PositionalFeatureEnhancing, self).__init__()
        self.out_channels = out_channels
        self.latent_dim = latent_dim
        self.num_scales = num_scales
        self.energy_alpha = energy_alpha

        if kernel_sizes is None:
            kernel_sizes = [1, 3, 5]
        if dilations is None:
            dilations = [1, 1, 2]

        self.kernel_sizes = kernel_sizes
        self.dilations = dilations

        self.pos_encoder = nn.Sequential(
            nn.Linear(3, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

        self.multi_scale_convs = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim)
            for _ in range(num_scales)
        ])

        self.gate_network = nn.Sequential(
            nn.Linear(latent_dim * num_scales, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, num_scales),
            nn.Softmax(dim=-1)
        )

        self.output_proj = nn.Linear(latent_dim, out_channels)

        self.norm = nn.LayerNorm(out_channels)

    def compute_relative_pos_encoding(self, pos, batch):
        N = pos.shape[0]
        device = pos.device

        if batch is not None:
            num_batches = batch.max().item() + 1
            centers = torch.zeros(num_batches, 3, device=device)
            counts = torch.zeros(num_batches, device=device)

            centers.index_add_(0, batch, pos)
            counts.index_add_(0, batch, torch.ones(N, device=device))
            centers = centers / counts.unsqueeze(1).clamp(min=1)

            relative_pos = pos - centers[batch]
        else:
            center = pos.mean(dim=0, keepdim=True)
            relative_pos = pos - center

        pos_enc = self.pos_encoder(relative_pos)

        return pos_enc

    def forward(self, pos, batch, coords=None):
        pos_enc = self.compute_relative_pos_encoding(pos, batch)

        scale_features = []
        for i, conv in enumerate(self.multi_scale_convs):
            scale_feat = conv(pos_enc)
            scale_features.append(scale_feat)

        concat_features = torch.cat(scale_features, dim=-1)

        gate_weights = self.gate_network(concat_features)

        fused_features = torch.zeros(pos.shape[0], self.latent_dim, device=pos.device)
        for i, scale_feat in enumerate(scale_features):
            fused_features = fused_features + gate_weights[:, i:i+1] * scale_feat

        output = self.output_proj(fused_features)
        output = self.norm(output)

        return output
