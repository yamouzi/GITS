import torch
import torch.nn as nn
from torch_geometric.nn import knn_graph
from torch_scatter import scatter_sum, scatter_max


class LocalGeometryEncoder(nn.Module):

    EDGE_DIM = 5

    def __init__(self, k=16, hidden_dim=16, eps=1e-6):
        super(LocalGeometryEncoder, self).__init__()
        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)

        self.mlp = nn.Sequential(
            nn.Linear(2 * self.EDGE_DIM, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def _edge_features(self, pos, src, dst, num_points):
        rel = pos[src] - pos[dst]
        dist = torch.sqrt((rel * rel).sum(dim=-1) + 1e-12)
        dist = dist.clamp_min(self.eps)

        deg = torch.bincount(dst, minlength=num_points)
        deg_f = deg.clamp_min(1).to(pos.dtype)
        mean_dist = scatter_sum(dist, dst, dim=0, dim_size=num_points) / deg_f
        inv_scale = 1.0 / mean_dist.clamp_min(self.eps)

        inv_edge = inv_scale[dst]
        rel_n = rel * inv_edge.unsqueeze(-1)
        dist_n = dist * inv_edge
        horiz_n = torch.sqrt(rel_n[:, 0] ** 2 + rel_n[:, 1] ** 2 + 1e-12)
        z_n = rel_n[:, 2]
        abs_z_n = z_n.abs()
        horiz_frac = (horiz_n * horiz_n) / (dist_n * dist_n + 1e-12)

        edge_feat = torch.stack(
            [dist_n, horiz_n, z_n, abs_z_n, horiz_frac], dim=-1
        )
        return edge_feat, deg, deg_f

    def forward(self, pos, batch=None):
        if pos is None:
            raise ValueError("LocalGeometryEncoder: pos 不能为空")
        if not torch.is_floating_point(pos):
            pos = pos.float()
        num_points = pos.shape[0]
        if batch is None:
            batch = torch.zeros(num_points, dtype=torch.long, device=pos.device)
        else:
            batch = batch.to(device=pos.device, dtype=torch.long)

        if num_points < 2 or self.k < 1:
            return pos.new_zeros((num_points, self.hidden_dim))

        k_eff = min(self.k, num_points - 1)
        edge_index = knn_graph(pos, k=k_eff, batch=batch, flow="source_to_target")
        src, dst = edge_index[0], edge_index[1]
        if src.numel() == 0:
            return pos.new_zeros((num_points, self.hidden_dim))

        edge_feat, deg, deg_f = self._edge_features(pos, src, dst, num_points)

        mean_pool = scatter_sum(edge_feat, dst, dim=0, dim_size=num_points) / deg_f.unsqueeze(-1)
        max_pool, _ = scatter_max(edge_feat, dst, dim=0, dim_size=num_points)
        valid = (deg > 0).unsqueeze(-1)
        max_pool = torch.where(valid, max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.mlp(pooled)


class GeometryConditionedModulation(nn.Module):

    def __init__(self, channels, k=16, hidden_dim=16, zero_init=True, eps=1e-6):
        super(GeometryConditionedModulation, self).__init__()
        self.channels = int(channels)
        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.zero_init = bool(zero_init)

        self.geometry_encoder = LocalGeometryEncoder(k=k, hidden_dim=hidden_dim, eps=eps)
        self.film = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * self.channels),
        )
        if self.zero_init:
            last = self.film[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, pos, features, batch=None):
        if features.shape[-1] != self.channels:
            raise RuntimeError(
                "GeometryConditionedModulation: 输入特征通道 {} != 配置通道 {}".format(
                    features.shape[-1], self.channels
                )
            )
        g = self.geometry_encoder(pos, batch)
        gamma, beta = self.film(g).chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta

    def apply_to_sparse(self, sparse_tensor):
        import MinkowskiEngine as ME

        coords = sparse_tensor.C
        pos = coords[:, 1:].to(dtype=sparse_tensor.F.dtype)
        batch = coords[:, 0].long()
        new_F = self.forward(pos, sparse_tensor.F, batch)
        return ME.SparseTensor(
            new_F,
            coordinate_map_key=sparse_tensor.coordinate_map_key,
            coordinate_manager=sparse_tensor.coordinate_manager,
        )

    def extra_repr(self):
        return "channels={}, k={}, hidden_dim={}, zero_init={}".format(
            self.channels, self.k, self.hidden_dim, self.zero_init
        )
