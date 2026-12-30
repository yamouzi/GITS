from typing import List, Optional
from tqdm.auto import tqdm as tq
import itertools
import numpy as np
import math
import os
import re
import time
import torch
import torch.nn as nn
import random
from torch.nn import functional as F
from functools import partial

from torch_geometric.nn import fps, radius, knn, voxel_grid
from torch_geometric.nn.pool.consecutive import consecutive_cluster
from torch_geometric.nn.pool.pool import pool_pos, pool_batch
from torch_scatter import scatter_add, scatter_mean
from torch_geometric.data import Data, Batch
from torch_points3d.datasets.multiscale_data import MultiScaleData
from torch_points3d.utils.transform_utils import SamplingStrategy
from torch_points3d.utils.config import is_list
from torch_points3d.utils import is_iterable
from torch_points3d.utils.geometry import euler_angles_to_rotation_matrix


class Random3AxisRotation(object):

    def __init__(self, apply_rotation: bool = True, rot_x: float = None, rot_y: float = None, rot_z: float = None):
        self._apply_rotation = apply_rotation
        if apply_rotation:
            if (rot_x is None) and (rot_y is None) and (rot_z is None):
                raise Exception("At least one rot_ should be defined")

        self._rot_x = np.abs(rot_x) if rot_x else 0
        self._rot_y = np.abs(rot_y) if rot_y else 0
        self._rot_z = np.abs(rot_z) if rot_z else 0

        self._degree_angles = [self._rot_x, self._rot_y, self._rot_z]

    def generate_random_rotation_matrix(self):
        thetas = torch.zeros(3, dtype=torch.float)
        for axis_ind, deg_angle in enumerate(self._degree_angles):
            if deg_angle > 0:
                rand_deg_angle = random.random() * 2 * deg_angle - deg_angle
                rand_radian_angle = float(rand_deg_angle * np.pi) / 180.0
                thetas[axis_ind] = rand_radian_angle
        return euler_angles_to_rotation_matrix(thetas, random_order=True)

    def __call__(self, data):
        if self._apply_rotation:
            pos = data.pos.float()
            M = self.generate_random_rotation_matrix()
            data.pos = pos @ M.T
            if getattr(data, "norm", None) is not None:
                data.norm = data.norm.float() @ M.T
        return data

    def __repr__(self):
        return "{}(apply_rotation={}, rot_x={}, rot_y={}, rot_z={})".format(
            self.__class__.__name__, self._apply_rotation, self._rot_x, self._rot_y, self._rot_z
        )


class RandomTranslation(object):

    def __init__(self, delta_max: List = [1.0, 1.0, 1.0], delta_min: List = [-1.0, -1.0, -1.0]):
        self.delta_max = torch.tensor(delta_max)
        self.delta_min = torch.tensor(delta_min)

    def __call__(self, data):
        pos = data.pos
        trans = torch.rand(3) * (self.delta_max - self.delta_min) + self.delta_min
        data.pos = pos + trans
        return data

    def __repr__(self):
        return "{}(delta_min={}, delta_max={})".format(self.__class__.__name__, self.delta_min, self.delta_max)


class AddFeatsByKeys(object):

    def __init__(
        self,
        list_add_to_x: List[bool],
        feat_names: List[str],
        input_nc_feats: List[Optional[int]] = None,
        stricts: List[bool] = None,
        delete_feats: List[bool] = None,
    ):
        self._feat_names = feat_names
        self._list_add_to_x = list_add_to_x
        self._delete_feats = delete_feats
        if self._delete_feats:
            assert len(self._delete_feats) == len(self._feat_names)

        from torch_geometric.transforms import Compose

        num_names = len(feat_names)
        if num_names == 0:
            raise Exception("Expected to have at least one feat_names")

        assert len(list_add_to_x) == num_names

        if input_nc_feats:
            assert len(input_nc_feats) == num_names
        else:
            input_nc_feats = [None for _ in range(num_names)]

        if stricts:
            assert len(stricts) == num_names
        else:
            stricts = [True for _ in range(num_names)]

        transforms = [
            AddFeatByKey(add_to_x, feat_name, input_nc_feat=input_nc_feat, strict=strict)
            for add_to_x, feat_name, input_nc_feat, strict in zip(list_add_to_x, feat_names, input_nc_feats, stricts)
        ]

        self.transform = Compose(transforms)

    def __call__(self, data):
        data = self.transform(data)
        if self._delete_feats:
            for feat_name, delete_feat in zip(self._feat_names, self._delete_feats):
                if delete_feat:
                    delattr(data, feat_name)
        return data

    def __repr__(self):
        msg = ""
        for f, a in zip(self._feat_names, self._list_add_to_x):
            msg += "{}={}, ".format(f, a)
        return "{}({})".format(self.__class__.__name__, msg[:-2])


class AddFeatByKey(object):

    def __init__(self, add_to_x, feat_name, input_nc_feat=None, strict=True):
        self._add_to_x: bool = add_to_x
        self._feat_name: str = feat_name
        self._input_nc_feat = input_nc_feat
        self._strict: bool = strict

    def __call__(self, data: Data):
        if not self._add_to_x:
            return data

        feat = getattr(data, self._feat_name, None)
        if feat is None:
            if self._strict:
                raise Exception("Data should contain the attribute {}".format(self._feat_name))
            else:
                return data
        else:
            if self._input_nc_feat:
                feat_dim = 1 if feat.dim() == 1 else feat.shape[-1]
                if self._input_nc_feat != feat_dim and self._strict:
                    raise Exception("The shape of feat: {} doesn t match {}".format(feat.shape, self._input_nc_feat))

            x = getattr(data, "x", None)
            if x is None:
                if self._strict and data.pos.shape[0] != feat.shape[0]:
                    raise Exception("We expected to have an attribute x")
                if feat.dim() == 1:
                    feat = feat.unsqueeze(-1)
                data.x = feat
            else:
                if x.shape[0] == feat.shape[0]:
                    if x.dim() == 1:
                        x = x.unsqueeze(-1)
                    if feat.dim() == 1:
                        feat = feat.unsqueeze(-1)
                    data.x = torch.cat([x, feat], dim=-1)
                else:
                    raise Exception(
                        "The tensor x and {} can't be concatenated, x: {}, feat: {}".format(
                            self._feat_name, x.pos.shape[0], feat.pos.shape[0]
                        )
                    )
        return data

    def __repr__(self):
        return "{}(add_to_x: {}, feat_name: {}, strict: {})".format(
            self.__class__.__name__, self._add_to_x, self._feat_name, self._strict
        )


def compute_planarity(eigenvalues):
    return (eigenvalues[1] - eigenvalues[0]) / eigenvalues[2]


class NormalFeature(object):

    def __call__(self, data):
        if getattr(data, "norm", None) is None:
            raise NotImplementedError("TODO: Implement normal computation")

        norm = data.norm
        if data.x is None:
            data.x = norm
        else:
            data.x = torch.cat([data.x, norm], -1)
        return data


class PCACompute(object):

    def __call__(self, data):
        pos_centered = data.pos - data.pos.mean(axis=0)
        cov_matrix = pos_centered.T.mm(pos_centered) / len(pos_centered)
        eig, v = torch.symeig(cov_matrix, eigenvectors=True)
        data.eigenvalues = eig
        data.eigenvectors = v
        return data

    def __repr__(self):
        return "{}()".format(self.__class__.__name__)


class AddOnes(object):

    def __call__(self, data):
        num_nodes = data.pos.shape[0]
        data.ones = torch.ones((num_nodes, 1)).float()
        return data

    def __repr__(self):
        return "{}()".format(self.__class__.__name__)


class XYZFeature(object):

    def __init__(self, add_x=False, add_y=False, add_z=True):
        self._axis = []
        axis_names = ["x", "y", "z"]
        if add_x:
            self._axis.append(0)
        if add_y:
            self._axis.append(1)
        if add_z:
            self._axis.append(2)

        self._axis_names = [axis_names[idx_axis] for idx_axis in self._axis]

    def __call__(self, data):
        assert data.pos is not None
        for axis_name, id_axis in zip(self._axis_names, self._axis):
            f = data.pos[:, id_axis].clone()
            setattr(data, "pos_{}".format(axis_name), f)
        return data

    def __repr__(self):
        return "{}(axis={})".format(self.__class__.__name__, self._axis_names)


class XYZRelaFeature(object):

    def __init__(self, add_x=True, add_y=True, add_z=True):
        self._axis_rela = []
        axis_names = ["x_rela", "y_rela", "z_rela"]
        if add_x:
            self._axis_rela.append(0)
        if add_y:
            self._axis_rela.append(1)
        if add_z:
            self._axis_rela.append(2)

        self._axis_names_rela = [axis_names[idx_axis] for idx_axis in self._axis_rela]

    def __call__(self, data):
        assert data.pos is not None
        pos_centered = data.pos - data.pos.mean(axis=0)
        for axis_name, id_axis in zip(self._axis_names_rela, self._axis_rela):
            f = pos_centered[:, id_axis].clone()
            setattr(data, "pos_{}".format(axis_name), f)
        return data

    def __repr__(self):
        return "{}(axis={})".format(self.__class__.__name__, self._axis_names_rela)


class NormalizeGeoFeatures(object):
    def __init__(self, feat_key='geo_feats', mode='global', mix_prob=0.5, eps=1e-6,
                 global_mean=None, global_std=None, instance_labels_key='instance_labels', enabled=True):
        self._feat_key = feat_key
        self._mode = mode
        self._mix_prob = mix_prob
        self._eps = eps
        self._global_mean = global_mean
        self._global_std = global_std
        self._instance_labels_key = instance_labels_key
        self._enabled = enabled

    def _normalize_per_sample(self, geo_feats, batch=None, global_mean=None, global_std=None):
        def _zscore(f):
            if f.shape[0] < 2:
                return None
            std = f.std(dim=0)
            if not torch.all(std > self._eps):
                return None
            return (f - f.mean(dim=0)) / (std + self._eps)

        global_mean = global_mean.to(geo_feats.device) if global_mean is not None else None
        global_std = global_std.to(geo_feats.device) if global_std is not None else None

        def _fallback(f):
            if global_mean is not None and global_std is not None:
                return (f - global_mean) / (global_std + self._eps)
            return f

        if batch is None:
            out = _zscore(geo_feats)
            return out if out is not None else _fallback(geo_feats)

        batch = batch.to(geo_feats.device)
        normalized = geo_feats.clone()
        for sid in torch.unique(batch):
            mask = batch == sid
            out = _zscore(geo_feats[mask])
            normalized[mask] = out if out is not None else _fallback(geo_feats[mask])
        return normalized

    def _normalize_per_tree(self, geo_feats, instance_labels, global_mean, global_std):
        normalized = torch.zeros_like(geo_feats)
        unique_ids = torch.unique(instance_labels)

        for tree_id in unique_ids:
            mask = instance_labels == tree_id
            if tree_id == 0:
                normalized[mask] = (geo_feats[mask] - global_mean) / global_std
                continue

            if mask.sum() < 4:
                normalized[mask] = (geo_feats[mask] - global_mean) / global_std
                continue

            tree_feats = geo_feats[mask]
            mean = tree_feats.mean(dim=0)
            std = tree_feats.std(dim=0) + self._eps
            normalized[mask] = (tree_feats - mean) / std

        return normalized

    def __call__(self, data):
        if not self._enabled:
            return data

        geo_feats = getattr(data, self._feat_key, None)
        if geo_feats is None or geo_feats.numel() == 0:
            return data

        global_mean = self._global_mean
        global_std = self._global_std
        if global_mean is None and hasattr(data, 'geo_mean'):
            global_mean = data.geo_mean
        if global_std is None and hasattr(data, 'geo_std'):
            global_std = data.geo_std

        if self._mode == 'global':
            if global_mean is None or global_std is None:
                raise ValueError("NormalizeGeoFeatures: 数据缺少 geo_mean/geo_std，请确保数据经过 preprocess_tree_data.py 预处理")
            geo_feats = (geo_feats - global_mean) / global_std

        elif self._mode == 'per_tree':
            instance_labels = getattr(data, self._instance_labels_key, None)
            if instance_labels is None:
                raise ValueError("NormalizeGeoFeatures: per_tree 模式需要 instance_labels")
            if global_mean is None or global_std is None:
                raise ValueError("NormalizeGeoFeatures: 数据缺少 geo_mean/geo_std，请确保数据经过 preprocess_tree_data.py 预处理")
            geo_feats = self._normalize_per_tree(geo_feats, instance_labels, global_mean, global_std)

        elif self._mode == 'per_sample':
            batch = getattr(data, 'batch', None)
            geo_feats = self._normalize_per_sample(
                geo_feats, batch=batch, global_mean=global_mean, global_std=global_std
            )

        elif self._mode == 'mixed':
            if global_mean is None or global_std is None:
                raise ValueError("NormalizeGeoFeatures: 数据缺少 geo_mean/geo_std，请确保数据经过 preprocess_tree_data.py 预处理")
            if torch.rand(1).item() < self._mix_prob:
                geo_feats = (geo_feats - global_mean) / global_std
            else:
                instance_labels = getattr(data, self._instance_labels_key, None)
                if instance_labels is None:
                    raise ValueError("NormalizeGeoFeatures: per_tree 模式需要 instance_labels")
                geo_feats = self._normalize_per_tree(geo_feats, instance_labels, global_mean, global_std)

        setattr(data, self._feat_key, geo_feats)
        return data

    def __repr__(self):
        return "{}(mode={}, mix_prob={})".format(self.__class__.__name__, self._mode, self._mix_prob)


class AddGeoFeatsToX(object):
    def __init__(self, geo_feat_key='geo_feats', num_geo_feats=3, enabled=True,
                 set_legacy_fields=True):
        self._geo_feat_key = geo_feat_key
        self._num_geo_feats = num_geo_feats
        self._enabled = enabled
        self._set_legacy_fields = set_legacy_fields

    def __call__(self, data):
        geo_feats = getattr(data, self._geo_feat_key, None)
        if geo_feats is None:
            if hasattr(data, 'pos'):
                geo_feats = torch.zeros((data.pos.size(0), self._num_geo_feats), dtype=torch.float32)
            else:
                return data

        if self._set_legacy_fields:
            data.f1 = geo_feats[:, 0]
            data.f2 = geo_feats[:, 1]
            data.f3 = geo_feats[:, 2]
            if geo_feats.shape[1] >= 4:
                data.f4 = geo_feats[:, 3]

        if self._enabled:
            if hasattr(data, 'x') and data.x is not None:
                data.x = torch.cat([data.x, geo_feats], dim=1)
            else:
                data.x = geo_feats

        return data

    def __repr__(self):
        return "{}(num_geo_feats={}, enabled={})".format(
            self.__class__.__name__, self._num_geo_feats, self._enabled)


class LearnableGeoGating(nn.Module):
    def __init__(self, in_channels=3, init_value=0.0, freeze_gate=False):
        super().__init__()
        self.gate_weights = nn.Parameter(torch.ones(in_channels) * init_value)
        self.freeze_gate = freeze_gate
        self.in_channels = in_channels

    def forward(self, geo_feats):
        gate = torch.sigmoid(self.gate_weights.to(geo_feats.device))

        gated_feats = geo_feats * gate.unsqueeze(0)

        return gated_feats

    def get_gate_weights(self):
        return torch.sigmoid(self.gate_weights).detach().cpu().numpy()

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, weights={self.gate_weights.data}, freeze={self.freeze_gate})"


class AttentionGeoGating(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=8, freeze_gate=False):
        super().__init__()
        self.in_channels = in_channels
        self.freeze_gate = freeze_gate

        self.attention = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_channels),
            nn.Sigmoid()
        )

    def forward(self, geo_feats):
        self = self.to(geo_feats.device)

        global_avg = geo_feats.mean(dim=0)

        if self.freeze_gate:
            with torch.no_grad():
                attention_weights = self.attention(global_avg)
        else:
            attention_weights = self.attention(global_avg)

        gated_feats = geo_feats * attention_weights.unsqueeze(0)

        return gated_feats

    def get_gate_weights(self):
        return self.attention[2].weight.detach().cpu().numpy() if hasattr(self, 'attention') else None

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, freeze={self.freeze_gate})"


class GeoFeatureGatingTransform(object):
    def __init__(self, mode='learnable', feat_key='geo_feats', freeze_gate=False,
                 hidden_dim=8, init_value=0.0):
        self.mode = mode
        self.feat_key = feat_key
        self.freeze_gate = freeze_gate
        self.hidden_dim = hidden_dim
        self.init_value = init_value

        self.gating_module = None

    def _create_gating_module(self, in_channels):
        if self.mode == 'learnable':
            self.gating_module = LearnableGeoGating(
                in_channels=in_channels,
                init_value=self.init_value,
                freeze_gate=self.freeze_gate
            )
        elif self.mode == 'attention':
            self.gating_module = AttentionGeoGating(
                in_channels=in_channels,
                hidden_dim=self.hidden_dim,
                freeze_gate=self.freeze_gate
            )
        else:
            raise ValueError(f"Unknown gating mode: {self.mode}, use 'learnable' or 'attention'")

    def __call__(self, data):
        geo_feats = getattr(data, self.feat_key, None)
        if geo_feats is None or geo_feats.numel() == 0:
            return data

        if self.gating_module is None:
            in_channels = geo_feats.shape[1] if geo_feats.dim() > 1 else 4
            self._create_gating_module(in_channels)

        gated_feats = self.gating_module(geo_feats)

        setattr(data, self.feat_key, gated_feats)

        if hasattr(data, 'x') and data.x is not None:
            if data.x.shape[1] >= 4:
                data.x[:, -4:] = gated_feats

        return data

    def get_gate_weights(self):
        if self.gating_module is not None:
            return self.gating_module.get_gate_weights()
        return None

    def __repr__(self):
        return f"{self.__class__.__name__}(mode={self.mode}, freeze_gate={self.freeze_gate})"


class RandomPointDropout(object):
    def __init__(self, dropout_ratio=0.1, dropout_apply_prob=0.5):
        self.dropout_ratio = dropout_ratio
        self.dropout_apply_prob = dropout_apply_prob

    def __call__(self, data):
        if random.random() > self.dropout_apply_prob:
            return data

        pos = getattr(data, 'pos', None)
        if pos is None:
            return data

        num_points = pos.shape[0]
        if num_points <= 1:
            return data

        num_keep = max(1, int(num_points * (1 - self.dropout_ratio)))

        keep_indices = torch.randperm(num_points)[:num_keep]
        keep_indices = torch.sort(keep_indices)[0]

        for attr in ['pos', 'x', 'y', 'category', 'instance_labels',
                     'vote_label', 'center', 'original_pos_id']:
            if hasattr(data, attr):
                val = getattr(data, attr)
                if val is not None and hasattr(val, '__getitem__'):
                    try:
                        setattr(data, attr, val[keep_indices])
                    except:
                        pass

        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(dropout_ratio={self.dropout_ratio}, dropout_apply_prob={self.dropout_apply_prob})"


class ComputeGeoFeatures(object):

    def __init__(self, k=16, enabled=True, num_feats=3, use_gpu=True):
        self._k = k
        self._enabled = enabled
        self._num_feats = num_feats
        self._use_gpu = use_gpu

    def __call__(self, data):
        if not self._enabled:
            return data

        if hasattr(data, 'geo_feats') and data.geo_feats is not None and data.geo_feats.numel() > 0:
            return data

        pos = getattr(data, 'pos', None)
        if pos is None:
            return data

        import time
        start_time = time.time()
        print(f"[ComputeGeoFeatures] Computing geo_feats for {pos.shape[0]} points (GPU={self._use_gpu})")

        geo_feats = self._compute_geometry_features_gpu(pos)
        data.geo_feats = geo_feats

        elapsed = time.time() - start_time
        print(f"[ComputeGeoFeatures] Done in {elapsed:.2f}s, geo_feats shape: {geo_feats.shape}")

        return data

    def _compute_geometry_features_gpu(self, pos, device='cuda'):
        from torch_geometric.nn import knn_graph
        import open3d as o3d

        if isinstance(pos, np.ndarray):
            pos_tensor = torch.from_numpy(pos).float()
            pos_np = pos
        else:
            pos_tensor = pos.float()
            pos_np = pos_tensor.cpu().numpy()

        N = pos_tensor.shape[0]
        k = min(self._k, N - 1)
        eps = 1e-6

        actual_device = device if (self._use_gpu and torch.cuda.is_available()) else 'cpu'

        if actual_device == 'cuda':
            pos_tensor = pos_tensor.to(device)
            edge_index = knn_graph(pos_tensor, k=k, flow='source_to_target')
            src, dst = edge_index[0], edge_index[1]
            dists = torch.norm(pos_tensor[src] - pos_tensor[dst], dim=1)

            avg_knn_dist = torch.zeros(N, device=device)
            avg_knn_dist.scatter_add_(0, dst, dists)
            counts = torch.zeros(N, device=device).scatter_add_(0, dst, torch.ones_like(dists, dtype=torch.float))
            avg_knn_dist = avg_knn_dist / counts.clamp(min=1)
            density = 1.0 / (avg_knn_dist + eps)

            src_np = src.cpu().numpy().astype(np.int64)
            dst_np = dst.cpu().numpy().astype(np.int64)
            density_np = density.cpu().numpy()
        else:
            from sklearn.neighbors import NearestNeighbors
            nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(pos_np)
            distances, indices = nbrs.kneighbors(pos_np)
            density_np = 1.0 / (distances[:, 1:].mean(axis=1) + eps)
            src_np = indices[:, 1:].flatten()
            dst_np = np.repeat(np.arange(N), k)
            src_np = indices[:, 1:].flatten()
            dst_np = np.repeat(np.arange(N), k)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pos_np)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=k))
        normals_np = np.asarray(pcd.normals)
        normal_h = np.sqrt(normals_np[:, 0]**2 + normals_np[:, 1]**2)

        local_curv = np.zeros(N, dtype=np.float32)
        local_z = np.zeros(N, dtype=np.float32)

        for i in range(N):
            mask = dst_np == i
            nei = src_np[mask]
            if len(nei) > 0:
                local_curv[i] = np.linalg.norm(normals_np[nei] - normals_np[i], axis=1).mean()
                local_z[i] = np.std(pos_np[nei, 2])

        from sklearn.neighbors import NearestNeighbors
        k2 = min(32, N - 1)
        nn32 = NearestNeighbors(n_neighbors=k2 + 1, algorithm='ball_tree').fit(pos_np)
        _, idx32 = nn32.kneighbors(pos_np)
        zstd32 = pos_np[idx32[:, 1:], 2].std(axis=1).astype(np.float32)

        f1 = density_np / (local_z + eps)
        f2 = zstd32
        f3 = normal_h * local_z / (local_curv + eps)

        geo_feats = np.zeros((N, self._num_feats), dtype=np.float32)
        geo_feats[:, 0] = f1
        geo_feats[:, 1] = f2
        geo_feats[:, 2] = f3

        return torch.from_numpy(geo_feats).to(pos.device)

    def __repr__(self):
        return f"{self.__class__.__name__}(k={self._k}, enabled={self._enabled}, num_feats={self._num_feats}, use_gpu={self._use_gpu})"


def _pca3x3(cov):
    c00, c01, c02 = cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2]
    c11, c12, c22 = cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]

    q = (c00 + c11 + c22) / 3.0
    d00, d11, d22 = c00 - q, c11 - q, c22 - q
    p = torch.sqrt(((d00 * d00 + d11 * d11 + d22 * d22
                     + 2.0 * (c01 * c01 + c02 * c02 + c12 * c12)) / 6.0
                    ).clamp(min=0.0))

    safe_p = p.clamp(min=1e-30)
    b00, b01, b02 = d00 / safe_p, c01 / safe_p, c02 / safe_p
    b11, b12, b22 = d11 / safe_p, c12 / safe_p, d22 / safe_p
    det_b = (b00 * (b11 * b22 - b12 * b12)
             - b01 * (b01 * b22 - b12 * b02)
             + b02 * (b01 * b12 - b11 * b02))
    r = (det_b / 2.0).clamp(-1.0, 1.0)

    phi = torch.acos(r) / 3.0
    l1 = q + 2.0 * p * torch.cos(phi)
    l3 = q + 2.0 * p * torch.cos(phi + 2.0 * math.pi / 3.0)
    l2 = 3.0 * q - l1 - l3
    eigvals = torch.stack([l3, l2, l1], dim=1)

    eye = torch.eye(3, dtype=cov.dtype, device=cov.device)
    M = cov - l3.view(-1, 1, 1) * eye
    r0, r1, r2 = M[:, 0, :], M[:, 1, :], M[:, 2, :]
    cand = torch.stack([torch.cross(r0, r1, dim=1),
                        torch.cross(r0, r2, dim=1),
                        torch.cross(r1, r2, dim=1)], dim=1)
    pick = cand.norm(dim=2).argmax(dim=1)
    normal = cand[torch.arange(cov.shape[0], device=cov.device), pick]
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-30)
    return eigvals, normal


class ComputePCAFeatures(object):

    FEATURE_NAMES = ("linearity", "planarity", "scattering", "verticality", "sphericity")

    def __init__(self, k=16, feat_key='pca_feats', normalize='sample',
                 eps=1e-8, use_gpu=True, enabled=True, verbose=True):
        self._k = k
        self._feat_key = feat_key
        self._normalize = normalize
        self._eps = eps
        self._use_gpu = use_gpu
        self._enabled = enabled
        self._verbose = verbose
        self._device = None
        self._pid = None
        self._call_count = 0

    def __call__(self, data):
        if not self._enabled:
            return data

        if getattr(data, self._feat_key, None) is not None:
            return data

        pos = getattr(data, 'pos', None)
        if pos is None or pos.shape[0] < 4:
            return data

        self._call_count += 1
        t0 = time.time()
        feats = self._compute(pos)
        if self._verbose and (self._call_count <= 3 or self._call_count % 100 == 0):
            print("[ComputePCAFeatures] pid={} device={} N={} 耗时={:.0f}ms  第{}次".format(
                os.getpid(), self._pick_device(), pos.shape[0],
                (time.time() - t0) * 1000.0, self._call_count), flush=True)

        setattr(data, self._feat_key, feats)
        return data

    def _pick_device(self):
        pid = os.getpid()
        if self._device is None or self._pid != pid:
            self._pid = pid
            self._device = 'cpu'
            reason = "use_gpu=False"
            if self._use_gpu:
                if not torch.cuda.is_available():
                    reason = "CUDA 不可用"
                else:
                    try:
                        torch.zeros(1, device='cuda')
                        self._device = 'cuda'
                        reason = "探测成功"
                    except Exception as e:
                        reason = "{}: {} → 回退 CPU".format(type(e).__name__, str(e)[:70])
            if self._verbose:
                print("[ComputePCAFeatures] 设备={} ({})  pid={}".format(
                    self._device, reason, pid), flush=True)
        return self._device

    def _compute(self, pos):
        from torch_geometric.nn import knn_graph

        num_feats = len(self.FEATURE_NAMES)
        N = pos.shape[0]
        k = min(self._k, N - 1)
        if k < 4:
            return torch.zeros((N, num_feats), dtype=torch.float32)

        device = self._pick_device()
        pos_t = pos.float().to(device)

        edge_index = knn_graph(pos_t, k=k, flow='source_to_target')
        src, dst = edge_index[0], edge_index[1]

        counts = torch.bincount(dst, minlength=N)
        if int(counts.min()) != k:
            return torch.zeros((N, num_feats), dtype=torch.float32)

        _, perm = torch.sort(dst)
        neigh = pos_t[src[perm]].view(N, k, 3).double()

        centered = neigh - neigh.mean(dim=1, keepdim=True)
        cov = centered.transpose(1, 2) @ centered / float(k)

        eigvals, normal = _pca3x3(cov)
        l3 = eigvals[:, 0].clamp(min=0.0)
        l2 = eigvals[:, 1].clamp(min=0.0)
        l1 = eigvals[:, 2].clamp(min=0.0)

        eps = self._eps

        feats = torch.stack([
            (l1 - l2) / (l1 + eps),
            (l2 - l3) / (l1 + eps),
            l3 / (l1 + eps),
            1.0 - normal[:, 2].abs(),
            l3 / (l1 + l2 + l3 + eps),
        ], dim=1)

        if self._normalize == 'sample':
            mean = feats.mean(dim=0, keepdim=True)
            std = feats.std(dim=0, keepdim=True).clamp(min=eps)
            feats = (feats - mean) / std
        elif self._normalize != 'none':
            raise ValueError(
                "ComputePCAFeatures: 未知的 normalize 模式 '{}'（可选 'sample' / 'none'）"
                .format(self._normalize))

        return feats.detach().cpu().float()

    def __repr__(self):
        return ("{}(k={}, feat_key='{}', normalize='{}', enabled={})"
                .format(self.__class__.__name__, self._k, self._feat_key,
                        self._normalize, self._enabled))
