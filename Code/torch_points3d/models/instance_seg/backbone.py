import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import os
import math
import logging
from torch_points_kernels import region_grow
from torch_geometric.nn import knn_graph, knn_interpolate
from torch_geometric.data import Data
from torch_scatter import scatter
import random
import numpy as np
from scipy.stats import gaussian_kde
from skimage.feature import peak_local_max

log = logging.getLogger(__name__)


from torch_points3d.datasets.instance_seg import IGNORE_LABEL
from torch_points3d.models.base_model import BaseModel
from torch_points3d.applications.minkowski import Minkowski
from torch_points3d.core.common_modules import Seq, MLP, FastBatchNorm1d
from torch_points3d.core.losses import offset_loss, offset_loss_absolute, instance_iou_loss, mask_loss, instance_ious, discriminative_loss, supervised_contrastive_loss, connectivity_loss, wood_separation_loss, FocalLoss
from torch_points3d.core.data_transform import GridSampling3D
from .structure_3heads import PanopticLabels, PanopticResults
from torch_points3d.utils import hdbscan_cluster, meanshift_cluster
from torch_points3d.utils import is_list
from torch_points3d.utils import hdbscan_cluster
from torch_points3d.modules.test1 import GlobalFeatureLearning, PositionalFeatureEnhancing
from torch_points3d.core.data_transform.features import LearnableGeoGating, AttentionGeoGating
from .seed_mask_head import (
    SeedMaskHead,
    sample_seeds_for_training,
    sample_inference_seeds,
    seed_mask_loss,
    iterative_nms_split,
    isa_sample,
)


class ScaleHead(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=32):
        super().__init__()
        self.local_mlp = MLP([in_dim, hidden_dim], bias=False)

        self.global_mlp = MLP([hidden_dim, hidden_dim], bias=False)

        self.fusion = MLP([hidden_dim * 2, hidden_dim], bias=False)

        self.output = torch.nn.Linear(hidden_dim, 1)

        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, x, batch=None, instance_labels=None):
        N = x.shape[0]

        local_feat = self.local_mlp(x)

        if batch is not None and instance_labels is not None:
            max_instance = instance_labels.max().item() + 1 if instance_labels.max() > 0 else 1
            instance_idx = batch * max_instance + instance_labels
            instance_idx = instance_idx.long()

            from torch_scatter import scatter_max
            global_feat, _ = scatter_max(local_feat, instance_idx, dim=0)

            global_feat_per_point = global_feat[instance_idx]
        else:
            global_feat_per_point = local_feat.mean(dim=0, keepdim=True).expand(N, -1)

        if os.environ.get("GITS_SCALE_LOCAL_ONLY", "0") == "1":
            global_feat_per_point = torch.zeros_like(local_feat)

        fused = torch.cat([local_feat, global_feat_per_point], dim=-1)
        fused = self.fusion(fused)

        log_scale = self.output(fused).squeeze(-1)

        log_scale = torch.clamp(log_scale, min=-1.0, max=3.0)

        return log_scale


class OffsetResidualBlock(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=None, use_bn=True, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or in_dim

        self.layer1 = MLP([in_dim, hidden_dim], bias=False)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim) if use_bn else None
        self.relu = torch.nn.ReLU()

        self.layer2 = MLP([hidden_dim, in_dim], bias=False)
        self.bn2 = torch.nn.BatchNorm1d(in_dim) if use_bn else None

        self.dropout = torch.nn.Dropout(p=dropout) if dropout > 0 else None

        self.layer3 = torch.nn.Linear(in_dim, 3)

        torch.nn.init.zeros_(self.layer3.weight)
        torch.nn.init.zeros_(self.layer3.bias)

    def forward(self, x):
        h = self.layer1(x)
        if self.bn1 is not None:
            h = self.bn1(h)
        h = self.relu(h)

        h = self.layer2(h)
        if self.bn2 is not None:
            h = self.bn2(h)

        h = h + x

        if self.dropout is not None:
            h = self.dropout(h)

        return self.layer3(h)


def compute_local_pca_geometry(pos, batch, k=16, max_samples=500):
    import torch
    from torch_geometric.nn import knn_graph

    N = pos.shape[0]
    device = pos.device
    linearity = torch.zeros(N, device=device)
    planarity = torch.zeros(N, device=device)
    sphericity = torch.zeros(N, device=device)

    unique_batches = torch.unique(batch)
    for b in unique_batches:
        batch_mask = batch == b
        batch_pos = pos[batch_mask]
        batch_indices = torch.where(batch_mask)[0]
        n_points = batch_pos.shape[0]

        if n_points < k + 1:
            continue

        if n_points > max_samples:
            sample_idx = torch.randperm(n_points)[:max_samples]
            sample_indices = batch_indices[sample_idx]
            sample_pos = batch_pos[sample_idx]
        else:
            sample_indices = batch_indices
            sample_pos = batch_pos

        edge_index = knn_graph(sample_pos, k=k, flow='target_to_source')

        if edge_index.shape[1] == 0:
            continue

        for i_local in range(sample_pos.shape[0]):
            center_idx = sample_indices[i_local].item()
            neighbor_mask = edge_index[1] == i_local
            neighbor_src = edge_index[0][neighbor_mask]

            if neighbor_src.shape[0] < 3:
                continue

            neighbors = sample_pos[neighbor_src]
            if neighbors.shape[0] < 3:
                continue

            center = sample_pos[i_local]
            neighbors_centered = neighbors - center

            cov = (neighbors_centered.T @ neighbors_centered / neighbors_centered.shape[0]).cpu()
            try:
                eig = torch.linalg.eigvalsh(cov)
                eig = eig.clamp(min=1e-10)

                l1, l2, l3 = eig[0].item(), eig[1].item(), eig[2].item()
                linear = (l2 - l1) / (l3 + 1e-10)
                planar = (l3 - l2) / (l3 + 1e-10)
                sphere = l1 / (l3 + 1e-10)

                linearity[center_idx] = linear
                planarity[center_idx] = planar
                sphericity[center_idx] = sphere
            except:
                pass

    return linearity, planarity, sphericity


class Backbone(BaseModel):

    __REQUIRED_DATA__ = [
        "pos",
    ]

    __REQUIRED_LABELS__ = ["y", "instance_labels"]

    def __init__(self, option, model_type, dataset, modules):
        super(Backbone, self).__init__(option)

        self._supports_mixed = True

        backbone_options = option.get("backbone", {"architecture": "unet"})
        backbone_type = option.get("backbone_type", "minkowski")

        if backbone_type == "ptv3":
            from torch_points3d.applications.ptv3 import PTv3
            ptv3_config = backbone_options.get("config", {})
            self.Backbone = PTv3(
                in_channels=dataset.feature_dimension,
                output_nc=ptv3_config.get("output_nc", 256),
                grid_size=ptv3_config.get("grid_size", 0.2),
                enable_flash=ptv3_config.get("enable_flash", False),
                enable_rpe=ptv3_config.get("enable_rpe", False),
                shuffle_orders=ptv3_config.get("shuffle_orders", False),
                stride=ptv3_config.get("stride", (2, 2, 2, 2)),
                enc_depths=ptv3_config.get("enc_depths", (2, 2, 2, 6, 2)),
                enc_channels=ptv3_config.get("enc_channels", (32, 64, 128, 256, 512)),
                enc_num_head=ptv3_config.get("enc_num_head", (2, 4, 8, 16, 32)),
                enc_patch_size_override=ptv3_config.get("enc_patch_size"),
                dec_depths=ptv3_config.get("dec_depths", (2, 2, 2, 2)),
                dec_channels=ptv3_config.get("dec_channels", (64, 64, 128, 256)),
                dec_num_head=ptv3_config.get("dec_num_head", (4, 4, 8, 16)),
                dec_patch_size_override=ptv3_config.get("dec_patch_size"),
                drop_path=ptv3_config.get("drop_path", 0.1),
                order=ptv3_config.get("order", ("z", "z-trans")),
            )
            log.info("[Backbone] 使用 PTv3 主干网，输出通道=%d", self.Backbone.output_nc)
        else:
            self.Backbone = Minkowski(
                backbone_options.get("architecture", "unet"),
                input_nc=dataset.feature_dimension,
                num_layers=4,
                config=backbone_options.get("config", {}),
            )

        self._scorer_type = option.get("scorer_type", None)

        cluster_voxel_size = False
        if cluster_voxel_size:
            self._voxelizer = GridSampling3D(cluster_voxel_size, quantize_coords=True, mode="mean", return_inverse=True)
        else:
            self._voxelizer = None

        self.ScorerUnet = Minkowski("unet", input_nc=self.Backbone.output_nc, num_layers=4, config=option.scorer_unet)
        self.ScorerEncoder = Minkowski(
            "encoder", input_nc=self.Backbone.output_nc, num_layers=4, config=option.scorer_encoder
        )
        self.ScorerMLP = MLP([self.Backbone.output_nc, self.Backbone.output_nc, self.ScorerUnet.output_nc])
        self.ScorerHead = Seq().append(torch.nn.Linear(self.ScorerUnet.output_nc, 1)).append(torch.nn.Sigmoid())

        self.score_memory = None
        memory_opt = option.get("scorer_memory", None)
        if memory_opt and memory_opt.get("enabled", False):
            self.score_memory = MemoryEnhancedScorer(
                feature_dim=self.ScorerUnet.output_nc,
                memory_size=memory_opt.get("size", 128),
                temperature=memory_opt.get("temperature", 0.07),
                dropout=memory_opt.get("dropout", 0.1),
            )

        self.mask_supervise = option.get("mask_supervise", False)
        if self.mask_supervise:
            self.MaskScore = (
                Seq()
                .append(torch.nn.Linear(self.ScorerUnet.output_nc, self.ScorerUnet.output_nc))
                .append(torch.nn.ReLU())
                .append(torch.nn.Linear(self.ScorerUnet.output_nc, 1))
            )

        self.use_score_net = option.get("use_score_net", True)
        self.use_mask_filter_score_feature = option.get("use_mask_filter_score_feature", False)
        self.mask_filter_score_feature_thre = option.get("mask_filter_score_feature_thre", 0.5)

        self.cal_iou_based_on_mask = option.get("cal_iou_based_on_mask", False)

        self.feature_start_epoch = option.get("feature_start_epoch", 40)

        self.prepare_epoch = option.get("prepare_epoch", self.feature_start_epoch)
        self.branch_connect_start_epoch = option.get("branch_connect_start_epoch", self.feature_start_epoch)
        self.use_mask_filter_score_feature_start_epoch = option.get("use_mask_filter_score_feature_start_epoch", self.feature_start_epoch)
        self.cal_iou_based_on_mask_start_epoch = option.get("cal_iou_based_on_mask_start_epoch", self.feature_start_epoch)

        log.info("  - feature_start_epoch (统一控制) = %s", self.feature_start_epoch)
        log.info("  - prepare_epoch = %s", self.prepare_epoch)
        log.info("  - branch_connect_start_epoch = %s", self.branch_connect_start_epoch)
        log.info("  - use_mask_filter_score_feature_start_epoch = %s", self.use_mask_filter_score_feature_start_epoch)
        log.info("  - cal_iou_based_on_mask_start_epoch = %s", self.cal_iou_based_on_mask_start_epoch)

        self.use_geo_features = option.get("use_geo_features", True)
        geo_dim = 3 if self.use_geo_features else 0

        self.inject_z_to_semantic = option.get("inject_z_to_semantic", True)
        z_dim = 1 if self.inject_z_to_semantic else 0

        if self.use_geo_features:
            log.info("[Backbone] 使用几何特征 (input.x含f1~f3 + 分割头单独注入)")
        else:
            log.info("[Backbone] 不使用几何特征")

        offset_input_nc = self.Backbone.output_nc
        offset_dropout = option.get("offset_dropout", 0.0)
        self.use_offset_residual = option.get("use_offset_residual", True)
        self.offset_use_geo = option.get("offset_use_geo", False)

        if self.offset_use_geo and self.use_geo_features:
            offset_input_nc_actual = offset_input_nc + geo_dim
            log.info("[Backbone] Offset头使用几何特征，输入维度: %d", offset_input_nc_actual)
        else:
            offset_input_nc_actual = offset_input_nc

        if self.use_offset_residual:
            use_offset_bn = option.get("use_offset_bn", True)
            self.Offset = OffsetResidualBlock(
                offset_input_nc_actual,
                hidden_dim=offset_input_nc_actual,
                use_bn=use_offset_bn,
                dropout=offset_dropout
            )
            log.info("[Backbone] Offset头使用残差块结构，BN=%s，Dropout=%.2f", use_offset_bn, offset_dropout)
        else:
            self.Offset = Seq().append(MLP([offset_input_nc_actual, offset_input_nc_actual], bias=False))
            if offset_dropout > 0:
                self.Offset.append(torch.nn.Dropout(p=offset_dropout))
            self.Offset.append(torch.nn.Linear(offset_input_nc_actual, 3))
            if offset_dropout > 0:
                log.info("[Backbone] Offset头使用简单MLP，Dropout: %.2f", offset_dropout)

        use_dual_offset_head_cfg = option.get("use_dual_offset_head", False)
        use_dual_center_cfg = option.get("use_dual_center", False)

        if use_dual_offset_head_cfg and not use_dual_center_cfg:
            log.warning("[Backbone] use_dual_offset_head=True 但 use_dual_center=False，将自动禁用双Offset头")
            self.use_dual_offset_head = False
        else:
            self.use_dual_offset_head = use_dual_offset_head_cfg and use_dual_center_cfg

        self.use_dual_embed_head = option.get("use_dual_embed_head", False)

        if self.use_dual_offset_head:
            if self.use_offset_residual:
                self.WoodOffset = OffsetResidualBlock(
                    offset_input_nc_actual,
                    hidden_dim=offset_input_nc_actual,
                    use_bn=use_offset_bn,
                    dropout=offset_dropout
                )
                self.LeafOffset = OffsetResidualBlock(
                    offset_input_nc_actual,
                    hidden_dim=offset_input_nc_actual,
                    use_bn=use_offset_bn,
                    dropout=offset_dropout
                )
            else:
                self.WoodOffset = Seq().append(MLP([offset_input_nc_actual, offset_input_nc_actual], bias=False))
                if offset_dropout > 0:
                    self.WoodOffset.append(torch.nn.Dropout(p=offset_dropout))
                self.WoodOffset.append(torch.nn.Linear(offset_input_nc_actual, 3))

                self.LeafOffset = Seq().append(MLP([offset_input_nc_actual, offset_input_nc_actual], bias=False))
                if offset_dropout > 0:
                    self.LeafOffset.append(torch.nn.Dropout(p=offset_dropout))
                self.LeafOffset.append(torch.nn.Linear(offset_input_nc_actual, 3))

            log.info("[Backbone] 启用双Offset头：Wood和Leaf独立预测偏移（残差=%s）", self.use_offset_residual)

        self.normalize_offset = option.get("normalize_offset", False)
        self.offset_absolute_loss = option.get("offset_absolute_loss", False)
        if self.normalize_offset:
            scale_hidden_dim = option.get("scale_hidden_dim", 32)
            self.Scale = ScaleHead(
                in_dim=offset_input_nc,
                hidden_dim=scale_hidden_dim
            )
            log.info("[Backbone] 启用增强版尺度不变偏移学习：输出log(scale)，融合局部+全局特征")

        embed_input_nc = self.Backbone.output_nc + geo_dim
        embed_out_nc = option.get("embed_dim", 5)
        if self.use_dual_embed_head:
            embed_out_nc = embed_out_nc * 2
        self.Embed = Seq().append(MLP([embed_input_nc, embed_input_nc], bias=False))
        self.Embed.append(torch.nn.Linear(embed_input_nc, embed_out_nc))

        semantic_input_nc = self.Backbone.output_nc + geo_dim + z_dim
        semantic_dropout = option.get("semantic_dropout", 0.3)
        self.Semantic = (
            Seq()
            .append(MLP([semantic_input_nc, self.Backbone.output_nc], bias=False))
            .append(MLP([self.Backbone.output_nc, self.Backbone.output_nc], bias=False))
            .append(torch.nn.Dropout(p=semantic_dropout))
            .append(torch.nn.Linear(self.Backbone.output_nc, dataset.num_classes))
        )

        self.freeze_semantic = option.get("freeze_semantic", False)
        if self.freeze_semantic:
            for param in self.Semantic.parameters():
                param.requires_grad = False
            log.info("[Backbone] 语义分割头已冻结，不参与训练")

        stuff_classes = dataset.stuff_classes
        if is_list(stuff_classes):
            stuff_classes = torch.Tensor(stuff_classes).long()
        self._stuff_classes = torch.cat([torch.tensor([IGNORE_LABEL]), stuff_classes])

        self.module2 = None
        module2_hidden_dim = self.Backbone.output_nc
        module2_opt = option.get("module2", None)
        if module2_opt and module2_opt.get("enabled", False):
            module2_hidden_dim = module2_opt.get("hidden_dim", self.Backbone.output_nc)
            self.module2 = GlobalFeatureLearning(
                in_channels=self.Backbone.output_nc,
                hidden_channels=module2_hidden_dim,
                k=module2_opt.get("k", 16),
                temperature=module2_opt.get("temperature", 1.0),
            )

        self.module1 = None
        module1_opt = option.get("module1", None)
        if module1_opt and module1_opt.get("enabled", False):
            self.module1 = PositionalFeatureEnhancing(
                out_channels=module2_hidden_dim,
                latent_dim=module1_opt.get("latent_dim", self.Backbone.output_nc),
                num_scales=module1_opt.get("num_scales", 3),
                gate_hidden=module1_opt.get("gate_hidden", self.Backbone.output_nc),
                energy_alpha=module1_opt.get("energy_alpha", 1.0),
            )

        gb_opt = option.get("geometry_branch", None)
        if gb_opt and gb_opt.get("enabled", False):
            try:
                from .geometry_branch import GeometryConditionedModulation

                bcfg = backbone_options.get("config", None)
                up_conv = bcfg.get("up_conv", None) if bcfg is not None else None
                up_nn = up_conv.get("up_conv_nn", None) if up_conv is not None else None
                if backbone_type != "minkowski" or up_nn is None:
                    log.warning("[GeoBranch] 仅支持 minkowski unet 骨干，已跳过")
                else:
                    num_up = len(up_nn)
                    gb_stages = list(gb_opt.get("stages", [-1, -2, -3]))
                    gb_k = int(gb_opt.get("k", 16))
                    gb_hidden = int(gb_opt.get("hidden_dim", 16))
                    gb_zero_init = bool(gb_opt.get("zero_init", True))
                    hooks = torch.nn.ModuleDict()
                    for s in gb_stages:
                        idx = int(s)
                        if idx < 0:
                            idx = num_up + idx
                        if idx < 0 or idx >= num_up:
                            log.warning("[GeoBranch] 无效 stage 索引 %s (num_up=%d)，跳过", s, num_up)
                            continue
                        ch = int(up_nn[idx][1])
                        hooks[str(idx)] = GeometryConditionedModulation(
                            channels=ch, k=gb_k, hidden_dim=gb_hidden, zero_init=gb_zero_init
                        )
                        log.info("[GeoBranch] 挂载 decoder stage %d: channels=%d, k=%d, hidden_dim=%d, zero_init=%s",
                                 idx, ch, gb_k, gb_hidden, gb_zero_init)
                    if len(hooks) > 0:
                        self.Backbone.geometry_stage_hooks = hooks
                        log.info("[GeoBranch] 启用几何条件调制分支，共 %d 层", len(hooks))
            except Exception as e:
                log.warning("[GeoBranch] 初始化失败，已禁用: %s", e)

        self.geo_gate = None
        if self.use_geo_features:
            geo_gate_opt = option.get("geo_gate", None)
            if geo_gate_opt and geo_gate_opt.get("enabled", False):
                gate_mode = geo_gate_opt.get("mode", "learnable")
                in_channels = geo_gate_opt.get("in_channels", 3)
                hidden_dim = geo_gate_opt.get("hidden_dim", 8)
                init_value = geo_gate_opt.get("init_value", 0.0)
                if gate_mode == "learnable":
                    self.geo_gate = LearnableGeoGating(in_channels=in_channels, init_value=init_value)
                elif gate_mode == "attention":
                    self.geo_gate = AttentionGeoGating(in_channels=in_channels, hidden_dim=hidden_dim)
                log.info(f"[GeoGate] 启用{gate_mode}模式, in_channels={in_channels}")

        self.use_wood_leaf = option.get('use_wood_leaf', False)

        self.wood_vote_weight = torch.nn.Parameter(
            torch.tensor(option.get('wood_vote_weight', 2.0))
        )
        self.leaf_vote_weight = torch.nn.Parameter(
            torch.tensor(option.get('leaf_vote_weight', 0.5))
        )

        self.WoodLeaf = None
        if self.use_wood_leaf:
            woodleaf_input_nc = self.Backbone.output_nc + geo_dim
            self.WoodLeaf = (
                Seq()
                .append(MLP([woodleaf_input_nc, self.Backbone.output_nc], bias=False))
                .append(torch.nn.Linear(self.Backbone.output_nc, 2))
                .append(torch.nn.LogSoftmax(dim=-1))
            )
            print(f"[Backbone] WoodLeaf头已启用 - wood_vote_weight: {self.wood_vote_weight.item():.4f}, leaf_vote_weight: {self.leaf_vote_weight.item():.4f}")

        self.use_branch_connecting = option.get('use_branch_connecting', False)
        self.branch_connect_threshold = option.get('branch_connect_threshold', 0.3)
        if self.use_branch_connecting:
            log.info("[Backbone] 分支连接已启用 - IoU阈值: %.2f, 启用epoch: >%d",
                     self.branch_connect_threshold, self.branch_connect_start_epoch)

        self.loss_names = ["loss", "offset_norm_loss", "offset_dir_loss", "offset_len_loss", "offset_magnitude_loss", "ins_loss", "ins_var_loss", "ins_dist_loss", "ins_reg_loss", "semantic_loss", "score_loss", "mask_loss", "connectivity_loss"]
        self.loss_names.extend(["wood_offset_norm_loss", "wood_offset_dir_loss",
                                "leaf_offset_norm_loss", "leaf_offset_dir_loss"])
        if self.use_wood_leaf:
            self.loss_names.append("wood_leaf_loss")
        if self.normalize_offset:
            self.loss_names.append("scale_loss")
        if self.opt.get("use_wood_separation_loss", False):
            self.loss_names.append("wood_separation_loss")
        if self.opt.get("seed_mask_head", {}).get("enabled", False):
            self.loss_names.extend(["seed_mask_loss", "seed_iou_loss"])

        self.seed_mask_head = None
        self.seed_mask_enabled = False
        seed_mask_opt = self.opt.get("seed_mask_head", None)
        if seed_mask_opt and seed_mask_opt.get("enabled", False):
            self.seed_mask_head = SeedMaskHead(seed_mask_opt)
            self.seed_mask_enabled = True
            log.info("[SeedMaskHead] 已启用")

    @property
    def geometry_branch(self):
        backbone = getattr(self, "Backbone", None)
        if backbone is None:
            return None
        return getattr(backbone, "geometry_stage_hooks", None)

    def get_opt_mergeTh(self):
        if self.opt.block_merge_th:
            return self.opt.block_merge_th
        else:
            return 0.01

    def set_input(self, data, device):
        self.raw_pos = data.pos.to(device)
        self.input = data

        all_labels = {}
        for l in self.__REQUIRED_LABELS__:
            if hasattr(data, l) and getattr(data, l, None) is not None:
                all_labels[l] = data[l].to(device)
        if hasattr(data, 'batch'):
            all_labels['batch'] = data.batch.to(device)
        self.labels = PanopticLabels(**all_labels)

    def forward(self, epoch=-1, **kwargs):
        self.current_epoch = epoch

        is_training = kwargs.get('is_training', True)
        self._stage = 'TRAIN' if is_training else 'VAL'

        with autocast(enabled=False):
            backbone_features = self.Backbone(self.input).x
        positions = self.input.pos
        batches = getattr(self.input, "batch", None)

        _dump_prefix = os.environ.get("GITS_SCALE_DUMP_FEATURES", "")
        if _dump_prefix:
            try:
                _inst_scale = getattr(self.input, "instance_scale", None)
                _inst_labels = getattr(self.input, "instance_labels", None)
                if _inst_scale is not None and _inst_labels is not None:
                    _idx = getattr(self, "_dump_idx", 0)
                    torch.save({
                        'features': backbone_features.detach().cpu().float(),
                        'log_scale': torch.log(_inst_scale.detach().cpu().float() + 1e-6),
                        'instance_labels': _inst_labels.detach().cpu().long(),
                        'y': self.input.y.detach().cpu().long(),
                        'pos': positions.detach().cpu().float(),
                    }, f"{_dump_prefix}_{_idx}.pt")
                    self._dump_idx = _idx + 1
                    log.info("[Probe] dumped features -> %s_%d.pt", _dump_prefix, _idx)
            except Exception as _e:
                log.warning("[Probe] dump failed: %s", _e)

        if positions is not None:
            positions = positions.to(backbone_features.device)
        if batches is not None:
            batches = batches.to(backbone_features.device)

        if self.module2:
            backbone_features = self.module2(positions, backbone_features, batches)

        if self.module1:
            module1_feat = self.module1(positions, batches, getattr(self.input, "coords", None))
            backbone_features = backbone_features + module1_feat

        self.geo_feats_for_injection = None
        if self.use_geo_features:
            geo_feats = getattr(self.input, 'geo_feats', None)
            if geo_feats is not None and geo_feats.shape[1] >= 3:
                geo_feats = geo_feats[:, :3].to(backbone_features.device)
                if self.geo_gate is not None:
                    geo_feats = self.geo_gate(geo_feats)
                self.geo_feats_for_injection = geo_feats

        semantic_input_parts = [backbone_features]

        if self.use_geo_features:
            if self.geo_feats_for_injection is not None:
                semantic_input_parts.append(self.geo_feats_for_injection)
            else:
                zero_geo = torch.zeros(backbone_features.shape[0], 3, device=backbone_features.device)
                semantic_input_parts.append(zero_geo)

        if self.inject_z_to_semantic:
            pos_z_rela = getattr(self.input, 'pos_z_rela', None)
            if pos_z_rela is not None:
                pos_z_rela = pos_z_rela.to(backbone_features.device).unsqueeze(-1)
                semantic_input_parts.append(pos_z_rela)
            else:
                pos_z = self.input.pos[:, 2:3].to(backbone_features.device)
                batches = getattr(self.input, 'batch', None)
                if batches is not None:
                    z_rela = torch.zeros_like(pos_z)
                    for b in torch.unique(batches):
                        mask = batches == b
                        z_min = pos_z[mask].min()
                        z_rela[mask] = pos_z[mask] - z_min
                    semantic_input_parts.append(z_rela)
                else:
                    z_rela = pos_z - pos_z.min()
                    semantic_input_parts.append(z_rela)

        semantic_input = torch.cat(semantic_input_parts, dim=1)
        semantic_logits_raw = self.Semantic(semantic_input)
        semantic_logits = F.log_softmax(semantic_logits_raw, dim=-1)

        if self.use_geo_features and self.geo_feats_for_injection is not None:
            backbone_with_geo = torch.cat([backbone_features, self.geo_feats_for_injection], dim=1)
        else:
            backbone_with_geo = backbone_features

        if self.offset_use_geo and self.use_geo_features and self.geo_feats_for_injection is not None:
            offset_input = torch.cat([backbone_features, self.geo_feats_for_injection], dim=1)
            log.debug("[Offset] 使用几何特征，输入维度: %d", offset_input.shape[1])
        else:
            offset_input = backbone_features

        if self.use_dual_offset_head:
            offset_logits = torch.zeros(backbone_features.shape[0], 3, device=backbone_features.device)

            gt_semantic = getattr(self.input, 'y', None)
            if self.training and gt_semantic is not None:
                gt_semantic = gt_semantic.to(backbone_features.device)
                wood_mask = gt_semantic == 1
                leaf_mask = gt_semantic == 2
                other_mask = (gt_semantic == 0) | (gt_semantic >= 3)

                if wood_mask.sum() > 0:
                    offset_logits[wood_mask] = self.WoodOffset(offset_input[wood_mask])
                if leaf_mask.sum() > 0:
                    offset_logits[leaf_mask] = self.LeafOffset(offset_input[leaf_mask])
                if other_mask.sum() > 0:
                    offset_logits[other_mask] = self.Offset(offset_input[other_mask])

                log.debug("[DualOffset] GT路由: wood=%d, leaf=%d, other=%d",
                         wood_mask.sum().item(), leaf_mask.sum().item(), other_mask.sum().item())
            else:
                predicted_semantic = torch.max(semantic_logits, 1)[1]
                wood_mask = predicted_semantic == 1
                leaf_mask = predicted_semantic == 2
                other_mask = (predicted_semantic == 0) | (predicted_semantic >= 3)

                if wood_mask.sum() > 0:
                    offset_logits[wood_mask] = self.WoodOffset(offset_input[wood_mask])
                if leaf_mask.sum() > 0:
                    offset_logits[leaf_mask] = self.LeafOffset(offset_input[leaf_mask])
                if other_mask.sum() > 0:
                    offset_logits[other_mask] = self.Offset(offset_input[other_mask])

                log.debug("[DualOffset] 预测路由: wood=%d, leaf=%d, other=%d",
                         wood_mask.sum().item(), leaf_mask.sum().item(), other_mask.sum().item())
        else:
            offset_logits = self.Offset(offset_input)

        embed_logits_all = self.Embed(backbone_with_geo)
        if self.use_dual_embed_head:
            _dual_embed_dim = embed_logits_all.shape[-1] // 2
            self.embed_wood_logits = embed_logits_all[:, :_dual_embed_dim]
            self.embed_leaf_logits = embed_logits_all[:, _dual_embed_dim:]
            embed_logits = self.embed_wood_logits
        else:
            self.embed_wood_logits = embed_logits_all
            self.embed_leaf_logits = embed_logits_all
            embed_logits = embed_logits_all

        scale_logits = None
        if self.normalize_offset:
            batches = getattr(self.input, "batch", None)
            instance_labels = getattr(self.input, "instance_labels", None)

            import os as _os
            _use_gt_inst = is_training or _os.environ.get("GITS_SCALE_USE_GT_INSTANCE_LABELS", "0") == "1"
            if not _use_gt_inst or _os.environ.get("GITS_SCALE_NO_INSTANCE_LABELS", "0") == "1":
                instance_labels = None

            if batches is not None:
                batches = batches.to(backbone_features.device)
            if instance_labels is not None:
                instance_labels = instance_labels.to(backbone_features.device)

            scale_logits = self.Scale(
                backbone_features,
                batch=batches,
                instance_labels=instance_labels
            )

        self._current_scale_logits = scale_logits

        log.debug("[DEBUG] 三头预测完成, epoch=%d", epoch)

        predicted_labels = torch.max(semantic_logits, 1)[1]
        positions = self.input.pos.to(semantic_logits.device)
        batches = getattr(self.input, "batch", None)
        if batches is not None:
            batches = batches.to(semantic_logits.device)

        if self.opt.get("debug_semantic", False) and hasattr(self, 'labels') and self.labels.y is not None:
            gt_labels = self.labels.y.to(semantic_logits.device)
            unique_batches = torch.unique(batches) if batches is not None else [0]
            for b in unique_batches[:2]:
                batch_mask = batches == b
                gt = gt_labels[batch_mask]
                pred = predicted_labels[batch_mask]
                for cls_idx, cls_name in enumerate(['non_tree', 'wood', 'leaf']):
                    gt_mask = gt == cls_idx
                    pred_mask = pred == cls_idx
                    gt_count = gt_mask.sum().item()
                    pred_count = pred_mask.sum().item()
                    correct = (gt_mask & pred_mask).sum().item()
                    recall = correct / gt_count * 100 if gt_count > 0 else 0
                    precision = correct / pred_count * 100 if pred_count > 0 else 0
                    log.info(f"[DEBUG Semantic] batch={b}, {cls_name}: GT={gt_count}, Pred={pred_count}, Correct={correct}, Recall={recall:.1f}%, Prec={precision:.1f}%")

        if self.opt.get("debug_geometry_analysis_gt", False) and hasattr(self, 'labels') and self.labels.y is not None:
            gt_labels = self.labels.y.to(semantic_logits.device)

            k = self.opt.get("pca_k", 16)
            linearity, planarity, sphericity = compute_local_pca_geometry(positions, batches, k=k)

            unique_batches = torch.unique(batches) if batches is not None else [0]
            for b in unique_batches[:3]:
                batch_mask = batches == b
                batch_pos = positions[batch_mask]
                batch_gt = gt_labels[batch_mask]
                batch_lin = linearity[batch_mask]
                batch_plan = planarity[batch_mask]
                batch_sph = sphericity[batch_mask]

                z_min, z_max = batch_pos[:, 2].min(), batch_pos[:, 2].max()

                for cls_idx, cls_name in [(0, "non-tree"), (1, "wood"), (2, "leaf")]:
                    cls_mask = batch_gt == cls_idx
                    cls_count = cls_mask.sum().item()
                    if cls_count > 0:
                        lin_mean = batch_lin[cls_mask].mean().item()
                        plan_mean = batch_plan[cls_mask].mean().item()
                        sph_mean = batch_sph[cls_mask].mean().item()
                        z_mean = batch_pos[cls_mask, 2].mean().item()

        if self.opt.get("debug_geometry_analysis", False):
            k = self.opt.get("pca_k", 16)
            linearity, planarity, sphericity = compute_local_pca_geometry(positions, batches, k=k)

            unique_batches = torch.unique(batches) if batches is not None else [0]
            for b in unique_batches[:3]:
                batch_mask = batches == b
                batch_pos = positions[batch_mask]
                batch_pred = predicted_labels[batch_mask]
                batch_lin = linearity[batch_mask]
                batch_plan = planarity[batch_mask]
                batch_sph = sphericity[batch_mask]

                z_min, z_max = batch_pos[:, 2].min(), batch_pos[:, 2].max()

                for cls_idx, cls_name in [(0, "non-tree"), (1, "wood"), (2, "leaf")]:
                    cls_mask = batch_pred == cls_idx
                    cls_count = cls_mask.sum().item()
                    if cls_count > 0:
                        lin_mean = batch_lin[cls_mask].mean().item()
                        plan_mean = batch_plan[cls_mask].mean().item()
                        sph_mean = batch_sph[cls_mask].mean().item()
                        z_mean = batch_pos[cls_mask, 2].mean().item()

        wood_leaf_logits = None
        wood_prob = None
        if self.use_wood_leaf and self.WoodLeaf is not None:
            wood_leaf_logits = self.WoodLeaf(backbone_with_geo)
            wood_prob = torch.exp(wood_leaf_logits[:, 0])
        else:
            wood_prob = torch.ones(semantic_logits.shape[0], device=semantic_logits.device)

        if self.use_wood_leaf and self.WoodLeaf is not None:
            vote_weights = wood_prob * self.wood_vote_weight + (1 - wood_prob) * self.leaf_vote_weight
            weighted_offset = offset_logits * vote_weights.unsqueeze(-1)
        else:
            weighted_offset = offset_logits

        self._offset_pos = positions + weighted_offset
        self._backbone_features_for_seed = backbone_features

        cluster_scores = None
        mask_scores = None
        all_clusters = None
        cluster_type = None

        if self.use_score_net:
            force_cluster = getattr(self, '_force_clustering', False)
            if force_cluster or (self.prepare_epoch is not None and epoch > self.prepare_epoch):
                log.debug("[DEBUG] 开始聚类, cluster_type=%d, epoch=%d", self.opt.cluster_type, epoch)

                offset_for_cluster = weighted_offset
                if self.normalize_offset and scale_logits is not None:
                    scale_for_restore = torch.exp(scale_logits)
                    scale_for_restore = torch.clamp(scale_for_restore, min=0.1)
                    offset_for_cluster = weighted_offset * scale_for_restore.unsqueeze(-1)

                enable_knn_smooth = self.opt.get("offset_knn_smooth", False)
                if enable_knn_smooth and not self.training:
                    k = self.opt.get("offset_knn_k", 8)
                    offset_for_cluster = self._smooth_offset_knn(
                        offset_for_cluster, positions, k=k
                    )

                if self.opt.cluster_type == 1:
                    all_clusters, cluster_type = self._cluster(semantic_logits, offset_for_cluster)
                elif self.opt.cluster_type == 2:
                    all_clusters, cluster_type = self._cluster2(semantic_logits, offset_for_cluster)
                elif self.opt.cluster_type == 3:
                    all_clusters, cluster_type = self._cluster3(semantic_logits, embed_logits)
                elif self.opt.cluster_type == 4:
                    all_clusters, cluster_type = self._cluster4(semantic_logits, embed_logits)
                elif self.opt.cluster_type == 5:
                    all_clusters, cluster_type = self._cluster5(semantic_logits, offset_for_cluster, embed_logits)
                elif self.opt.cluster_type == 6:
                    all_clusters, cluster_type = self._cluster6(semantic_logits, offset_for_cluster, embed_logits)
                elif self.opt.cluster_type == 7:
                    all_clusters, cluster_type = self._cluster7(semantic_logits, offset_for_cluster, embed_logits)
                elif self.opt.cluster_type == 8:
                    all_clusters, cluster_type = self._cluster8_root_first(semantic_logits, offset_for_cluster, embed_logits)
                elif self.opt.cluster_type == 9:
                    all_clusters, cluster_type = self._cluster9_skeleton_based(semantic_logits, offset_for_cluster, embed_logits)
                log.debug("[DEBUG] 聚类完成, clusters数量=%d, epoch=%d", len(all_clusters) if all_clusters else 0, epoch)

                force_branch = getattr(self, '_force_branch_connecting', False)
                if self.use_branch_connecting and (force_branch or (self.branch_connect_start_epoch is not None and epoch > self.branch_connect_start_epoch)) and all_clusters is not None and len(all_clusters) > 0:
                    log.debug("[DEBUG] 开始分支连接 (epoch=%d), 聚类数量=%d", epoch, len(all_clusters))
                    all_clusters = self._connect_branches(all_clusters, positions, semantic_logits)
                    log.debug("[DEBUG] 分支连接完成, 新聚类数量=%d", len(all_clusters) if all_clusters else 0)

                if len(all_clusters):
                    log.debug("[DEBUG] 开始计算聚类评分, epoch=%d", epoch)
                    cluster_scores, mask_scores = self._compute_score(epoch, all_clusters, backbone_features, semantic_logits)
                    log.debug("[DEBUG] 聚类评分计算完成, epoch=%d", epoch)
        else:
            with torch.no_grad():
                if epoch % 1 == 0:
                    offset_for_cluster = weighted_offset
                    if self.normalize_offset and scale_logits is not None:
                        scale_for_restore = torch.exp(scale_logits)
                        scale_for_restore = torch.clamp(scale_for_restore, min=0.1)
                        offset_for_cluster = weighted_offset * scale_for_restore.unsqueeze(-1)

                    if self.opt.cluster_type == 1:
                        all_clusters, cluster_type = self._cluster(semantic_logits, offset_for_cluster)
                    elif self.opt.cluster_type == 2:
                        all_clusters, cluster_type = self._cluster2(semantic_logits, offset_for_cluster)
                    elif self.opt.cluster_type == 3:
                        all_clusters, cluster_type = self._cluster3(semantic_logits, embed_logits)
                    elif self.opt.cluster_type == 4:
                        all_clusters, cluster_type = self._cluster4(semantic_logits, embed_logits)
                    elif self.opt.cluster_type == 5:
                        all_clusters, cluster_type = self._cluster5(semantic_logits, offset_for_cluster, embed_logits)
                    elif self.opt.cluster_type == 6:
                        all_clusters, cluster_type = self._cluster6(semantic_logits, offset_for_cluster, embed_logits)
                    elif self.opt.cluster_type == 7:
                        all_clusters, cluster_type = self._cluster7(semantic_logits, offset_for_cluster, embed_logits)
                    elif self.opt.cluster_type == 8:
                        all_clusters, cluster_type = self._cluster8_root_first(semantic_logits, offset_for_cluster, embed_logits)
                    elif self.opt.cluster_type == 9:
                        all_clusters, cluster_type = self._cluster9_skeleton_based(semantic_logits, offset_for_cluster, embed_logits)

                    if self.use_branch_connecting and all_clusters is not None and len(all_clusters) > 0:
                        all_clusters = self._connect_branches(all_clusters, positions, semantic_logits)

        import os as _os_ts
        _two_stage = (
            (not is_training)
            and self.normalize_offset and scale_logits is not None
            and _os_ts.environ.get("GITS_SCALE_TWO_STAGE", "0") == "1"
            and all_clusters is not None and len(all_clusters) > 0
        )
        if _two_stage:
            _n_iter = max(1, int(_os_ts.environ.get("GITS_SCALE_TWO_STAGE_ITERS", "1")))
            _ct = self.opt.cluster_type

            _use_embed_group = _os_ts.environ.get("GITS_SCALE_EMBED_GROUP", "0") == "1"
            _emb_eps = float(_os_ts.environ.get("GITS_SCALE_EMBED_EPS", "0.5"))
            _emb_min = int(_os_ts.environ.get("GITS_SCALE_EMBED_MIN_SAMPLES", "10"))

            for _it in range(_n_iter):
                if _use_embed_group and _it == 0:
                    import torch.nn.functional as _F_emb
                    from sklearn.cluster import DBSCAN as _DBSCAN
                    pseudo_inst = torch.zeros(positions.shape[0], dtype=torch.long, device=positions.device)
                    _n_pseudo = 0
                    _emb_n = _F_emb.normalize(embed_logits, p=2, dim=1)
                    _batch_ref = batches if batches is not None else torch.zeros(
                        positions.shape[0], dtype=torch.long, device=positions.device)
                    for _b in torch.unique(_batch_ref):
                        _m = (_batch_ref == _b) & (predicted_labels > 0)
                        _idx = torch.where(_m)[0]
                        if _idx.numel() < _emb_min:
                            continue
                        _X = _emb_n[_idx].detach().cpu().numpy()
                        _lab = _DBSCAN(eps=_emb_eps, min_samples=_emb_min,
                                       algorithm='ball_tree', n_jobs=-1).fit_predict(_X)
                        for _u in np.unique(_lab):
                            if _u < 0:
                                continue
                            _sel = torch.from_numpy(_lab == _u).to(_idx.device)
                            _n_pseudo += 1
                            pseudo_inst[_idx[_sel]] = _n_pseudo
                    log.info("[TwoStage] 嵌入分组: eps=%.2f, min_samples=%d → 伪实例组数=%d",
                             _emb_eps, _emb_min, _n_pseudo)
                else:
                    pseudo_inst = torch.zeros(positions.shape[0], dtype=torch.long, device=positions.device)
                    _n_pseudo = 0
                    for _cl in all_clusters:
                        if _cl.numel() == 0:
                            continue
                        _cl_dev = _cl.to(positions.device)
                        if (predicted_labels[_cl_dev] == 0).all():
                            continue
                        _n_pseudo += 1
                        pseudo_inst[_cl_dev] = _n_pseudo

                if _n_pseudo == 0:
                    break

                scale_logits_ts = self.Scale(
                    backbone_features,
                    batch=batches.to(backbone_features.device) if batches is not None else None,
                    instance_labels=pseudo_inst,
                )
                self._current_scale_logits = scale_logits_ts

                scale_restore_ts = torch.clamp(torch.exp(scale_logits_ts), min=0.1)
                offset_ts = weighted_offset * scale_restore_ts.unsqueeze(-1)
                if self.opt.get("offset_knn_smooth", False) and not self.training:
                    _k_ts = self.opt.get("offset_knn_k", 8)
                    offset_ts = self._smooth_offset_knn(offset_ts, positions, k=_k_ts)

                if _ct == 1:
                    _clusters_ts, _ctype_ts = self._cluster(semantic_logits, offset_ts)
                elif _ct == 2:
                    _clusters_ts, _ctype_ts = self._cluster2(semantic_logits, offset_ts)
                elif _ct == 3:
                    _clusters_ts, _ctype_ts = self._cluster3(semantic_logits, embed_logits)
                elif _ct == 4:
                    _clusters_ts, _ctype_ts = self._cluster4(semantic_logits, embed_logits)
                elif _ct == 5:
                    _clusters_ts, _ctype_ts = self._cluster5(semantic_logits, offset_ts, embed_logits)
                elif _ct == 6:
                    _clusters_ts, _ctype_ts = self._cluster6(semantic_logits, offset_ts, embed_logits)
                elif _ct == 7:
                    _clusters_ts, _ctype_ts = self._cluster7(semantic_logits, offset_ts, embed_logits)
                elif _ct == 8:
                    _clusters_ts, _ctype_ts = self._cluster8_root_first(semantic_logits, offset_ts, embed_logits)
                elif _ct == 9:
                    _clusters_ts, _ctype_ts = self._cluster9_skeleton_based(semantic_logits, offset_ts, embed_logits)
                else:
                    _clusters_ts, _ctype_ts = all_clusters, cluster_type

                if _clusters_ts is None or len(_clusters_ts) == 0:
                    break

                log.info("[TwoStage] iter %d/%d: 输入簇数=%d → 伪实例组数=%d → 输出簇数=%d",
                         _it + 1, _n_iter, len(all_clusters), _n_pseudo, len(_clusters_ts))
                all_clusters, cluster_type = _clusters_ts, _ctype_ts
                scale_logits = scale_logits_ts

            if self.use_score_net and all_clusters is not None and len(all_clusters):
                cluster_scores, mask_scores = self._compute_score(
                    epoch, all_clusters, backbone_features, semantic_logits
                )

        self._seed_mask_out = None
        if self.training and self.seed_mask_enabled and epoch > self.seed_mask_head.feature_start_epoch:
            gt_labels = getattr(self.labels, 'y', None)
            gt_instances = getattr(self.labels, 'instance_labels', None)
            if gt_labels is not None and gt_instances is not None:
                wood_mask = gt_labels == 1
                valid_instances = gt_instances > 0
                valid_wood = wood_mask & valid_instances
                if valid_wood.sum() > 0:
                    seed_indices, seed_gt_ids = sample_seeds_for_training(
                        gt_instances, valid_wood,
                        samples_per_instance=2, max_seeds=64,
                    )
                    if seed_indices.shape[0] > 0:
                        n_targets = valid_wood.sum().item()
                        K_train = seed_indices.shape[0]
                        max_train_targets = 300000 // max(K_train, 1)
                        if n_targets > max_train_targets:
                            target_subset = torch.where(valid_wood)[0]
                            perm = torch.randperm(n_targets, device=backbone_features.device)
                            subsample_idx = perm[:max_train_targets]
                            valid_wood_subset = torch.zeros_like(valid_wood)
                            valid_wood_subset[target_subset[subsample_idx]] = True
                            target_mask_use = valid_wood_subset
                        else:
                            target_mask_use = valid_wood

                        mask_logits, iou_scores, seeds_out, target_indices = self.seed_mask_head(
                            backbone_features, self._offset_pos, seed_indices,
                            target_mask=target_mask_use,
                        )
                        if mask_logits is not None:
                            self._seed_mask_out = {
                                'mask_logits': mask_logits,
                                'iou_scores': iou_scores,
                                'seed_gt_ids': seed_gt_ids,
                                'target_gt_ids': gt_instances[target_indices],
                            }

        output_kwargs = {
            'semantic_logits': semantic_logits,
            'offset_logits': offset_logits,
            'embed_logits': embed_logits,
            'clusters': all_clusters,
            'cluster_scores': cluster_scores,
            'mask_scores': mask_scores,
            'cluster_type': cluster_type,
        }
        if self.normalize_offset and scale_logits is not None:
            output_kwargs['scale_logits'] = scale_logits
        if self.use_wood_leaf and wood_leaf_logits is not None:
            output_kwargs['wood_leaf_logits'] = wood_leaf_logits
            output_kwargs['weighted_offset'] = weighted_offset
        if hasattr(self.input, 'vote_label') and self.input.vote_label is not None:
            output_kwargs['vote_label'] = self.input.vote_label
        self.output = PanopticResults(**output_kwargs)
        self.output.semantic_logits_raw = semantic_logits_raw

        if not self.training and hasattr(self, 'labels') and self.labels.y is not None \
                and hasattr(self.input, 'vote_label') and self.input.vote_label is not None:
            try:
                self._compute_loss(epoch)
            except Exception as e:
                log.warning("[EVAL_LOSS] eval阶段loss重算失败(忽略, 保留原值): %s", e)

        log.debug("[DEBUG] Backbone forward 完成, epoch=%d", epoch)

    def enable_offset_visualization(self, enable=True):
        self._save_offset_visuals = enable

    def force_clustering(self, enable=True):
        self._force_clustering = enable

    def force_branch_connecting(self, enable=True):
        self._force_branch_connecting = enable

    def enable_batch_ply_save(self, enable=True):
        self._save_batch_ply = enable

    def _save_batch_ply_file(self, epoch, batch_idx):
        if not getattr(self, '_save_batch_ply', False):
            return

        import numpy as np
        from plyfile import PlyData, PlyElement

        pos = self.raw_pos.cpu().numpy()
        semantic_pred = torch.max(self.output.semantic_logits, -1)[1].cpu().numpy()

        ins_labels = np.zeros(pos.shape[0], dtype=np.int32)
        if self.output.clusters is not None and len(self.output.clusters) > 0:
            for tree_id, cluster in enumerate(self.output.clusters):
                if tree_id == 0:
                    continue
                ins_labels[cluster.cpu().numpy()] = tree_id

        if os.environ.get("GITS_SAVE_VIZ_BATCH", "0") == "1":
            ply_dir = os.path.join(os.getcwd(), "viz_batch")
            os.makedirs(ply_dir, exist_ok=True)
            ply_array = np.zeros(pos.shape[0], dtype=[
                ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                ('semantic', 'i4'), ('instance', 'i4')
            ])
            ply_array['x'] = pos[:, 0]
            ply_array['y'] = pos[:, 1]
            ply_array['z'] = pos[:, 2]
            ply_array['semantic'] = semantic_pred
            ply_array['instance'] = ins_labels
            el = PlyElement.describe(ply_array, 'vertex')
            save_path = os.path.join(ply_dir, f"batch_epoch{epoch}_idx{batch_idx}.ply")
            PlyData([el]).write(save_path)
            log.info("[BatchPLY] 已保存: %s (semantic_pred分布: %s)",
                     save_path, np.bincount(semantic_pred.clip(min=0)))

        run_dir = os.getcwd()

        sub_path = os.path.join(run_dir, f"Instance_subsample_{batch_idx}.ply")
        sub_arr = np.zeros(pos.shape[0], dtype=[
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('semantic', 'i4'), ('instance', 'i4')
        ])
        sub_arr['x'], sub_arr['y'], sub_arr['z'] = pos[:, 0], pos[:, 1], pos[:, 2]
        sub_arr['semantic'] = semantic_pred
        sub_arr['instance'] = ins_labels
        PlyData([PlyElement.describe(sub_arr, 'vertex')]).write(sub_path)
        log.info("[EvalPLY] 已保存: %s", sub_path)

        gt_sem = getattr(self.input, 'y', None)
        if gt_sem is not None and len(gt_sem) == len(semantic_pred):
            gt_sem_np = gt_sem.detach().cpu().numpy().astype(np.int32)
            wood = gt_sem_np == 1
            if wood.any():
                cnt = np.bincount(semantic_pred[wood].clip(0, 2), minlength=3)
                log.info("[SemConfusion] batch%d GT wood=%d -> non_tree=%d wood=%d leaf=%d (leaf=%.1f%%)",
                         batch_idx, int(wood.sum()), int(cnt[0]), int(cnt[1]), int(cnt[2]),
                         100.0 * cnt[2] / max(int(wood.sum()), 1))
            sem_arr = np.zeros(pos.shape[0], dtype=[
                ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                ('pred_sem', 'i4'), ('gt_sem', 'i4')
            ])
            sem_arr['x'], sem_arr['y'], sem_arr['z'] = pos[:, 0], pos[:, 1], pos[:, 2]
            sem_arr['pred_sem'] = semantic_pred
            sem_arr['gt_sem'] = gt_sem_np
            sem_path = os.path.join(run_dir, f"Semantic_results_forEval_{batch_idx}.ply")
            PlyData([PlyElement.describe(sem_arr, 'vertex')]).write(sem_path)
            log.info("[EvalPLY] 已保存: %s", sem_path)

        try:
            origin_id = getattr(self.input, 'origin_id', None)
            original_pos = getattr(self.input, 'original_pos', None)
            full_gt = getattr(self.input, 'full_res_ins_labels', None)
            if origin_id is not None and original_pos is not None and full_gt is not None:
                from scipy.spatial import cKDTree
                oid = origin_id.detach().cpu().numpy().astype(np.int64)
                fpos = original_pos.detach().cpu().numpy()
                fgt = full_gt.detach().cpu().numpy().astype(np.int32)
                valid = (oid >= 0) & (oid < len(fpos))
                if valid.any():
                    offset = np.median(fpos[oid[valid]] - pos[valid], axis=0)
                else:
                    offset = ((fpos.min(0) + fpos.max(0)) / 2.0
                              - (pos.min(0) + pos.max(0)) / 2.0)
                tree = cKDTree(pos + offset)
                _, nn = tree.query(fpos, k=1)
                fpred = ins_labels[nn].astype(np.int32)

                rng = np.random.default_rng(0)
                palette = rng.integers(60, 255, size=(int(ins_labels.max()) + 2, 3), dtype=np.uint8)
                colors = palette[np.clip(fpred, 0, palette.shape[0] - 1)]

                arr = np.zeros(len(fpos), dtype=[
                    ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                    ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                    ('pred', 'i4'), ('gt', 'i4')
                ])
                arr['x'], arr['y'], arr['z'] = fpos[:, 0], fpos[:, 1], fpos[:, 2]
                arr['red'], arr['green'], arr['blue'] = colors[:, 0], colors[:, 1], colors[:, 2]
                arr['pred'] = fpred
                arr['gt'] = fgt

                eval_path = os.path.join(run_dir, f"Instance_Results_forEval{batch_idx}.ply")
                PlyData([PlyElement.describe(arr, 'vertex')]).write(eval_path)
                log.info("[EvalPLY] 已保存: %s (%d 点, pred>0=%d)",
                         eval_path, len(fpos), int((fpred > 0).sum()))
            else:
                log.warning("[EvalPLY] 缺少 origin_id/original_pos/full_res_ins_labels，跳过全分辨率 PLY")
        except Exception as e:
            log.warning("[EvalPLY] 全分辨率 PLY 保存失败: %s", e)

    def _merge_clusters_by_iou(self, clusters, threshold=0.3, debug_pairs=None):
        if len(clusters) <= 1:
            return clusters

        clusters_np = [c.cpu().numpy() for c in clusters]
        n = len(clusters_np)
        parent = list(range(n))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(n):
            for j in range(i + 1, n):
                set_i = set(clusters_np[i])
                set_j = set(clusters_np[j])
                inter = len(set_i & set_j)
                union_set = len(set_i | set_j)
                iou = inter / union_set if union_set > 0 else 0

                if debug_pairs and (i, j) in debug_pairs:
                    log.info(f"[DEBUG IoU] 聚类{i} vs 聚类{j}:")
                    log.info(f"  - 聚类{i}点数: {len(set_i)}, 聚类{j}点数: {len(set_j)}")
                    log.info(f"  - 交集点数: {inter}, 并集点数: {union_set}")
                    log.info(f"  - IoU: {iou:.6f}")
                    log.info(f"  - 阈值: {threshold}")
                    log.info(f"  - 是否合并: {iou > threshold}")

                if iou > threshold:
                    union(i, j)

        groups = {}
        for i in range(n):
            root = find(i)
            if root not in groups:
                groups[root] = []
            groups[root].append(i)

        merged = []
        for indices in groups.values():
            if len(indices) == 1:
                merged.append(clusters[indices[0]])
            else:
                merged.append(torch.cat([clusters[i] for i in indices]))

        return merged

    def _check_potentially_merged(self, cluster, pos, cluster_pos_np=None):
        from sklearn.cluster import KMeans

        if cluster_pos_np is None:
            cluster_pos_np = pos[cluster].cpu().numpy()

        xy_min = cluster_pos_np[:, :2].min(axis=0)
        xy_max = cluster_pos_np[:, :2].max(axis=0)
        xy_span = (xy_max - xy_min).max()

        xy_threshold = self.opt.get("cluster7_merge_xy_threshold", 1.5)
        if xy_span > xy_threshold:
            return True, f"XY范围={xy_span:.2f}m > {xy_threshold}m"

        z_span = cluster_pos_np[:, 2].max() - cluster_pos_np[:, 2].min()
        if z_span > 0 and xy_span > 0:
            aspect_ratio = z_span / xy_span
            if aspect_ratio < 2 and xy_span > 1.0:
                return True, f"高宽比={aspect_ratio:.2f} < 2"

        if len(cluster_pos_np) > 50:
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            labels_km = kmeans.fit_predict(cluster_pos_np[:, :2])
            centers = kmeans.cluster_centers_
            center_distance = np.linalg.norm(centers[0] - centers[1])

            min_center_dist = self.opt.get("cluster7_merge_center_threshold", 0.8)
            if center_distance > min_center_dist:
                sizes = [np.sum(labels_km == 0), np.sum(labels_km == 1)]
                size_ratio = min(sizes) / max(sizes) if max(sizes) > 0 else 0
                if size_ratio > 0.2 and min(sizes) > 20:
                    return True, f"检测到双中心，间距={center_distance:.2f}m"

        return False, ""

    def _split_merged_wood_clusters(self, wood_clusters, pos, min_cluster_size=30):
        from sklearn.cluster import DBSCAN

        debug_clustering = self.opt.get("debug_clustering", False)
        split_clusters = []
        split_count = 0
        checked_count = 0

        eps = self.opt.get("cluster7_dbscan_eps", 0.5)
        min_samples = self.opt.get("cluster7_dbscan_min_samples", 20)
        min_size_to_check = self.opt.get("cluster7_min_split_size", 100)

        for i, cluster in enumerate(wood_clusters):
            if len(cluster) < min_size_to_check:
                split_clusters.append(cluster)
                continue

            cluster_pos_np = pos[cluster].cpu().numpy()
            checked_count += 1

            is_merged, reason = self._check_potentially_merged(cluster, pos, cluster_pos_np)

            if not is_merged:
                split_clusters.append(cluster)
                continue

            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(cluster_pos_np)

            unique_labels = [l for l in np.unique(labels) if l != -1]

            if len(unique_labels) > 1:
                n_valid_sub = 0
                for lab in unique_labels:
                    sub_indices = cluster[labels == lab]
                    if len(sub_indices) >= min_cluster_size:
                        split_clusters.append(sub_indices)
                        n_valid_sub += 1

                if n_valid_sub > 0:
                    split_count += 1
                    if debug_clustering:
                        log.info(f"[WOOD_SPLIT] 聚类{i}: {len(cluster)}点 → {n_valid_sub}个子簇 "
                                 f"(原因: {reason}, eps={eps})")
            else:
                split_clusters.append(cluster)
                log.debug(f"[WOOD_SPLIT] 聚类{i}: 检测到可能合并但DBSCAN未能分割 ({reason})")

        if split_count > 0 and debug_clustering:
            log.info(f"[WOOD_SPLIT] 检查了 {checked_count} 个大聚类，分割了 {split_count} 个，"
                     f"输出 {len(split_clusters)} 个聚类")

        return split_clusters

    def _split_by_seed_mask(self, wood_clusters, pos, offset_pos, backbone_features,
                             min_cluster_size=30, embed=None):
        if not self.seed_mask_enabled or self.seed_mask_head is None:
            return wood_clusters

        debug_clustering = self.opt.get("debug_clustering", False)
        split_clusters = []
        total_splits = 0

        for cluster_idx, cluster in enumerate(wood_clusters):
            if len(cluster) < min_cluster_size * 2:
                split_clusters.append(cluster)
                continue

            _use_isa = self.opt.get("use_isa", False)
            seed_embed = embed if _use_isa else None
            seed_indices = sample_inference_seeds(
                cluster, pos, spacing=self.seed_mask_head.inference_seed_spacing,
                embed=seed_embed, max_seeds=20,
            )
            if seed_indices.shape[0] < 2:
                split_clusters.append(cluster)
                continue
            if seed_indices.shape[0] > 20:
                seed_indices = seed_indices[:20]

            wood_mask = torch.zeros(backbone_features.shape[0], dtype=torch.bool,
                                    device=backbone_features.device)
            wood_mask[cluster] = True

            mask_logits, iou_scores, seeds_out, target_indices = self.seed_mask_head(
                backbone_features, offset_pos, seed_indices, target_mask=wood_mask,
            )
            if mask_logits is None:
                split_clusters.append(cluster)
                continue

            K = mask_logits.shape[0]
            M = mask_logits.shape[1]
            max_pairs = 300000
            if K * M > max_pairs:
                target_M = max_pairs // K
                perm = torch.randperm(M, device=mask_logits.device)
                subset = perm[:target_M]
                mask_logits = mask_logits[:, subset]
                target_indices = target_indices[subset]
                if debug_clustering:
                    log.info(f"[SeedSplit] 内存保护: 限制K×M={K}×{M}→{K}×{target_M}")

            result = iterative_nms_split(
                mask_logits, iou_scores, target_indices, cluster,
                mask_threshold=self.seed_mask_head.mask_threshold,
                nms_iou_threshold=self.seed_mask_head.nms_iou_threshold,
                min_cluster_size=min_cluster_size,
            )

            if len(result) == 1 and len(result[0]) == len(cluster):
                split_clusters.append(cluster)
            else:
                split_clusters.extend(result)
                total_splits += 1
                if debug_clustering:
                    log.info(f"[SeedSplit] 聚类{cluster_idx}: {len(cluster)}点 → {len(result)}个子簇, "
                             f"{len(seed_indices)}个种子→{len([s for s in range(len(seed_indices))])}个活跃")

        if total_splits > 0:
            log.info(f"[SeedSplit] 共分割 {total_splits} 个大聚类, "
                     f"输出 {len(split_clusters)} 个聚类")

        return split_clusters

    def _split_wood_clusters_by_slicing(self, wood_clusters, pos, offset_logits, embed_logits=None,
                                         min_cluster_size=30, gt_labels=None, tree_id_mapping=None,
                                         predicted_labels=None, original_pos=None, origin_id=None):
        debug_clustering = self.opt.get("debug_clustering", False)

        SPLIT_THRESHOLD = 200

        large_clusters = []
        small_clusters = []
        for cluster in wood_clusters:
            if len(cluster) >= SPLIT_THRESHOLD:
                large_clusters.append(cluster)
            else:
                small_clusters.append(cluster)

        if debug_clustering:
            log.info(f"[分层分割] 共{len(wood_clusters)}个聚类: "
                    f"{len(large_clusters)}个大聚类(≥{SPLIT_THRESHOLD}点)→切片分离, "
                    f"{len(small_clusters)}个小聚类(<{SPLIT_THRESHOLD}点)→嵌入分割")

        split_clusters = []
        pending_floating = []

        if small_clusters:
            if debug_clustering:
                log.info(f"[小聚类分析] 共 {len(small_clusters)} 个小聚类")

            for i, cluster in enumerate(small_clusters):
                cluster_pos = pos[cluster]
                cluster_pos_np = cluster_pos.cpu().numpy()

                cluster_z_min = cluster_pos_np[:, 2].min()
                cluster_z_max = cluster_pos_np[:, 2].max()
                z_range = cluster_z_max - cluster_z_min
                cluster_center_xy = cluster_pos_np[:, :2].mean(axis=0)
                avg_xy_dist = np.mean(np.linalg.norm(cluster_pos_np[:, :2] - cluster_center_xy, axis=1))
                x_ptp = cluster_pos_np[:, 0].ptp()
                y_ptp = cluster_pos_np[:, 1].ptp()
                compactness = avg_xy_dist / max(z_range, 0.1)

                cluster_gt_arr = None
                gt_str = ""
                if gt_labels is not None:
                    cluster_gt_arr = gt_labels[cluster.cpu()].numpy()
                    unique_gt_arr, gt_counts = np.unique(cluster_gt_arr[cluster_gt_arr > 0], return_counts=True)
                    gt_str = ", ".join([f"Tree{int(g)}({int(c)})" for g, c in sorted(zip(unique_gt_arr, gt_counts))])

                if z_range < 0.2:
                    if debug_clustering:
                        log.info(f"  [扁平噪声] {len(cluster)}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                                f"最低点Z={cluster_z_min:.2f}m, 紧凑比={compactness:.2f}  {gt_str} → 过滤")
                    continue

                cluster_center_xy = cluster_pos_np[:, :2].mean(axis=0)
                local_ground_z = cluster_z_min
                if predicted_labels is not None:
                    xy_dist = torch.norm(pos[:, :2] - torch.tensor(cluster_center_xy, device=self.device), dim=1)
                    ground_pts = (xy_dist < 1.5) & (predicted_labels == 0)
                    if ground_pts.sum() > 3:
                        local_ground_z = pos[ground_pts, 2].max().item()

                is_near_ground = cluster_z_min < local_ground_z + 0.4

                lowest_pt_xy = cluster_pos_np[cluster_pos_np[:, 2].argmin(), :2]
                nearby_mask = torch.norm(pos[:, :2] - torch.tensor(lowest_pt_xy, device=self.device), dim=1) < 0.5
                nearby_z = torch.abs(pos[:, 2] - cluster_z_min) < 0.3
                nearby_points = nearby_mask & nearby_z
                nearby_wood_count = (predicted_labels[nearby_points] == 1).sum().item() if predicted_labels is not None else 0
                nearby_nontree = (predicted_labels[nearby_points] == 0).sum().item() if predicted_labels is not None else 0

                is_ground_bump = z_range < 2.5
                if is_ground_bump and gt_labels is not None:
                    zero_ratio = (cluster_gt_arr == 0).sum().item() / max(len(cluster_gt_arr), 1)
                    if zero_ratio > 0.5:
                        if debug_clustering:
                            log.info(f"  [地面凸包] {len(cluster)}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                                    f"最低点Z={cluster_z_min:.2f}m  {gt_str} → 过滤")
                        continue
                    is_ground_bump = False

                min_nearby_points = 3
                has_enough_nearby = (nearby_wood_count + nearby_nontree) >= min_nearby_points
                is_floating = not is_near_ground and nearby_wood_count > nearby_nontree and has_enough_nearby

                if is_floating:
                    pending_floating.append(cluster)
                    if debug_clustering:
                        height_above_ground = cluster_z_min - local_ground_z
                        log.info(f"  [悬浮] {len(cluster)}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                                f"最低点Z={cluster_z_min:.2f}m, 地面Z={local_ground_z:.2f}m, 离地{height_above_ground:.2f}m, "
                                f"nearby_wood={nearby_wood_count}, nearby_nontree={nearby_nontree}, 紧凑比={compactness:.2f}  {gt_str} → 待合并")
                    continue

                if debug_clustering:
                    reason = "附近点不足" if not has_enough_nearby and not is_near_ground else ('待合并' if z_range < 0.6 else '保留')
                    log.info(f"  [小树] {len(cluster)}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                            f"最低点Z={cluster_z_min:.2f}m, nearby_wood={nearby_wood_count}, nearby_nontree={nearby_nontree}, 紧凑比={compactness:.2f}  {gt_str} → {reason}")

                if len(cluster) < 50:
                    if z_range < 0.6:
                        pending_floating.append(cluster)
                        if debug_clustering:
                            log.info(f"    ↳ 高度不足0.6m({z_range:.2f}m)，合并到最近聚类")
                    else:
                        split_clusters.append(cluster)
                    continue

                n_gt = 0
                if gt_labels is not None:
                    n_gt = len(unique_gt_arr)
                angles = None
                if offset_logits is not None:
                    cluster_offset_np = offset_logits[cluster].cpu().numpy()
                    offset_pos_np = cluster_pos_np + cluster_offset_np
                    dx, dy = cluster_offset_np[:, 0], cluster_offset_np[:, 1]
                    angles = np.arctan2(dy, dx)
                    offset_mags = np.linalg.norm(cluster_offset_np[:, :2], axis=1)

                did_split = False
                split_sub_clusters = []

                ss_slice_step = self.opt.get("cluster9_small_slice_step", 0.2)
                ss_xy_eps = self.opt.get("cluster9_small_slice_xy_eps", 0.4)
                ss_min_slice_pts = self.opt.get("cluster9_small_min_slice_pts", 4)
                ss_center_eps = self.opt.get("cluster9_small_center_eps", 0.5)
                ss_center_min_samples = self.opt.get("cluster9_small_center_min_samples", 2)
                ss_min_center_dist = self.opt.get("cluster9_small_min_center_dist", 0.5)
                ss_min_peak_slices = self.opt.get("cluster9_small_min_peak_slices", 2)
                ss_min_peak_centers = self.opt.get("cluster9_small_min_peak_centers", 4)

                z_min = cluster_pos_np[:, 2].min()
                z_max = cluster_pos_np[:, 2].max()
                cluster_xy = cluster_pos_np[:, :2]

                x_ptp = cluster_pos_np[:, 0].ptp()
                y_ptp = cluster_pos_np[:, 1].ptp()
                bottom_area = x_ptp * y_ptp
                if debug_clustering:
                    log.info(f"[底部面积] 聚类{i}: {bottom_area:.3f}m² (X={x_ptp:.3f}m, Y={y_ptp:.3f}m)")

                slice_start = z_min + 0.3
                slice_step = 0.5
                slice_z_values = np.arange(slice_start, min(slice_start + 4 * slice_step, z_max), slice_step)
                slice_half = slice_step / 2
                multi_peak_slices = []
                all_peak_centers = []
                center_labels = None
                min_center_dist = 0.0

                if len(slice_z_values) >= 1:
                    from sklearn.cluster import DBSCAN

                    for sz in slice_z_values:
                        z_mask = (cluster_pos_np[:, 2] >= sz - slice_half) & \
                                 (cluster_pos_np[:, 2] < sz + slice_half)
                        n_in = z_mask.sum()
                        if n_in < 3:
                            continue

                        db = DBSCAN(eps=0.5, min_samples=2).fit(cluster_xy[z_mask])
                        labels = db.labels_
                        unique_labels = sorted(set(labels) - {-1})

                        if len(unique_labels) >= 2:
                            centers = []
                            for lbl in unique_labels:
                                m = labels == lbl
                                centers.append(cluster_xy[z_mask][m].mean(0))
                            multi_peak_slices.append({
                                'z': sz, 'n': n_in,
                                'n_clusters': len(unique_labels),
                                'centers': centers
                            })
                            all_peak_centers.extend(centers)

                    if len(multi_peak_slices) >= 1 and len(all_peak_centers) >= 2:
                        bottom_zm = cluster_pos_np[:, 2].min()
                        bottom_mask = (cluster_pos_np[:, 2] >= bottom_zm) & \
                                      (cluster_pos_np[:, 2] < bottom_zm + slice_step)
                        bottom_xy = cluster_xy[bottom_mask]
                        bottom_ok = False
                        if len(bottom_xy) >= 6:
                            bottom_db = DBSCAN(eps=0.2, min_samples=3).fit(bottom_xy)
                            unique_bottom = sorted(set(bottom_db.labels_) - {-1})
                            valid_groups = sum(1 for lbl in unique_bottom if (bottom_db.labels_ == lbl).sum() >= 4)
                            if valid_groups >= 2:
                                bottom_ok = True

                        if bottom_ok:
                            circle_centers = []
                            for lbl in unique_bottom:
                                m = bottom_db.labels_ == lbl
                                pts = bottom_xy[m]
                                if len(pts) >= 4:
                                    cx, cy, r = self._fit_circle_least_squares(pts)
                                    circle_centers.append((cx, cy))
                            if len(circle_centers) >= 2:
                                circle_arr = np.array(circle_centers)
                                all_assign = np.full(len(cluster), -1)
                                for p in range(len(cluster)):
                                    dists = np.linalg.norm(cluster_xy[p] - circle_arr, axis=1)
                                    all_assign[p] = int(np.argmin(dists))
                                sub_list = []
                                for tid in range(len(circle_centers)):
                                    mask = all_assign == tid
                                    if mask.sum() >= 10:
                                        sub_list.append(cluster[mask])
                                if len(sub_list) >= 2:
                                    did_split = True
                                    split_sub_clusters = sub_list
                                    center_dist = np.linalg.norm(circle_arr[0] - circle_arr[1])
                                    min_center_dist = center_dist
                                    if debug_clustering:
                                        log.info(f"[切片分离] ✓ 聚类{i}: {len(cluster)}点→{len(sub_list)}个子簇, "
                                               f"圆心距={center_dist:.2f}m, "
                                               f"圆心1=({circle_centers[0][0]:.3f},{circle_centers[0][1]:.3f}), "
                                               f"圆心2=({circle_centers[1][0]:.3f},{circle_centers[1][1]:.3f})")

                if did_split:
                    self._fit_circles_and_viz(
                        cluster=cluster, i=i,
                        cluster_pos_np=cluster_pos_np, cluster_xy=cluster_xy,
                        cluster_offset_np=cluster_offset_np if offset_logits is not None else None,
                        offset_pos_np=offset_pos_np if offset_logits is not None else None,
                        cluster_gt_arr=cluster_gt_arr,
                        gt_labels=gt_labels, gt_str=gt_str,
                        slice_z_values=slice_z_values,
                        multi_peak_slices=multi_peak_slices,
                        all_peak_centers=all_peak_centers,
                        center_labels=center_labels,
                        split_sub_clusters=split_sub_clusters,
                        min_center_dist=min_center_dist,
                        ss_slice_step=ss_slice_step,
                        did_split=did_split,
                    )

                if did_split:
                    sizes = [len(sc) for sc in split_sub_clusters]
                    if min(sizes) < max(sizes) / 10:
                        did_split = False
                        if debug_clustering:
                            log.info(f"  ↳ 子聚类大小差异过大({min(sizes)} vs {max(sizes)})，放弃分割")
                if did_split:
                    split_clusters.extend(split_sub_clusters)
                else:
                    split_clusters.append(cluster)

                if debug_clustering:
                    from scipy.spatial.distance import pdist
                    xy_range = max(cluster_pos_np[:,0].max()-cluster_pos_np[:,0].min(),
                                  cluster_pos_np[:,1].max()-cluster_pos_np[:,1].min())
                    z_range = cluster_pos_np[:,2].max() - cluster_pos_np[:,2].min()
                    orig_xy_dists = pdist(cluster_pos_np[:, :2], metric='euclidean')
                    offset_xy_dists = pdist(offset_pos_np[:, :2], metric='euclidean') if angles is not None else None

                    angle_analysis = ""
                    if angles is not None and cluster_gt_arr is not None and n_gt >= 2:
                        gt_ids = [g for g in np.unique(cluster_gt_arr[cluster_gt_arr > 0]) if g > 0]
                        all_parts = []
                        for gi, gid_a in enumerate(gt_ids):
                            mask_a = cluster_gt_arr == gid_a
                            if mask_a.sum() < 3: continue
                            ang_a = angles[mask_a]
                            mean_ang_a = np.arctan2(np.mean(np.sin(ang_a)), np.mean(np.cos(ang_a)))
                            for gid_b in gt_ids[gi+1:]:
                                mask_b = cluster_gt_arr == gid_b
                                if mask_b.sum() < 3: continue
                                ang_b = angles[mask_b]
                                mean_ang_b = np.arctan2(np.mean(np.sin(ang_b)), np.mean(np.cos(ang_b)))
                                ang_diff_val = np.degrees(abs(mean_ang_a - mean_ang_b))
                                ang_diff_val = min(ang_diff_val, 360 - ang_diff_val)
                                mag_ratio = offset_mags[mask_a].mean() / (offset_mags[mask_b].mean() + 1e-8)
                                orig_center = np.linalg.norm(cluster_pos_np[mask_a].mean(0)[:2] - cluster_pos_np[mask_b].mean(0)[:2])
                                offset_center = np.linalg.norm(offset_pos_np[mask_a].mean(0)[:2] - offset_pos_np[mask_b].mean(0)[:2])
                                all_parts.append(f"T{gid_a}↔T{gid_b}: 角差={ang_diff_val:.1f}°, "
                                               f"幅值比={mag_ratio:.2f}, "
                                               f"中心距={orig_center:.2f}→{offset_center:.2f}m")
                        if all_parts:
                            angle_analysis = "  " + " | ".join(all_parts)

                    log.info(f"[小聚类分析] 小聚类{i}: {len(cluster)}点, "
                            f"XY={xy_range:.2f}m, Z={z_range:.2f}m, "
                            f"origXY={orig_xy_dists.mean():.2f}m"
                            f"{f', offXY={offset_xy_dists.mean():.2f}m' if angles is not None else ''}"
                            f"  GT: {gt_str if gt_labels is not None else '无'}{angle_analysis}")

        if large_clusters:
            _peak_method = self.opt.get("cluster7_peak_detection_method", "knn")
            log.info(f"[DEBUG] peak_detection_method from config: {_peak_method}")

            self._leaf_bone_map = {}

            slice_params = {
                'min_size_to_check': self.opt.get("cluster7_slice_min_size", 50),
                'slice_step': self.opt.get("cluster7_slice_step", 0.3),
                'min_peak_distance': self.opt.get("cluster7_slice_min_peak_dist", 0.4),
                'valley_threshold': self.opt.get("cluster7_slice_valley_ratio", 0.3),
                'min_slices_to_confirm': self.opt.get("cluster7_slice_min_confirm", 3),
                'min_cluster_size': min_cluster_size,
                'peak_min_samples': self.opt.get("cluster7_peak_min_samples", 3),
                'global_peak_min_samples': self.opt.get("cluster7_global_peak_min_samples", 1),
                'peak_balance_ratio': self.opt.get("cluster7_peak_balance_ratio", 0.15),
                'debug_clustering': debug_clustering,
                'disable_original_pos': self.opt.get("disable_original_pos", False),
                'peak_detection_method': self.opt.get("cluster7_peak_detection_method", "knn"),
                'kde_bandwidth': self.opt.get("kde_bandwidth", 0.3),
                'kde_min_points': self.opt.get("kde_min_points", 30),
                'peak_dbscan_eps': self.opt.get("cluster7_peak_dbscan_eps", 0.4),
                'peak_dbscan_min_samples': self.opt.get("cluster7_peak_dbscan_min_samples", 5),
                'peak_knn_k': self.opt.get("cluster7_peak_knn_k", 20),
                'save_cluster_data': self.opt.get("save_cluster_data", False),
                'disable_slice_visualization': self.opt.get("disable_slice_visualization", False),
                'visualize_all_clusters': self.opt.get("visualize_all_clusters", False),
                'visualize_cluster_ids': self.opt.get("visualize_cluster_ids", []),
                'build_skeleton_from_base': self.opt.get("cluster9_enable_base_skeleton", False),
                'skeleton_dz': self.opt.get("cluster9_skeleton_dz", 0.6),
                'skeleton_radius': self.opt.get("cluster9_skeleton_radius", 0.5),
                'skeleton_dbscan_eps': self.opt.get("cluster9_skeleton_dbscan_eps", 0.25),
                'skeleton_dbscan_min_samples': self.opt.get("cluster9_skeleton_dbscan_min_samples", 3),
                'skeleton_max_empty_layers': self.opt.get("cluster9_skeleton_max_empty_layers", 6),
                'skeleton_start_tolerance': self.opt.get("cluster9_skeleton_start_tolerance", 10),
                'skeleton_fullres_up': self.opt.get("cluster9_skeleton_fullres_up", 4.0),
                'skeleton_merge_trunk': self.opt.get("skeleton_merge_trunk", False),
                'skeleton_merge_eps': self.opt.get("skeleton_merge_eps", 0.5),
                'skeleton_merge_start_alt': self.opt.get("skeleton_merge_start_alt", 2.0),
            }

            if debug_clustering:
                log.info(f"[切片分离] 启动，检查 {len(large_clusters)} 个大聚类，参数: "
                         f"min_size={slice_params['min_size_to_check']}, "
                         f"step={slice_params['slice_step']}, "
                         f"peak_dist={slice_params['min_peak_distance']}, "
                         f"valley_ratio={slice_params['valley_threshold']}, "
                         f"min_confirm={slice_params['min_slices_to_confirm']}, "
                         f"peak_min_samples={slice_params['peak_min_samples']}, "
                         f"global_peak_min_samples={slice_params['global_peak_min_samples']}, "
                         f"peak_balance_ratio={slice_params['peak_balance_ratio']}, "
                         f"peak_detection={slice_params['peak_detection_method']}, "
                         f"kde_bw={slice_params['kde_bandwidth']}, "
                         f"dbscan_eps={slice_params['peak_dbscan_eps']}")

            total_slice_splits = 0
            visualize_all = slice_params.get('visualize_all_clusters', False)
            for i, cluster in enumerate(large_clusters):
                result_clusters, split_count = self._split_single_cluster_recursive(
                    cluster, i, pos, offset_logits, embed_logits, gt_labels, slice_params, tree_id_mapping, depth=0,
                    original_pos=original_pos, origin_id=origin_id, save_visualization=visualize_all
                )
                split_clusters.extend(result_clusters)
                total_slice_splits += split_count

            if debug_clustering:
                log.info(f"[切片分离] 共分割 {total_slice_splits} 次，输出 {len(split_clusters)} 个聚类")

        if pending_floating and split_clusters:
            merge_centers = torch.stack([pos[c].mean(dim=0) for c in split_clusters])
            merge_dist_threshold = 999.0
            merged_count = 0
            for fc in pending_floating:
                fc_center = pos[fc].mean(dim=0)
                dists = torch.norm(merge_centers - fc_center, dim=1)
                nearest_dist = dists.min().item()
                nearest_idx = dists.argmin().item()
                if nearest_dist < merge_dist_threshold:
                    split_clusters[nearest_idx] = torch.cat([split_clusters[nearest_idx], fc])
                    merged_count += 1
                    if debug_clustering:
                        log.info(f"  [悬浮合并] {len(fc)}点 → 聚类{nearest_idx}(距离{nearest_dist:.2f}m)")
                else:
                    if debug_clustering:
                        log.info(f"  [悬浮丢弃] {len(fc)}点: 最近聚类距离{nearest_dist:.2f}m > {merge_dist_threshold}m，丢弃")
            if debug_clustering and merged_count > 0:
                log.info(f"[悬浮合并] 完成: {merged_count}个悬浮聚类合并到最近聚类")

        return split_clusters

    def _save_small_cluster_viz(self, cluster, i, cluster_pos_np, cluster_xy,
                                 cluster_gt_arr, gt_labels, gt_str,
                                 slice_z_values, multi_peak_slices,
                                 all_peak_centers, center_labels,
                                 split_sub_clusters, min_center_dist,
                                 ss_slice_step, n_slices, did_split):
        try:
            if n_slices == 0:
                return

            import matplotlib.pyplot as plt
            import matplotlib.cm as cm

            viz_dir = os.path.join(os.path.dirname(self.opt.get('checkpoint_dir', '.')), 'viz_small_slices')
            os.makedirs(viz_dir, exist_ok=True)

            n_cols = min(4, n_slices)
            n_rows = (n_slices + n_cols - 1) // n_cols + 1
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
            if n_slices == 1 and n_rows == 1:
                axes = np.array([[axes]])
            elif n_rows == 1:
                axes = axes.reshape(1, -1)
            elif n_cols == 1:
                axes = axes.reshape(-1, 1)

            slice_half = ss_slice_step / 2

            ax_res = axes[-1, 0] if n_cols == 1 else axes[-1, n_cols // 2]
            for col in range(n_cols):
                axes[-1, col].axis('off')

            for si, sz_val in enumerate(slice_z_values):
                row = si // n_cols
                col = si % n_cols
                ax = axes[row, col]

                z_mask = (cluster_pos_np[:, 2] >= sz_val - slice_half) & \
                         (cluster_pos_np[:, 2] < sz_val + slice_half)
                slice_xy = cluster_xy[z_mask]
                n_pts = slice_xy.shape[0]

                if gt_labels is not None and n_pts > 0:
                    slice_gt = cluster_gt_arr[z_mask]
                    unique_gts = np.unique(slice_gt[slice_gt > 0])
                    if len(unique_gts) > 0:
                        colors = cm.tab20(np.linspace(0, 1, 20))
                        for gid in unique_gts:
                            m = slice_gt == gid
                            label = f'Tree{int(gid)}' if si == 0 else None
                            ax.scatter(slice_xy[m, 0], slice_xy[m, 1],
                                     c=[colors[int(gid) % 20]], s=6, alpha=0.7, label=label)
                    if (slice_gt == 0).any():
                        ax.scatter(slice_xy[slice_gt == 0, 0], slice_xy[slice_gt == 0, 1],
                                  c='gray', s=4, alpha=0.3, label='noGT' if si == 0 else None)
                else:
                    ax.scatter(slice_xy[:, 0], slice_xy[:, 1], c='blue', s=4, alpha=0.5)

                peak_centers_this = [ms['centers'] for ms in multi_peak_slices
                                     if abs(ms['z'] - sz_val) < ss_slice_step/2]
                for centers in peak_centers_this:
                    for c in centers:
                        ax.plot(c[0], c[1], 'c*', markersize=12, markeredgewidth=1, markeredgecolor='k')

                n_peaks = sum(len(ms['centers']) for ms in multi_peak_slices
                              if abs(ms['z'] - sz_val) < ss_slice_step/2)
                ax.set_title(f'z={sz_val:.1f}m  {n_pts}pts  {n_peaks}peaks', fontsize=9)
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')

            remaining = n_rows * n_cols - n_slices
            if remaining > 0:
                for si in range(n_slices, n_rows * n_cols):
                    r = si // n_cols
                    c = si % n_cols
                    axes[r, c].axis('off')

            ax_res.axis('on')
            if split_sub_clusters:
                tree_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
                for tid, sub_c in enumerate(split_sub_clusters):
                    sub_c_np = sub_c.cpu().numpy()
                    local_mask = np.isin(cluster.cpu().numpy(), sub_c_np)
                    ax_res.scatter(cluster_xy[local_mask, 0], cluster_xy[local_mask, 1],
                                  s=12, color=tree_colors[tid % len(tree_colors)],
                                  alpha=0.7, label=f'S{tid+1} ({local_mask.sum()}pts)')
                if center_labels is not None and len(all_peak_centers) > 0:
                    centers_arr = np.array(all_peak_centers)
                    for lbl in sorted(set(center_labels) - {-1}):
                        m = center_labels == lbl
                        ax_res.scatter(centers_arr[m, 0], centers_arr[m, 1],
                                     marker='x', s=80, color='k', linewidths=2)
                ax_res.set_title(f'Split: {len(split_sub_clusters)} sub-clusters', fontsize=10)
                ax_res.legend(fontsize=7)
            else:
                n_peaks_total = len(all_peak_centers)
                n_multi = len(multi_peak_slices)
                ax_res.text(0.5, 0.5, f'NOT split\n{n_multi}/{n_slices} multi-peak\n{n_peaks_total} peak centers',
                          transform=ax_res.transAxes, fontsize=10, ha='center', va='center')
                ax_res.set_title('No Split', fontsize=10)
            ax_res.grid(True, alpha=0.3)
            ax_res.set_aspect('equal')

            status = 'SPLIT' if did_split else 'NO_SPLIT'
            fig.suptitle(f'Cluster{i}: {len(cluster)}pts  GT: {gt_str if gt_labels is not None else "无"}  '
                       f'dist={min_center_dist:.2f}m [{status}]',
                       fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(viz_dir, f'small_cluster_{i}_{len(cluster)}pts_{status}.png'),
                       dpi=150, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            log.warning(f"[小聚类可视化] 保存失败: {e}")

    def _fit_circle_least_squares(self, pts):
        x, y = pts[:, 0], pts[:, 1]
        A = np.column_stack([x, y, np.ones_like(x)])
        b_vec = -(x**2 + y**2)
        abc, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
        a, b, c = abc
        cx = -a / 2
        cy = -b / 2
        r = np.sqrt(max(0, cx**2 + cy**2 - c))
        return cx, cy, r

    def _fit_circles_and_viz(self, cluster, i, cluster_pos_np, cluster_xy,
                              cluster_offset_np, offset_pos_np,
                              cluster_gt_arr, gt_labels, gt_str,
                              slice_z_values, multi_peak_slices,
                              all_peak_centers, center_labels,
                              split_sub_clusters, min_center_dist,
                              ss_slice_step, did_split):
        try:
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm

            z_min = cluster_pos_np[:, 2].min()
            slice_half = ss_slice_step / 2
            viz_dir = os.path.join(os.path.dirname(self.opt.get('checkpoint_dir', '.')), 'viz_small_slices')
            os.makedirs(viz_dir, exist_ok=True)

            lowest_mask = (cluster_pos_np[:, 2] >= z_min) & \
                          (cluster_pos_np[:, 2] < z_min + ss_slice_step)
            lowest_xy = cluster_xy[lowest_mask]
            lowest_gt = cluster_gt_arr[lowest_mask] if gt_labels is not None else None

            circle_results = []
            if len(lowest_xy) >= 6:
                from sklearn.cluster import DBSCAN
                db = DBSCAN(eps=0.2, min_samples=3).fit(lowest_xy)
                labels = db.labels_
                unique_labels = sorted(set(labels) - {-1})
                for lbl in unique_labels:
                    m = labels == lbl
                    group_pts = lowest_xy[m]
                    if len(group_pts) >= 4:
                        cx, cy, r = self._fit_circle_least_squares(group_pts)
                        circle_results.append({
                            'label': lbl,
                            'center': (cx, cy),
                            'radius': r,
                            'n_pts': len(group_pts),
                            'pts': group_pts,
                            'gt': lowest_gt[m] if lowest_gt is not None else None,
                        })
                        log.info(f"[圆拟合] 聚类{i} 组{lbl}: 中心=({cx:.3f},{cy:.3f}), 半径={r:.3f}m, {len(group_pts)}点")

            n_slices = len(slice_z_values)
            if n_slices == 0:
                fig, ax_res = plt.subplots(1, 1, figsize=(6, 5))
                axes = np.array([[ax_res]])
                n_cols = 1
                n_rows = 1
            else:
                n_cols = min(4, max(1, n_slices))
                n_rows = (n_slices + n_cols - 1) // n_cols + 1
                fig, axes_plt = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
                if n_slices == 1 and n_rows == 1:
                    axes = np.array([[axes_plt]])
                elif n_rows == 1:
                    axes = axes_plt.reshape(1, -1)
                elif n_cols == 1:
                    axes = axes_plt.reshape(-1, 1)
                else:
                    axes = axes_plt

                ax_res = axes[-1, 0] if n_cols == 1 else axes[-1, n_cols // 2]
                for col in range(n_cols):
                    axes[-1, col].axis('off')

            for si, sz_val in enumerate(slice_z_values):
                row = si // n_cols
                col = si % n_cols
                ax = axes[row, col]

                z_mask = (cluster_pos_np[:, 2] >= sz_val - slice_half) & \
                         (cluster_pos_np[:, 2] < sz_val + slice_half)
                slice_xy = cluster_xy[z_mask]
                n_pts = slice_xy.shape[0]

                if gt_labels is not None and n_pts > 0:
                    slice_gt = cluster_gt_arr[z_mask]
                    unique_gts = np.unique(slice_gt[slice_gt > 0])
                    if len(unique_gts) > 0:
                        colors = cm.tab20(np.linspace(0, 1, 20))
                        for gid in unique_gts:
                            m = slice_gt == gid
                            label = f'Tree{int(gid)}' if si == 0 else None
                            ax.scatter(slice_xy[m, 0], slice_xy[m, 1],
                                     c=[colors[int(gid) % 20]], s=6, alpha=0.7, label=label)
                    if (slice_gt == 0).any():
                        ax.scatter(slice_xy[slice_gt == 0, 0], slice_xy[slice_gt == 0, 1],
                                  c='gray', s=4, alpha=0.3)
                else:
                    ax.scatter(slice_xy[:, 0], slice_xy[:, 1], c='blue', s=4, alpha=0.5)

                peak_centers_this = [ms['centers'] for ms in multi_peak_slices
                                     if abs(ms['z'] - sz_val) < ss_slice_step/2]
                for centers in peak_centers_this:
                    for c in centers:
                        ax.plot(c[0], c[1], 'c*', markersize=12, markeredgewidth=1, markeredgecolor='k')

                if si == 0 and circle_results:
                    theta = np.linspace(0, 2*np.pi, 100)
                    circle_colors = ['#e41a1c', '#377eb8', '#4daf4a']
                    for ci, cr in enumerate(circle_results):
                        cc = circle_colors[ci % len(circle_colors)]
                        cx, cy, r = cr['center'][0], cr['center'][1], cr['radius']
                        circ_x = cx + r * np.cos(theta)
                        circ_y = cy + r * np.sin(theta)
                        ax.plot(circ_x, circ_y, '-', color=cc, linewidth=2.5,
                               label=f'Circle{ci+1} r={r:.2f}m')
                        ax.plot(cx, cy, '+', color=cc, markersize=14, markeredgewidth=3,
                               label=f'Center{ci+1} ({cx:.2f},{cy:.2f})')

                n_peaks = sum(len(ms['centers']) for ms in multi_peak_slices
                              if abs(ms['z'] - sz_val) < ss_slice_step/2)
                ax.set_title(f'z={sz_val:.1f}m  {n_pts}pts  {n_peaks}peaks', fontsize=9)
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')

            remaining = n_rows * n_cols - n_slices
            if remaining > 0:
                for si in range(n_slices, n_rows * n_cols):
                    r = si // n_cols
                    c = si % n_cols
                    axes[r, c].axis('off')

            if n_slices == 0 and circle_results and len(lowest_xy) > 0:
                if lowest_gt is not None:
                    unique_gts = np.unique(lowest_gt[lowest_gt > 0])
                    if len(unique_gts) > 0:
                        colors = cm.tab20(np.linspace(0, 1, 20))
                        for gid in unique_gts:
                            m = lowest_gt == gid
                            ax_res.scatter(lowest_xy[m, 0], lowest_xy[m, 1],
                                         c=[colors[int(gid) % 20]], s=10, alpha=0.8,
                                         label=f'Tree{int(gid)}')
                    if (lowest_gt == 0).any():
                        ax_res.scatter(lowest_xy[lowest_gt == 0, 0], lowest_xy[lowest_gt == 0, 1],
                                      c='gray', s=6, alpha=0.3)
                else:
                    ax_res.scatter(lowest_xy[:, 0], lowest_xy[:, 1], c='blue', s=6, alpha=0.5)
                theta = np.linspace(0, 2*np.pi, 100)
                cc_viz = ['#e41a1c', '#377eb8', '#4daf4a']
                for ci, cr in enumerate(circle_results):
                    cc = cc_viz[ci % len(cc_viz)]
                    cx, cy, r = cr['center'][0], cr['center'][1], cr['radius']
                    ax_res.plot(cx + r*np.cos(theta), cy + r*np.sin(theta), '-', color=cc, linewidth=2.5,
                               label=f'Circle{ci+1} r={r:.2f}m')
                    ax_res.plot(cx, cy, '+', color=cc, markersize=14, markeredgewidth=3,
                               label=f'Center{ci+1} ({cx:.2f},{cy:.2f})')
                ax_res.legend(fontsize=8)
                ax_res.set_title('Bottom Slice DBSCAN + Circle Fit', fontsize=10)
                ax_res.set_xlabel('X (m)')
                ax_res.set_ylabel('Y (m)')
                ax_res.grid(True, alpha=0.3)
                ax_res.set_aspect('equal')

            ax_res.axis('on')
            info_lines = [f'Lowest slice: {len(lowest_xy)}pts']
            if circle_results:
                info_lines.append(f'Circles found: {len(circle_results)}')
                for ci, cr in enumerate(circle_results):
                    cx, cy, r = cr['center'][0], cr['center'][1], cr['radius']
                    gt_str_local = ""
                    if cr['gt'] is not None:
                        gt_u = np.unique(cr['gt'][cr['gt'] > 0])
                        if len(gt_u) > 0:
                            gt_str_local = f" GT={','.join([str(int(g)) for g in gt_u])}"
                    info_lines.append(f'  Circle{ci+1}: center=({cx:.3f},{cy:.3f}) r={r:.3f}m{gt_str_local}')
                if len(circle_results) == 2:
                    d = np.linalg.norm(np.array(circle_results[0]['center']) - np.array(circle_results[1]['center']))
                    info_lines.append(f'  Center dist: {d:.3f}m')
            else:
                info_lines.append('  No circles fitted')

            ax_res.text(0.05, 0.95, '\n'.join(info_lines),
                       transform=ax_res.transAxes, fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
            ax_res.set_title(f'Circle Fit - Cluster{i}', fontsize=10)
            ax_res.grid(True, alpha=0.3)
            ax_res.set_aspect('equal')

            if circle_results and len(circle_results) >= 2:
                ax_hist = axes[-1, -1] if n_cols >= 2 else axes[-1, 0]
                if ax_hist != ax_res:
                    ax_hist.axis('on')
                    ax_hist.clear()
                    gt_counts = {}
                    for ci, cr in enumerate(circle_results):
                        if cr['gt'] is not None:
                            for g in np.unique(cr['gt'][cr['gt'] > 0]):
                                g = int(g)
                                n_in = (cr['gt'] == g).sum()
                                gt_counts[f'C{ci+1}-T{g}'] = n_in
                    if gt_counts:
                        labels_h = list(gt_counts.keys())
                        values_h = list(gt_counts.values())
                        colors_h = [circle_colors[i % len(circle_colors)] if 'C1' in l else circle_colors[1] for i, l in enumerate(labels_h)]
                        ax_hist.bar(range(len(labels_h)), values_h, color=colors_h, alpha=0.7)
                        ax_hist.set_xticks(range(len(labels_h)))
                        ax_hist.set_xticklabels(labels_h, fontsize=7, rotation=30)
                        ax_hist.set_ylabel('Points')
                        ax_hist.set_title('Circle-GT Distribution', fontsize=9)

            fig.suptitle(f'Cluster{i}: {len(cluster)}pts  GT: {gt_str}  '
                       f'step={ss_slice_step}m',
                       fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(viz_dir, f'small_cluster_{i}_{len(cluster)}pts_circle.png'),
                       dpi=150, bbox_inches='tight')
            plt.close(fig)

        except Exception as e:
            log.warning(f"[圆拟合可视化] 失败: {e}")
            import traceback
            log.warning(traceback.format_exc())
            circle_results = []

        return [cr['center'] for cr in circle_results]

    def _kde_peak_detection(self, points_2d, bandwidth=0.3, grid_resolution=100,
                             min_peak_distance=5, min_peak_density=0.01, debug=False):
        if len(points_2d) < 2:
            return [], None

        try:
            x_min, x_max = points_2d[:, 0].min() - 0.5, points_2d[:, 0].max() + 0.5
            y_min, y_max = points_2d[:, 1].min() - 0.5, points_2d[:, 1].max() + 0.5

            if x_max - x_min < 0.1 or y_max - y_min < 0.1:
                return [], None

            xx, yy = np.mgrid[x_min:x_max:complex(0, grid_resolution),
                              y_min:y_max:complex(0, grid_resolution)]
            grid_coords = np.vstack([xx.ravel(), yy.ravel()])

            kde = gaussian_kde(points_2d.T, bw_method=bandwidth)
            density = kde(grid_coords).reshape(xx.shape)

            density_normalized = density / (density.max() + 1e-10)

            peaks = peak_local_max(density_normalized, min_distance=min_peak_distance,
                                   threshold_abs=min_peak_density, exclude_border=False)

            peak_positions = []
            min_peak_points = 20
            for py, px in peaks:
                x = x_min + (x_max - x_min) * px / (grid_resolution - 1)
                y = y_min + (y_max - y_min) * py / (grid_resolution - 1)
                peak_radius = min_peak_distance / grid_resolution * (x_max - x_min + y_max - y_min) / 2
                peak_radius = max(peak_radius, 0.3)
                distances = np.sqrt((points_2d[:, 0] - x)**2 + (points_2d[:, 1] - y)**2)
                nearby_points = (distances < peak_radius).sum()
                if nearby_points >= min_peak_points:
                    peak_density = density_normalized[py, px]
                    peak_positions.append((x, y, peak_density))

            if debug and len(peak_positions) > 0:
                log.info(f"[KDE] 检测到{len(peak_positions)}个峰值: {[(round(p[0],2), round(p[1],2), round(p[2],3)) for p in peak_positions[:5]]}")

            return peak_positions, density_normalized

        except Exception as e:
            if debug:
                log.warning(f"[KDE] 峰值检测失败: {e}")
            return [], None

    def _is_ring_shape(self, cluster_xy, hole_ratio=0.25, max_rel_residual=0.3,
                       hole_pt_ratio=0.15, sector_coverage_thresh=0.6, n_sectors=12,
                       min_points=20, debug=False):
        if len(cluster_xy) < min_points:
            if debug:
                log.info(f"[环状检测] 点数不足: {len(cluster_xy)} < {min_points}")
            return False

        x, y = cluster_xy[:, 0], cluster_xy[:, 1]
        try:
            A_mat = np.column_stack([x, y, np.ones(len(x))])
            b_vec = -(x ** 2 + y ** 2)
            sol = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]
            cx, cy = -sol[0] / 2, -sol[1] / 2
            R = np.sqrt(max(sol[0] ** 2 + sol[1] ** 2 - 4 * sol[2], 0)) / 2
        except Exception:
            return False

        if R < 0.12:
            if debug:
                log.info(f"[环状检测] 拟合半径太小: R={R:.3f}")
            return False

        dists = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        residual = np.abs(dists - R)
        median_residual = np.median(residual)
        rel_residual = median_residual / R
        if rel_residual >= max_rel_residual:
            if debug:
                log.info(f"[环状检测] 残差过大(团块而非环形): med_res={median_residual:.3f}, "
                         f"rel={rel_residual:.3f} >= {max_rel_residual}, R={R:.3f}")
            return False

        r_hole = R * hole_ratio
        n_hole = (dists < r_hole).sum()
        hole_pt_ratio_actual = n_hole / len(cluster_xy)
        if hole_pt_ratio_actual >= hole_pt_ratio:
            if debug:
                log.info(f"[环状检测] 圆心非空洞: n_hole={n_hole}/{len(cluster_xy)} "
                         f"={hole_pt_ratio_actual:.2f} >= {hole_pt_ratio}, R={R:.3f}")
            return False

        ring_band = residual < R * 0.3
        ring_pts = cluster_xy[ring_band]
        if len(ring_pts) < 10:
            if debug:
                log.info(f"[环状检测] 圆周带点数不足: {len(ring_pts)}")
            return False
        angles = np.arctan2(ring_pts[:, 1] - cy, ring_pts[:, 0] - cx)
        sector_idx = ((angles / (2 * np.pi)) % 1.0 * n_sectors).astype(int)
        coverage = len(np.unique(sector_idx)) / n_sectors

        if coverage < sector_coverage_thresh:
            if debug:
                log.info(f"[环状检测] 覆盖不足(非完整环): coverage={coverage:.2f} < {sector_coverage_thresh}, "
                         f"R={R:.3f}, med_res={median_residual:.3f}(rel={rel_residual:.2f})")
            return False

        if debug:
            log.info(f"[环状检测] 判定为环状: R={R:.3f}, med_res={median_residual:.3f}(rel={rel_residual:.2f}), "
                     f"n_hole={n_hole}({hole_pt_ratio_actual:.2f}), coverage={coverage:.2f}")
        return True

    def _split_single_cluster_recursive(self, cluster, cluster_idx, pos, offset_logits,
                                          embed_logits, gt_labels, slice_params, tree_id_mapping=None, depth=0,
                                          save_visualization=False, skip_size_check=False,
                                          original_pos=None, origin_id=None, parent_split=None, inherited_peaks=None,
                                          ws_region=None):
        indent = "  " * depth
        debug_clustering = slice_params.get('debug_clustering', False)

        def _format_gt_id(gt_id):
            if tree_id_mapping and isinstance(tree_id_mapping, dict) and int(gt_id) in tree_id_mapping:
                return f"Tree{tree_id_mapping[int(gt_id)]}"
            return f"Tree{int(gt_id)}"
        min_size_to_check = slice_params['min_size_to_check']
        min_cluster_size = slice_params['min_cluster_size']
        from scipy.stats import gaussian_kde
        from scipy.ndimage import maximum_filter

        slice_step = slice_params['slice_step']
        min_peak_distance = slice_params['min_peak_distance']
        valley_threshold = slice_params['valley_threshold']
        min_slices_to_confirm = slice_params['min_slices_to_confirm']
        peak_min_samples = slice_params['peak_min_samples']
        global_peak_min_samples = slice_params['global_peak_min_samples']

        cluster_size = len(cluster)
        if cluster_size < 100:
            peak_min_samples = min(peak_min_samples, 3)
            min_peak_distance = min(min_peak_distance, 0.3)

        if not skip_size_check and len(cluster) < min_size_to_check:
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        cluster_pos = pos[cluster]

        if slice_params.get('save_cluster_data', False):
            try:
                import os
                _cdir = "cluster_data"
                if not os.path.exists(_cdir):
                    os.makedirs(_cdir)
                _cl_cpu = cluster if not cluster.is_cuda else cluster.cpu()
                _pos_cpu = pos if not pos.is_cuda else pos.cpu()
                _gt_cpu = gt_labels if gt_labels is not None and not gt_labels.is_cuda else (gt_labels.cpu() if gt_labels is not None else None)
                _off_cpu = offset_logits if offset_logits is not None and not offset_logits.is_cuda else (offset_logits.cpu() if offset_logits is not None else None)
                np.savez(
                    os.path.join(_cdir, f"cluster_{cluster_idx}_depth{depth}_{len(cluster)}pts.npz"),
                    cluster_pos=_pos_cpu[_cl_cpu].numpy(),
                    gt_labels=_gt_cpu[_cl_cpu].numpy() if _gt_cpu is not None else None,
                    offset=_off_cpu[_cl_cpu].numpy() if _off_cpu is not None else None,
                    cluster_idx=cluster_idx, depth=depth,
                    slice_step=slice_params.get('slice_step', 0.4),
                    min_peak_distance=slice_params.get('min_peak_distance', 0.4),
                    kde_bandwidth=slice_params.get('kde_bandwidth', 0.3),
                )
                if debug_clustering:
                    log.info(f"{indent}[保存聚类] cluster_{cluster_idx}_depth{depth}_{len(cluster)}pts.npz")
            except Exception as _e:
                if debug_clustering:
                    log.warning(f"{indent}[保存聚类] 失败: {_e}")

        analysis_pos = cluster_pos
        is_orig_cluster_mask = None
        exp_treeid = None
        _disable_expand = slice_params.get('disable_original_pos', False)
        if debug_clustering and original_pos is not None:
            log.info(f"{indent}[原始坐标] disable_original_pos={_disable_expand}")
        if not _disable_expand and original_pos is not None and origin_id is not None:
            try:
                if debug_clustering:
                    log.info(f"{indent}[原始坐标调试] original_pos.shape={original_pos.shape}, origin_id.shape={origin_id.shape}, "
                             f"origin_id.max()={origin_id.max().item() if origin_id.numel() > 0 else 'N/A'}, "
                             f"pos.shape={pos.shape}, cluster.len={len(cluster)}")

                cluster_cpu = cluster if not cluster.is_cuda else cluster.cpu()
                pos_cpu = pos if not pos.is_cuda else pos.cpu()
                orig_pos_cpu = original_pos if not original_pos.is_cuda else original_pos.cpu()
                origin_id_cpu = origin_id if not origin_id.is_cuda else origin_id.cpu()
                raw_downsampled_orig = orig_pos_cpu[origin_id_cpu]
                center_offset = raw_downsampled_orig.mean(dim=0)
                _center_offset = center_offset

                original_centered = orig_pos_cpu - center_offset.unsqueeze(0)

                cluster_centered_all = pos_cpu[cluster_cpu]
                margin = 0.0
                bb_min = cluster_centered_all.min(dim=0).values - margin
                bb_max = cluster_centered_all.max(dim=0).values + margin

                bb_mask = ((original_centered[:, 0] >= bb_min[0]) & (original_centered[:, 0] <= bb_max[0]) &
                           (original_centered[:, 1] >= bb_min[1]) & (original_centered[:, 1] <= bb_max[1]) &
                           (original_centered[:, 2] >= bb_min[2]) & (original_centered[:, 2] <= bb_max[2]))
                bb_indices = torch.where(bb_mask)[0]
                expanded_pos = original_centered[bb_mask]

                if parent_split is not None:
                    expanded_xy = expanded_pos[:, :2]
                    exp_signed_dist = ((expanded_xy[:, 0] - parent_split['mid'][0]) * parent_split['normal'][0] +
                                       (expanded_xy[:, 1] - parent_split['mid'][1]) * parent_split['normal'][1])
                    if parent_split['side'] == 'neg':
                        side_mask = exp_signed_dist < 0
                    else:
                        side_mask = exp_signed_dist >= 0
                    expanded_pos = expanded_pos[side_mask]
                    bb_indices = bb_indices[side_mask]
                    if debug_clustering:
                        log.info(f"{indent}[原始坐标扩展] 切割线过滤: {len(expanded_xy)}→{side_mask.sum().item()}点")
                if ws_region is not None:
                    _exp_xy_np = expanded_pos[:, :2].numpy()
                    _xi = np.clip(np.round((_exp_xy_np[:, 0] - ws_region['x_min']) / (ws_region['x_max'] - ws_region['x_min'] + 1e-10) * (ws_region['grid_size'] - 1)).astype(np.int32), 0, ws_region['grid_size'] - 1)
                    _yi = np.clip(np.round((_exp_xy_np[:, 1] - ws_region['y_min']) / (ws_region['y_max'] - ws_region['y_min'] + 1e-10) * (ws_region['grid_size'] - 1)).astype(np.int32), 0, ws_region['grid_size'] - 1)
                    _region_lab = ws_region['labels'][_yi, _xi]
                    _region_mask = torch.from_numpy(_region_lab == ws_region['label']).to(expanded_pos.device)
                    expanded_pos = expanded_pos[_region_mask]
                    bb_indices = bb_indices[_region_mask]
                    if debug_clustering:
                        log.info(f"{indent}[原始坐标扩展] 分水岭区域过滤: {len(_exp_xy_np)}→{_region_mask.sum().item()}点")

                if len(expanded_pos) > len(cluster) * 2:
                    cluster_orig_set = set(origin_id_cpu[cluster_cpu].tolist())
                    is_orig_cluster_mask = torch.tensor(
                        [idx.item() in cluster_orig_set for idx in bb_indices],
                        dtype=torch.bool
                    )
                    try:
                        _full_res_gt = getattr(self.input, 'full_res_ins_labels', None)
                        if _full_res_gt is not None:
                            _full_res_gt = _full_res_gt if not _full_res_gt.is_cuda else _full_res_gt.cpu()
                            if _full_res_gt.shape[0] == orig_pos_cpu.shape[0]:
                                exp_treeid = _full_res_gt[bb_indices].numpy()
                    except Exception as _ge:
                        exp_treeid = None
                        if debug_clustering:
                            log.info(f"{indent}[原始坐标扩展] GT获取失败: {_ge}")
                    if debug_clustering and exp_treeid is not None:
                        log.info(f"{indent}[原始坐标扩展] 扩展点GT: {len(exp_treeid)}个treeid")
                    analysis_pos = expanded_pos.to(pos.device)
                    if debug_clustering:
                        log.info(f"{indent}[原始坐标扩展] 聚类{cluster_idx}(深度{depth}): {len(cluster)}→{len(expanded_pos)}点")
            except Exception as e:
                if debug_clustering:
                    log.info(f"{indent}[原始坐标扩展] 失败: {e}")

        if slice_params.get('save_cluster_data', False) and analysis_pos.shape[0] != len(cluster):
            try:
                import os
                _cdir = "cluster_data"
                if not os.path.exists(_cdir):
                    os.makedirs(_cdir)
                _ap_cpu = analysis_pos if not analysis_pos.is_cuda else analysis_pos.cpu()
                _ism = None
                if is_orig_cluster_mask is not None:
                    _ism = is_orig_cluster_mask.cpu().numpy() if not is_orig_cluster_mask.is_cuda else is_orig_cluster_mask.cpu().numpy()
                _exp_gt = None
                if exp_treeid is not None:
                    _exp_gt = exp_treeid
                np.savez(
                    os.path.join(_cdir, f"cluster_{cluster_idx}_depth{depth}_analysis.npz"),
                    analysis_pos=_ap_cpu.numpy(),
                    is_orig_mask=_ism,
                    exp_treeid=_exp_gt,
                )
                if debug_clustering:
                    log.info(f"{indent}[保存聚类] 分析坐标 {analysis_pos.shape[0]}点, GT={_exp_gt.shape[0] if _exp_gt is not None else 'N/A'}")
            except Exception as _e:
                if debug_clustering:
                    log.warning(f"{indent}[保存聚类] 分析坐标失败: {_e}")

        cluster_offset = offset_logits[cluster]
        cluster_offset_pos = cluster_pos + cluster_offset

        xy_range = max(analysis_pos[:, 0].max() - analysis_pos[:, 0].min(),
                      analysis_pos[:, 1].max() - analysis_pos[:, 1].min()).item()
        z_range = (analysis_pos[:, 2].max() - analysis_pos[:, 2].min()).item()

        if debug_clustering:
            if analysis_pos.shape[0] != len(cluster):
                log.info(f"{indent}[切片分离] 检查聚类{cluster_idx}(深度{depth}): {len(cluster)}→{analysis_pos.shape[0]}点(扩展), XY={xy_range:.2f}m, Z={z_range:.2f}m")
            else:
                log.info(f"{indent}[切片分离] 检查聚类{cluster_idx}(深度{depth}): {len(cluster)}点, XY={xy_range:.2f}m, Z={z_range:.2f}m")

        if gt_labels is not None and debug_clustering:
            cluster_gt = gt_labels[cluster.cpu()].numpy()
            unique_gt, gt_counts = np.unique(cluster_gt[cluster_gt > 0], return_counts=True)
            if len(unique_gt) > 0:
                gt_info = [(_format_gt_id(gt), int(cnt)) for gt, cnt in sorted(zip(unique_gt, gt_counts), key=lambda x: -x[1])]
                log.info(f"{indent}    [GT分布] 分割前: {gt_info}")

        z_min_full = analysis_pos[:, 2].min().item()
        z_max_full = analysis_pos[:, 2].max().item()
        if depth == 0:
            slice_step = 1.0
            slice_z_values = [z_min_full + 0.3, z_min_full + 0.6, z_min_full + 0.9,
                              z_min_full + 1.2, z_min_full + 1.5, z_min_full + 1.8,
                              z_min_full + 2.1, z_min_full + 2.4, z_min_full + 2.7,
                              z_min_full + 3.0]
            _seg_ids = None
        else:
            slice_step = 1.0
            slice_z_values = [z_min_full + 0.3, z_min_full + 0.6, z_min_full + 0.9,
                              z_min_full + 1.2, z_min_full + 1.5, z_min_full + 1.8,
                              z_min_full + 2.1, z_min_full + 2.4, z_min_full + 2.7,
                              z_min_full + 3.0]
            _seg_ids = None

        if len(slice_z_values) < 5:
            if debug_clustering:
                log.info(f"{indent}[切片分离] 聚类{cluster_idx}: 切片数<5，跳过")
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        slice_separations = []
        slice_debug_info = []
        slice_density_maps = []
        using_expanded = (analysis_pos.shape[0] > len(cluster) * 2)

        def _detect_peaks(xy, z_label, dbg_list):
            peak_detection_method = slice_params.get('peak_detection_method', 'kde')
            peak_dbscan_eps = slice_params.get('peak_dbscan_eps', 0.4)
            peak_dbscan_min_samples = slice_params.get('peak_dbscan_min_samples', 5)

            peaks = []
            density_map = None
            use_kde = (peak_detection_method == 'kde')

            if peak_detection_method == 'dbscan':
                from sklearn.cluster import DBSCAN
                db = DBSCAN(eps=peak_dbscan_eps, min_samples=peak_dbscan_min_samples).fit(xy)
                labels = db.labels_
                unique_labels = set(labels) - {-1}

                for label in unique_labels:
                    mask = labels == label
                    cluster_pts = xy[mask]
                    cx, cy = cluster_pts[:, 0].mean(), cluster_pts[:, 1].mean()
                    count = len(cluster_pts)
                    peaks.append((cx, cy, count))

                x_min, x_max = xy[:, 0].min(), xy[:, 0].max()
                y_min, y_max = xy[:, 1].min(), xy[:, 1].max()

            else:
                from scipy.ndimage import maximum_filter

                x_min, x_max = xy[:, 0].min(), xy[:, 0].max()
                y_min, y_max = xy[:, 1].min(), xy[:, 1].max()

                kde_grid_size = 40
                if len(xy) >= 5:
                    xs = np.linspace(x_min, x_max, kde_grid_size)
                    ys = np.linspace(y_min, y_max, kde_grid_size)
                    X_grid, Y_grid = np.meshgrid(xs, ys)

                    if peak_detection_method == 'knn':
                        from scipy.spatial import cKDTree
                        knn_k = slice_params.get('peak_knn_k', 20)
                        k_d = min(knn_k, max(5, len(xy) - 1))
                        tree = cKDTree(xy)
                        dists, _ = tree.query(np.vstack([X_grid.ravel(), Y_grid.ravel()]).T, k=k_d)
                        r_k = dists[:, -1] + 1e-10
                        density = (k_d / (np.pi * r_k**2)).reshape(X_grid.shape)
                    else:
                        from scipy.stats import gaussian_kde
                        kde_bw = slice_params.get('kde_bandwidth', 0.3)
                        kde = gaussian_kde(xy.T, bw_method=kde_bw)
                        density = kde(np.vstack([X_grid.ravel(), Y_grid.ravel()])).reshape(X_grid.shape)

                    density_map = density / (density.max() + 1e-10)

                    grid_spacing = max((x_max - x_min) / kde_grid_size, (y_max - y_min) / kde_grid_size)
                    neighborhood = max(3, int(min_peak_distance / grid_spacing / 2) * 2 + 1)
                    local_max = (density == maximum_filter(density, size=neighborhood))

                    local_max_density = maximum_filter(density, size=max(neighborhood * 3, 9))
                    density_relative = density / (local_max_density + 1e-10)

                    relative_threshold = 0.5
                    significant_relative = density_relative > relative_threshold
                    kde_threshold_ratio = 0.20
                    kde_threshold = density.max() * kde_threshold_ratio
                    kde_dense_enough = density > kde_threshold
                    peaks_mask = local_max & significant_relative & kde_dense_enough

                    min_points_around_peak = 40
                    peak_check_radius = 0.3

                    for i, j in zip(*np.where(peaks_mask)):
                        cx = X_grid[i, j]
                        cy = Y_grid[i, j]
                        dists_to_peak = np.sqrt((xy[:, 0] - cx)**2 + (xy[:, 1] - cy)**2)
                        points_around = (dists_to_peak < peak_check_radius).sum()
                        if points_around >= min_points_around_peak:
                            count = int(density[i, j] * 1000)
                            peaks.append((cx, cy, count))

                if len(peaks) >= 2:
                    merge_dist = 0.3
                    peaks = sorted(peaks, key=lambda p: -p[2])
                    merged = []
                    for p in peaks:
                        too_close = False
                        for m in merged:
                            dist = np.sqrt((p[0] - m[0])**2 + (p[1] - m[1])**2)
                            if dist < merge_dist:
                                too_close = True
                                break
                        if not too_close:
                            merged.append(p)
                    peaks = merged

            if debug_clustering and len(peaks) > 0:
                _method = 'DBSCAN' if peak_detection_method == 'dbscan' else ('kNN' if peak_detection_method == 'knn' else 'KDE')
                peak_info = ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in sorted(peaks, key=lambda x: -x[2])[:5])
                dbg_list.append(f"z={z_label:.1f}: {_method}{len(peaks)}峰({len(xy)}点) [{peak_info}]")

            return peaks, density_map, use_kde, x_min, x_max, y_min, y_max

        def _evaluate_split(peaks, xy, z_label, dbg_list, slice_idx=None):
            n_peaks = len(peaks)
            if n_peaks >= 2:
                sorted_peaks = sorted(peaks, key=lambda p: -p[2])[:min(5, len(peaks))]

                max_dist = 0
                best_pair = None
                for j in range(len(sorted_peaks)):
                    for k in range(j+1, len(sorted_peaks)):
                        dist = np.sqrt((sorted_peaks[j][0] - sorted_peaks[k][0])**2 +
                                     (sorted_peaks[j][1] - sorted_peaks[k][1])**2)
                        if dist > max_dist:
                            max_dist = dist
                            best_pair = (sorted_peaks[j][:2], sorted_peaks[k][:2])

                p1, p2 = best_pair if best_pair else (sorted_peaks[0][:2], sorted_peaks[1][:2])
                peak_distance = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

                n_samples = 20
                path_x = np.linspace(p1[0], p2[0], n_samples)
                path_y = np.linspace(p1[1], p2[1], n_samples)

                path_point_counts = []
                check_radius = min_peak_distance / 2
                for px, py in zip(path_x, path_y):
                    distances = np.sqrt((xy[:, 0] - px)**2 + (xy[:, 1] - py)**2)
                    nearby_count = (distances < check_radius).sum()
                    path_point_counts.append(nearby_count)

                min_path_count = min(path_point_counts)
                max_peak_count = max(sorted_peaks[0][2], sorted_peaks[1][2])
                valley_ratio = min_path_count / max_peak_count if max_peak_count > 0 else 1.0

                if peak_distance < min_peak_distance:
                    dbg_list.append(f"z={z_label:.1f}: {n_peaks}簇,距{peak_distance:.2f}m<{min_peak_distance}m")
                elif valley_ratio >= valley_threshold:
                    dbg_list.append(f"z={z_label:.1f}: {n_peaks}簇,距{peak_distance:.2f}m,山谷比{valley_ratio:.2f}>={valley_threshold}")
                else:
                    dbg_list.append(f"z={z_label:.1f}: {n_peaks}簇,距{peak_distance:.2f}m,山谷比{valley_ratio:.2f} ✓支持")

                if peak_distance >= min_peak_distance:
                    should_split = min_path_count < max_peak_count * valley_threshold

                    if should_split:
                        mid_x = (p1[0] + p2[0]) / 2
                        mid_y = (p1[1] + p2[1]) / 2
                        dx = p2[0] - p1[0]
                        dy = p2[1] - p1[1]

                        slice_separations.append({
                            'z': z_label,
                            'mid_point': (mid_x, mid_y),
                            'normal': (-dy, dx),
                            'peak_distance': peak_distance,
                            'p1': p1,
                            'p2': p2,
                            'slice_idx': slice_idx,
                        })
            else:
                dbg_list.append(f"z={z_label:.1f}: {n_peaks}簇(<2)")

        def _vertical_slice_analysis(big_xy, big_z, big_label, dbg_list):
            if len(big_xy) < 30:
                return None
            from scipy.ndimage import maximum_filter
            out = {}
            for cut_dir in ['X切', 'Y切']:
                cut_coord = big_xy[:, 0] if cut_dir == 'X切' else big_xy[:, 1]
                proj_coord = big_xy[:, 1] if cut_dir == 'X切' else big_xy[:, 0]
                c_min, c_max = cut_coord.min(), cut_coord.max()
                if c_max - c_min < 0.2:
                    continue
                n_bands = max(2, min(6, int(np.ceil((c_max - c_min) / 0.5))))
                band_w = (c_max - c_min) / n_bands
                n_2peak = 0
                best_band = None
                for b in range(n_bands):
                    b0 = c_min + band_w * b
                    b1 = c_min + band_w * (b + 1)
                    mask = (cut_coord >= b0) & (cut_coord < b1)
                    if mask.sum() < 15:
                        continue
                    proj = np.vstack([proj_coord[mask], big_z[mask]]).T
                    p_min, p_max = proj[:, 0].min(), proj[:, 0].max()
                    z_min_p, z_max_p = proj[:, 1].min(), proj[:, 1].max()
                    grid_size = 40
                    xs = np.linspace(p_min, p_max, grid_size)
                    ys = np.linspace(z_min_p, z_max_p, grid_size)
                    Xg, Yg = np.meshgrid(xs, ys)
                    kde = gaussian_kde(proj.T, bw_method=slice_params.get('kde_bandwidth', 0.3))
                    density = kde(np.vstack([Xg.ravel(), Yg.ravel()])).reshape(Xg.shape)
                    spacing = max((p_max - p_min) / grid_size, (z_max_p - z_min_p) / grid_size)
                    neighborhood = max(3, int(min_peak_distance / spacing / 2) * 2 + 1)
                    local_max = (density == maximum_filter(density, size=neighborhood))
                    significant = density > density.max() * 0.3
                    peaks = [(Xg[i, j], Yg[i, j], density[i, j]) for i, j in zip(*np.where(local_max & significant))]
                    if len(peaks) >= 2:
                        peaks = sorted(peaks, key=lambda p: -p[2])
                        merged = []
                        for p in peaks:
                            if not any(np.sqrt((p[0]-m[0])**2+(p[1]-m[1])**2) < 0.3 for m in merged):
                                merged.append(p)
                        peaks = merged
                    if len(peaks) >= 2:
                        n_2peak += 1
                        if best_band is None or len(peaks) > len(best_band['peaks']):
                            best_band = {
                                'proj': proj, 'peaks': peaks,
                                'density': density / (density.max() + 1e-10),
                                'p_min': p_min, 'p_max': p_max, 'z_min': z_min_p, 'z_max': z_max_p,
                                'band': (b0, b1), 'n_pts': mask.sum(),
                            }
                out[cut_dir] = {
                    'n_bands': n_bands, 'n_2peak': n_2peak, 'best_band': best_band,
                    'cut_range': (c_min, c_max), 'band_w': band_w,
                }
            if debug_clustering:
                _x2 = out.get('X切', {}).get('n_2peak', 0)
                _y2 = out.get('Y切', {}).get('n_2peak', 0)
                _xn = out.get('X切', {}).get('n_bands', 0)
                _yn = out.get('Y切', {}).get('n_bands', 0)
                dbg_list.append(f"[纵向{big_label}] X切{_xn}条带{_x2}条2峰, Y切{_yn}条带{_y2}条2峰")
            return out

        big_slice_configs = [
            (z_min_full + 0.3, z_min_full + 2.3, "下段原始", "original"),
            (z_min_full + 0.3, z_min_full + 2.3, "下段下采样", "downsampled"),
            (z_min_full + 2.3, z_min_full + 4.3, "上段下采样", "downsampled"),
            (z_min_full + 4.3, z_min_full + 6.3, "中段下采样", "downsampled"),
            (z_min_full + 0.3, z_min_full + 10.0, "全高下采样", "downsampled"),
        ]

        big_slice_configs = [big_slice_configs[0], big_slice_configs[4]]

        for slice_idx, (big_z0, big_z1, big_label, data_source) in enumerate(big_slice_configs):
            if data_source == "mixed":
                _lo0, _lo1 = z_min_full + 0.3, z_min_full + 2.3
                _mix_mask = (analysis_pos[:, 2] >= _lo0) & (analysis_pos[:, 2] < _lo1)
                if analysis_pos.shape[0] != len(cluster):
                    _cluster_lo_mask = (cluster_pos[:, 2] >= _lo0) & (cluster_pos[:, 2] < _lo1)
                    if _cluster_lo_mask.sum() >= 10:
                        _layer_xy_lo = cluster_pos[_cluster_lo_mask][:, :2]
                        _xy_min_lo = _layer_xy_lo.min(dim=0).values
                        _xy_max_lo = _layer_xy_lo.max(dim=0).values
                        _mix_mask = _mix_mask & (analysis_pos[:, 0] >= _xy_min_lo[0]) & (analysis_pos[:, 0] <= _xy_max_lo[0]) & \
                                                   (analysis_pos[:, 1] >= _xy_min_lo[1]) & (analysis_pos[:, 1] <= _xy_max_lo[1])
                _lo_indices = torch.where(_mix_mask)[0]
                _hi_indices = torch.arange(len(cluster_pos), device=cluster_pos.device)
                _n_lo, _n_hi = len(_lo_indices), len(_hi_indices)
                if _n_lo + _n_hi < 10:
                    if debug_clustering:
                        log.info(f"{indent}[切片分离] {big_label}({_n_lo}+{_n_hi})点<10,跳过")
                    continue
                _xy_parts = []
                if _n_lo > 0:
                    _xy_parts.append(analysis_pos[_lo_indices, :2].cpu().numpy())
                if _n_hi > 0:
                    _xy_parts.append(cluster_pos[_hi_indices, :2].cpu().numpy())
                big_xy = np.concatenate(_xy_parts, axis=0)
                _z_parts = []
                if _n_lo > 0:
                    _z_parts.append(analysis_pos[_lo_indices, 2].cpu().numpy())
                if _n_hi > 0:
                    _z_parts.append(cluster_pos[_hi_indices, 2].cpu().numpy())
                big_z = np.concatenate(_z_parts, axis=0)
                _big_treeid = None
                if exp_treeid is not None:
                    _tid_parts = []
                    if _n_lo > 0:
                        _tid_parts.append(exp_treeid[_lo_indices.cpu().numpy()])
                    if _n_hi > 0:
                        try:
                            _tid_parts.append(gt_labels[cluster.cpu()].numpy()[_hi_indices.cpu().numpy()])
                        except Exception:
                            _tid_parts.append(np.zeros(_n_hi, dtype=np.int64))
                    _big_treeid = np.concatenate(_tid_parts, axis=0)
                big_indices = None
            elif data_source == "downsampled":
                z_mask = (cluster_pos[:, 2] >= big_z0) & (cluster_pos[:, 2] < big_z1)
                if z_mask.sum() < 10:
                    if debug_clustering:
                        log.info(f"{indent}[切片分离] {big_label}({z_mask.sum()})点<10,跳过")
                    continue
                big_xy = cluster_pos[z_mask, :2].cpu().numpy()
                big_z = cluster_pos[z_mask, 2].cpu().numpy()
                big_indices = torch.where(z_mask)[0]
                _big_treeid = None
                if gt_labels is not None:
                    try:
                        _big_treeid = gt_labels[cluster.cpu()].numpy()[big_indices.cpu().numpy()]
                    except Exception:
                        pass
            elif data_source == "full_original":
                if analysis_pos.shape[0] < 10:
                    if debug_clustering:
                        log.info(f"{indent}[切片分离] {big_label}({analysis_pos.shape[0]})点<10,跳过")
                    continue
                big_xy = analysis_pos[:, :2].cpu().numpy()
                big_z = analysis_pos[:, 2].cpu().numpy()
                big_indices = None
                _big_treeid = exp_treeid
            else:
                z_mask_big = (analysis_pos[:, 2] >= big_z0) & (analysis_pos[:, 2] < big_z1)
                if analysis_pos.shape[0] != len(cluster):
                    cluster_z_mask_big = (cluster_pos[:, 2] >= big_z0) & (cluster_pos[:, 2] < big_z1)
                    if cluster_z_mask_big.sum() >= 10:
                        layer_xy_big = cluster_pos[cluster_z_mask_big][:, :2]
                        xy_min_big = layer_xy_big.min(dim=0).values
                        xy_max_big = layer_xy_big.max(dim=0).values
                        z_mask_big = z_mask_big & (analysis_pos[:, 0] >= xy_min_big[0]) & (analysis_pos[:, 0] <= xy_max_big[0]) & \
                                                   (analysis_pos[:, 1] >= xy_min_big[1]) & (analysis_pos[:, 1] <= xy_max_big[1])
                big_indices = torch.where(z_mask_big)[0]
                if len(big_indices) < 10:
                    continue
                big_xy = analysis_pos[big_indices, :2].cpu().numpy()
                big_z = analysis_pos[big_indices, 2].cpu().numpy()
                _big_treeid = None
                _big_ind_np = big_indices.cpu().numpy() if torch.is_tensor(big_indices) else big_indices
                if exp_treeid is not None:
                    _big_treeid = exp_treeid[_big_ind_np]
                elif gt_labels is not None:
                    try:
                        _big_treeid = gt_labels[cluster.cpu()].numpy()[_big_ind_np]
                    except Exception:
                        _big_treeid = None

            peak_positions, density_map, use_kde, x_min, x_max, y_min, y_max = \
                _detect_peaks(big_xy, big_z0, slice_debug_info)
            _evaluate_split(peak_positions, big_xy, big_z0, slice_debug_info, slice_idx=slice_idx)
            vertical_data = _vertical_slice_analysis(big_xy, big_z, big_label, slice_debug_info)

            slice_density_maps.append({
                'slice_idx': slice_idx,
                'z': big_z0,
                'z1': big_z1,
                'peak_positions': peak_positions,
                'slice_xy': big_xy,
                'slice_indices': big_indices,
                'using_expanded': using_expanded,
                'slice_treeid': _big_treeid,
                'use_kde': use_kde,
                'density_map': density_map,
                'kde_bandwidth': slice_params.get('kde_bandwidth', 0.3),
                'kde_x_min': x_min,
                'kde_x_max': x_max,
                'kde_y_min': y_min,
                'kde_y_max': y_max,
                'is_big_slice': True,
                'big_slice_label': big_label,
                'vertical': vertical_data
            })

        slice_z_values = []
        if debug_clustering:
            log.info(f"{indent}[切片分离] 聚类{cluster_idx}(深度{depth}): 两段大切片（下段原始, 全高下采样）")

        for slice_z in slice_z_values:
            z_mask = (analysis_pos[:, 2] >= slice_z) & \
                     (analysis_pos[:, 2] < slice_z + slice_step)

            if analysis_pos.shape[0] != len(cluster):
                cluster_z_mask = (cluster_pos[:, 2] >= slice_z) & \
                                 (cluster_pos[:, 2] < slice_z + slice_step)
                if cluster_z_mask.sum() < 10:
                    slice_debug_info.append(f"z={slice_z:.1f}: 聚类点{cluster_z_mask.sum().item()}点<10,跳过")
                    continue
                layer_xy = cluster_pos[cluster_z_mask][:, :2]
                xy_min = layer_xy.min(dim=0).values
                xy_max = layer_xy.max(dim=0).values
                z_mask = z_mask & (analysis_pos[:, 0] >= xy_min[0]) & (analysis_pos[:, 0] <= xy_max[0]) & \
                                   (analysis_pos[:, 1] >= xy_min[1]) & (analysis_pos[:, 1] <= xy_max[1])

            slice_indices = torch.where(z_mask)[0]

            if len(slice_indices) < 10:
                slice_debug_info.append(f"z={slice_z:.1f}: {len(slice_indices)}点<10,跳过")
                continue

            slice_xy = analysis_pos[slice_indices, :2].cpu().numpy()

            kde_bandwidth = slice_params.get('kde_bandwidth', 0.3)

            peak_positions, density_map, use_kde, x_min, x_max, y_min, y_max = \
                _detect_peaks(slice_xy, slice_z, slice_debug_info)

            n_peaks = len(peak_positions)


            _evaluate_split(peak_positions, slice_xy, slice_z, slice_debug_info)

            _slice_treeid = None
            if exp_treeid is not None:
                _slice_ind_np = slice_indices.cpu().numpy() if torch.is_tensor(slice_indices) else slice_indices
                _slice_treeid = exp_treeid[_slice_ind_np]
            elif gt_labels is not None:
                try:
                    _slice_treeid = gt_labels[cluster.cpu()].numpy()[
                        slice_indices.cpu().numpy() if torch.is_tensor(slice_indices) else slice_indices
                    ]
                except Exception:
                    _slice_treeid = None

            slice_density_maps.append({
                'z': slice_z,
                'peak_positions': peak_positions,
                'slice_xy': slice_xy,
                'slice_indices': slice_indices.cpu().numpy() if torch.is_tensor(slice_indices) else slice_indices,
                'using_expanded': using_expanded,
                'slice_treeid': _slice_treeid,
                'use_kde': use_kde,
                'density_map': density_map,
                'kde_bandwidth': kde_bandwidth,
                'kde_x_min': x_min,
                'kde_x_max': x_max,
                'kde_y_min': y_min,
                'kde_y_max': y_max
            })

        if slice_debug_info and debug_clustering:
            log.info(f"{indent}    [切片调试] {', '.join(slice_debug_info)}")

        disable_viz = slice_params.get('disable_slice_visualization', False)
        visualize_all = slice_params.get('visualize_all_clusters', False)
        visualize_ids = slice_params.get('visualize_cluster_ids', [])
        should_visualize = not disable_viz and (visualize_all or save_visualization)
        if visualize_ids and not disable_viz:
            should_visualize = cluster_idx in visualize_ids
        _bones = []
        if slice_density_maps and should_visualize:
            self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent,
                                           gt_labels, cluster, None, tree_id_mapping, unique_id=len(cluster), _bones=_bones)

        valid_peak_centers = []

        from sklearn.cluster import DBSCAN
        peak_match_radius = 0.3
        min_slice_support = 2

        all_peaks_with_slice = []
        if debug_clustering:
            log.info(f"{indent}[跨切片验证] 步骤1: 收集各切片峰值")
        for slice_idx, slice_data in enumerate(slice_density_maps):
            slice_label = slice_data.get('big_slice_label', f'切片{slice_idx}')
            for peak in slice_data['peak_positions']:
                all_peaks_with_slice.append((peak[0], peak[1], peak[2], slice_idx, slice_label))
            if debug_clustering and len(slice_data['peak_positions']) > 0:
                peak_coords = ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in slice_data['peak_positions'])
                log.info(f"{indent}    {slice_label}: {len(slice_data['peak_positions'])}峰 [{peak_coords}]")

        if len(all_peaks_with_slice) == 0:
            pass
        else:
            peak_xy_all = np.array([(p[0], p[1]) for p in all_peaks_with_slice])
            peak_clustering = DBSCAN(eps=peak_match_radius, min_samples=1).fit(peak_xy_all)

            if debug_clustering:
                log.info(f"{indent}[跨切片验证] 步骤2: DBSCAN聚类(半径{peak_match_radius}m)")
                for i, (p, label) in enumerate(zip(all_peaks_with_slice, peak_clustering.labels_)):
                    log.info(f"{indent}    峰{i}: ({p[0]:.2f},{p[1]:.2f}) @ {p[4]} → 组{label}")

            peak_groups = {}
            for i, label in enumerate(peak_clustering.labels_):
                if label not in peak_groups:
                    peak_groups[label] = {'peaks': [], 'slice_indices': set(), 'slice_labels': set()}
                peak_groups[label]['peaks'].append(all_peaks_with_slice[i])
                peak_groups[label]['slice_indices'].add(all_peaks_with_slice[i][3])
                peak_groups[label]['slice_labels'].add(all_peaks_with_slice[i][4])

            valid_peak_centers = []
            if debug_clustering:
                log.info(f"{indent}[跨切片验证] 步骤3: 过滤单层噪声, 有效阈值>={min_slice_support}层（全高下采样/深度>0第一层除外）")

            for label, group_data in sorted(peak_groups.items()):
                n_slices = len(group_data['slice_indices'])
                peaks_in_group = group_data['peaks']
                slice_labels = sorted(group_data['slice_labels'])
                slice_indices = sorted(group_data['slice_indices'])

                weights = np.array([p[2] for p in peaks_in_group])
                weights = weights / (weights.sum() + 1e-10)
                center_x = sum(p[0] * w for p, w in zip(peaks_in_group, weights))
                center_y = sum(p[1] * w for p, w in zip(peaks_in_group, weights))
                total_count = sum(p[2] for p in peaks_in_group)

                has_full_height = '全高下采样' in slice_labels
                has_first_slice = 0 in slice_indices
                is_valid = has_full_height or has_first_slice or n_slices >= min_slice_support
                status = "有效" if is_valid else "过滤"
                if has_full_height:
                    status += "(全高)"
                elif has_first_slice:
                    status += "(第一层)"

                if debug_clustering:
                    log.info(f"{indent}    组{label}: 中心({center_x:.2f},{center_y:.2f}), {n_slices}层{slice_labels}, [{status}]")

                if is_valid:
                    valid_peak_centers.append((center_x, center_y, total_count, n_slices, label))

            if debug_clustering:
                log.info(f"{indent}[跨切片验证] 结果: 原始{len(peak_groups)}组 → 有效{len(valid_peak_centers)}组")

            if debug_clustering and len(valid_peak_centers) >= 2:
                _cluster_pos_np = cluster_pos.cpu().numpy()
                _search_radius = 0.3
                for _vp_x, _vp_y, _vp_cnt, _vp_slices, _vp_label in valid_peak_centers:
                    _dist_xy = np.sqrt((_cluster_pos_np[:, 0] - _vp_x)**2 + (_cluster_pos_np[:, 1] - _vp_y)**2)
                    _in_cylinder = _dist_xy < _search_radius
                    _n_near = _in_cylinder.sum()
                    if _n_near > 0:
                        _near_z = _cluster_pos_np[_in_cylinder, 2]
                        _z_min, _z_max = _near_z.min(), _near_z.max()
                        log.info(f"{indent}    组{_vp_label}: 峰值中心({_vp_x:.2f},{_vp_y:.2f}), 圆柱r={_search_radius}m内{_n_near}点, Z范围[{_z_min:.2f}, {_z_max:.2f}]m")
                    else:
                        log.info(f"{indent}    组{_vp_label}: 峰值中心({_vp_x:.2f},{_vp_y:.2f}), 圆柱r={_search_radius}m内0点")

            if slice_params.get('build_skeleton_from_base', False) and debug_clustering and len(valid_peak_centers) >= 1:
                _sk_dz = slice_params.get('skeleton_dz', 0.6)
                _sk_rad = slice_params.get('skeleton_radius', 0.5)
                _sk_eps = slice_params.get('skeleton_dbscan_eps', 0.25)
                _sk_min_pts = slice_params.get('skeleton_dbscan_min_samples', 3)
                _sk_max_empty = slice_params.get('skeleton_max_empty_layers', 6)
                _sk_start_tol = slice_params.get('skeleton_start_tolerance', 10)
                _pts_sk = cluster_pos.cpu().numpy()
                from sklearn.cluster import DBSCAN as _SkDBSCAN
                _bones = []
                log.info(f"{indent}[骨架构建] 聚类{cluster_idx}(深度{depth}): {len(valid_peak_centers)}个峰值组, "
                         f"wood点{len(_pts_sk)}个, 层厚{_sk_dz}m, 圆窗r={_sk_rad}m, "
                         f"DBSCAN(eps={_sk_eps},min={_sk_min_pts}), 空容忍(起点{_sk_start_tol}/有效{_sk_max_empty}层)")
                _full_up_limit = float(slice_params.get('skeleton_fullres_up', 4.0))
                _pts_sk = cluster_pos.cpu().numpy()
                _pts_full_np = None
                try:
                    if expanded_pos is not None and expanded_pos.numel() > 0:
                        _pts_full_np = expanded_pos.cpu().numpy().astype(np.float64)
                except (NameError, AttributeError):
                    _pts_full_np = None
                from sklearn.cluster import DBSCAN as _SkDBSCAN
                _bones = []
                log.info(f"{indent}[骨架构建] 聚类{cluster_idx}(深度{depth}): {len(valid_peak_centers)}个峰值组, "
                         f"wood点{len(_pts_sk)}个, 层厚{_sk_dz}m, 圆窗r={_sk_rad}m, "
                         f"DBSCAN(eps={_sk_eps},min={_sk_min_pts}), 空容忍(起点{_sk_start_tol}/有效{_sk_max_empty}层)")
                if _pts_full_np is not None:
                    log.info(f"{indent}   [骨架构建] 全分辨率点{len(_pts_full_np)}个可用: 起点向上{_full_up_limit:.1f}m内用全分辨率追踪, 其余层用下采样点")

                def _find_start(_vp_x, _vp_y, _src, _thr):
                    if _src is None:
                        return None
                    _cyl = np.hypot(_src[:, 0] - _vp_x, _src[:, 1] - _vp_y) < 0.3
                    if int(_cyl.sum()) == 0:
                        return None
                    _zp = _src[_cyl]
                    _zl = float(_zp[:, 2].min())
                    _z1 = float(_zp[:, 2].max())
                    while _zl <= _z1:
                        _m = (_zp[:, 2] >= _zl) & (_zp[:, 2] < _zl + _sk_dz)
                        _nn = int(_m.sum())
                        if _nn >= _thr:
                            _lp = _zp[_m]
                            return (float(_lp[:, 0].mean()), float(_lp[:, 1].mean()), float(_zl), _nn)
                        _zl += _sk_dz
                    return None

                def _layer_best(_z_lo, _use_full):
                    _src = _pts_full_np if _use_full else _pts_sk
                    _ids = np.where((_src[:, 2] >= _z_lo) & (_src[:, 2] < _z_lo + _sk_dz) &
                                    ((_src[:, 0] - _cur_x) ** 2 + (_src[:, 1] - _cur_y) ** 2 <= _sk_rad ** 2))[0]
                    if len(_ids) < _sk_min_pts:
                        return None
                    if _use_full and len(_ids) > 60:
                        _g = np.round(_src[_ids, :2] / 0.1)
                        _, _u = np.unique(_g, axis=0, return_index=True)
                        _ids = _ids[_u]
                        if len(_ids) < _sk_min_pts:
                            return None
                    _lab = _SkDBSCAN(eps=_sk_eps, min_samples=_sk_min_pts).fit(_src[_ids, :2]).labels_
                    _ok = _lab >= 0
                    if _ok.sum() < _sk_min_pts:
                        return None
                    _bx, _by, _bn, _bd = None, None, 0, float('inf')
                    for _lb_uniq in np.unique(_lab[_ok]):
                        _cids = _ids[_lab == _lb_uniq]
                        if len(_cids) < _sk_min_pts:
                            continue
                        _cx2 = float(_src[_cids, 0].mean())
                        _cy2 = float(_src[_cids, 1].mean())
                        _d2 = np.hypot(_cx2 - _cur_x, _cy2 - _cur_y)
                        if _d2 < _bd:
                            _bd, _bx, _by, _bn = _d2, _cx2, _cy2, len(_cids)
                    if _bn >= _sk_min_pts and _bd <= _sk_rad:
                        return (_bx, _by, _bn)
                    return None

                for _vp_x, _vp_y, _vp_cnt, _vp_slices, _vp_label in valid_peak_centers:
                    _cyl_pre = np.hypot(_pts_sk[:, 0] - _vp_x, _pts_sk[:, 1] - _vp_y) < 0.3
                    if int(_cyl_pre.sum()) == 0:
                        log.info(f"{indent}    组{_vp_label}: 峰值({_vp_x:.2f},{_vp_y:.2f}) r=0.3m内聚类下采样点0个, 跳过骨架")
                        continue
                    _st_res = _find_start(_vp_x, _vp_y, _pts_full_np, 30) if _pts_full_np is not None else None
                    _st_src = "原始"
                    if _st_res is None:
                        _st_res = _find_start(_vp_x, _vp_y, _pts_sk, 10)
                        _st_src = "下采样"
                    if _st_res is None:
                        log.info(f"{indent}    组{_vp_label}: 底部圆柱(r=0.3m)内无点, 跳过骨架")
                        continue
                    _start_x, _start_y, _z_base0, _n0 = _st_res
                    _z_base = _z_base0
                    log.info(f"{indent}    组{_vp_label}: 起点[{_st_src}] 第1层{_n0}点 @ z={_z_base0:.2f}, "
                             f"起点XY=({_start_x:.2f},{_start_y:.2f})")
                    _skel = [(_start_x, _start_y, _z_base0)]
                    _cur_x, _cur_y = _start_x, _start_y
                    _layer_used_pts = []
                    _max_layers = 500
                    _empty_streak = 0
                    _z_lo = _z_base0
                    while len(_layer_used_pts) < _max_layers:
                        _max_empty_now = _sk_start_tol if len(_layer_used_pts) == 0 else _sk_max_empty
                        if _empty_streak >= _max_empty_now:
                            break
                        _use_full = (_pts_full_np is not None) and (_z_lo + _sk_dz / 2.0 - _z_base0 <= _full_up_limit)
                        _res = _layer_best(_z_lo, _use_full)
                        if _res is not None:
                            if _z_lo > _z_base0:
                                _skel.append((_res[0], _res[1], _z_lo + _sk_dz / 2.0))
                            _cur_x, _cur_y = _res[0], _res[1]
                            _layer_used_pts.append(_res[2])
                            _empty_streak = 0
                            if debug_clustering:
                                _st_zc = _z_lo + _sk_dz / 2.0
                                log.info(f"{indent}      [层] 组{_vp_label} z={_st_zc:.2f}(离地{_st_zc - _z_base0:.1f}m): "
                                         f"采纳({_res[0]:.2f},{_res[1]:.2f}){_res[2]}点")
                        else:
                            _empty_streak += 1
                        _z_lo += _sk_dz
                    _z_up_term = _z_lo - _sk_dz
                    _up_empty = _empty_streak

                    if len(_skel) >= 2:
                        _bones.append({'label': _vp_label, 'z_base': _z_base,
                                       'skeleton': np.array(_skel),
                                       'n_pts_layer1': _n0,
                                       'peak_xy': (float(_vp_x), float(_vp_y))})
                        _sk_arr = _bones[-1]['skeleton']
                        _top_z = float(_sk_arr[-1, 2])
                        _used = np.array(_layer_used_pts) if _layer_used_pts else np.array([0])
                        log.info(f"{indent}    组{_vp_label} 骨架: 起点({_sk_arr[0,0]:.2f},{_sk_arr[0,1]:.2f},z={_z_base:.2f}) → "
                                 f"{len(_sk_arr)}点, 高{_top_z - _z_base:.2f}m, "
                                 f"顶({_sk_arr[-1,0]:.2f},{_sk_arr[-1,1]:.2f},z={_top_z:.2f})")
                        log.info(f"{indent}      层统计: 有效层{len(_layer_used_pts)}个, 每层簇点数"
                                 f"[{_used.min()}~{_used.max()}], 中位{np.median(_used):.0f}, "
                                 f"终止于z={_z_up_term:.2f}m(连续{_up_empty}空层)")
                    else:
                        log.info(f"{indent}    组{_vp_label}: 起点段{_sk_start_tol}层内未找到有效wood段, 骨架仅起点, 跳过")
                if _bones:
                    if len(_bones) >= 2:
                        _bones = self._merge_bones_at_intersections(
                            _bones, cluster_pos, indent, debug_clustering,
                            merge_eps=slice_params.get('skeleton_merge_eps', 0.5),
                            start_alt=slice_params.get('skeleton_merge_start_alt', 2.0),
                            truncate=slice_params.get('skeleton_merge_trunk', False))
                    self._save_base_skeleton_visualization(_bones, _pts_sk, cluster_idx, depth, len(_pts_sk), indent,
                                                           gt_labels=gt_labels, cluster=cluster)

            for slice_idx, slice_data in enumerate(slice_density_maps):
                original_peaks = slice_data['peak_positions']
                new_peaks = []
                for vpc in valid_peak_centers:
                    vp_x, vp_y = vpc[0], vpc[1]
                    best_peak = None
                    best_dist = float('inf')
                    for op in original_peaks:
                        d = np.sqrt((op[0] - vp_x)**2 + (op[1] - vp_y)**2)
                        if d < best_dist and d < peak_match_radius:
                            best_dist = d
                            best_peak = op
                    if best_peak is not None:
                        new_peaks.append(best_peak)
                slice_data['peak_positions'] = new_peaks

        all_peaks_with_counts = []
        for slice_data in slice_density_maps:
            for peak in slice_data['peak_positions']:
                all_peaks_with_counts.append((peak[0], peak[1], peak[2]))

        vertical_dist_ok = True
        peak_group_centers = None

        full_height_peaks = None
        first_slice_peaks = None
        for _sd in slice_density_maps:
            if _sd.get('big_slice_label') == '全高下采样':
                full_height_peaks = _sd.get('peak_positions', [])
            elif _sd.get('big_slice_label') == '下段原始':
                first_slice_peaks = _sd.get('peak_positions', [])

        single_peak_test_mode = False
        single_peak_base = None
        single_peak_other_peaks = []

        if depth > 0 and full_height_peaks is not None and len(full_height_peaks) == 1:
            if first_slice_peaks is not None and len(first_slice_peaks) >= 2:
                single_peak_test_mode = True
                single_peak_base = first_slice_peaks[0]
                single_peak_other_peaks = first_slice_peaks[1:]
                if debug_clustering:
                    log.info(f"{indent}    [竖直切割判定] 深度>0且全高下采样仅1峰，第一层切片有{len(first_slice_peaks)}峰，启用单峰遍历测试模式")
                    log.info(f"{indent}      在第一层切片（下段原始）上连线: 基准峰({single_peak_base[0]:.2f},{single_peak_base[1]:.2f}), 其他峰{len(single_peak_other_peaks)}个")
            elif first_slice_peaks is not None and len(first_slice_peaks) == 1:
                base_peak = first_slice_peaks[0]
                base_xy = np.array([base_peak[0], base_peak[1]])
                other_peaks = []
                for peak in all_peaks_with_counts:
                    peak_xy = np.array([peak[0], peak[1]])
                    dist_to_base = np.linalg.norm(peak_xy - base_xy)
                    if dist_to_base >= 0.3:
                        other_peaks.append(peak)
                if len(other_peaks) >= 1:
                    single_peak_test_mode = True
                    single_peak_base = base_peak
                    single_peak_other_peaks = other_peaks
                    if debug_clustering:
                        log.info(f"{indent}    [竖直切割判定] 深度>0，第一层切片仅1峰，用其他切片峰测试")
                        log.info(f"{indent}      基准峰: ({base_peak[0]:.2f},{base_peak[1]:.2f}), 其他峰{len(other_peaks)}个")

        if not single_peak_test_mode and depth > 0 and len(valid_peak_centers) >= 2:
            multi_slice_groups = [g for g in peak_groups.values() if len(g['slice_indices']) >= 2]
            single_slice_groups = [g for g in peak_groups.values() if len(g['slice_indices']) == 1]
            if len(multi_slice_groups) == 1 and len(single_slice_groups) >= 1:
                if first_slice_peaks is not None and len(first_slice_peaks) >= 2:
                    single_peak_test_mode = True
                    single_peak_base = first_slice_peaks[0]
                    single_peak_other_peaks = first_slice_peaks[1:]
                    if debug_clustering:
                        log.info(f"{indent}    [竖直切割判定] 大多数峰({len(single_slice_groups)}个)仅现1层，单峰遍历 fallback，启用测试模式")
                        log.info(f"{indent}      基准峰({single_peak_base[0]:.2f},{single_peak_base[1]:.2f})，其他峰{len(single_peak_other_peaks)}个")

        _skeleton_rep_pair_enabled = self.opt.get("skeleton_rep_pair_enabled", False)
        if _skeleton_rep_pair_enabled and not single_peak_test_mode and depth > 0 and _bones:
            _reps = [b for b in _bones if b.get('rep', True)]
            if len(_reps) >= 2:
                _rp_xy = []
                for _b in _reps:
                    if 'peak_xy' in _b:
                        _rp_xy.append((float(_b['peak_xy'][0]), float(_b['peak_xy'][1])))
                    else:
                        _s0 = _b['skeleton']
                        _rp_xy.append((float(_s0[0, 0]), float(_s0[0, 1])))
                _uniq = []
                for _p in _rp_xy:
                    if all(np.hypot(_p[0] - _q[0], _p[1] - _q[1]) >= 0.4 for _q in _uniq):
                        _uniq.append(_p)
                if len(_uniq) >= 2:
                    single_peak_test_mode = True
                    single_peak_base = (_uniq[0][0], _uniq[0][1], 0.0)
                    single_peak_other_peaks = [(_x, _y, 0.0) for _x, _y in _uniq[1:]]
                    if debug_clustering:
                        log.info(f"{indent}    [竖直切割判定] 骨架树单元代表对 {len(_uniq)}个: " +
                                 ", ".join(f"({_x:.2f},{_y:.2f})" for _x, _y in _uniq) +
                                 ", 直接用代表峰值中心配对(取代基准峰遍历)")

        if not single_peak_test_mode and len(all_peaks_with_counts) >= 2:
            peak_xy = np.array([(p[0], p[1]) for p in all_peaks_with_counts])
            peak_counts = np.array([p[2] for p in all_peaks_with_counts])

            groups = [[i] for i in range(len(peak_xy))]
            merge_log = []
            while len(groups) > 2:
                best_pair, best_d = None, float('inf')
                for gi in range(len(groups)):
                    for gj in range(gi + 1, len(groups)):
                        c_gi = np.average(peak_xy[groups[gi]], axis=0, weights=peak_counts[groups[gi]])
                        c_gj = np.average(peak_xy[groups[gj]], axis=0, weights=peak_counts[groups[gj]])
                        d = np.linalg.norm(c_gi - c_gj)
                        if d < best_d:
                            best_d, best_pair = d, (gi, gj)
                gi, gj = best_pair
                c_gi = np.average(peak_xy[groups[gi]], axis=0, weights=peak_counts[groups[gi]])
                c_gj = np.average(peak_xy[groups[gj]], axis=0, weights=peak_counts[groups[gj]])
                merge_log.append((tuple(c_gi), tuple(c_gj), best_d, len(groups[gi]) + len(groups[gj])))
                groups[gi] = groups[gi] + groups[gj]
                groups.pop(gj)

            c1 = np.average(peak_xy[groups[0]], axis=0, weights=peak_counts[groups[0]])
            c2 = np.average(peak_xy[groups[1]], axis=0, weights=peak_counts[groups[1]])
            dist_12 = np.linalg.norm(c1 - c2)

            peak_group_centers = {
                'center1': (float(c1[0]), float(c1[1])),
                'center2': (float(c2[0]), float(c2[1])),
                'dist': float(dist_12)
            }

            if debug_clustering:
                p1, p2 = tuple(c1), tuple(c2)
                log.info(f"{indent}    [竖直切割判定] 层次合并到两组: 组1({len(groups[0])}峰)=({p1[0]:.2f},{p1[1]:.2f}), 组2({len(groups[1])}峰)=({p2[0]:.2f},{p2[1]:.2f}), 中心距{dist_12:.2f}m")
                for _ci, _cj, _d, _n in merge_log:
                    log.info(f"{indent}      合并: ({_ci[0]:.2f},{_ci[1]:.2f})<->({_cj[0]:.2f},{_cj[1]:.2f}) 距{_d:.2f}m → {_n}峰")

            if depth == 0 and dist_12 < min_peak_distance:
                vertical_dist_ok = False
                if debug_clustering:
                    log.info(f"{indent}    [竖直切割判定] 两组中心距{dist_12:.2f}m<{min_peak_distance}m，判定为单树分叉/侧枝")
        else:
            peak_group_centers = None

        single_peak_valid_pair = None
        if single_peak_test_mode:
            p1 = np.array([single_peak_base[0], single_peak_base[1]])

            cluster_pos_np = pos[cluster].cpu().numpy()
            pts_xy = cluster_pos_np[:, :2]
            pts_z = cluster_pos_np[:, 2]
            cluster_z_min = pts_z.min()

            test_peak_heights = []
            for other_peak in single_peak_other_peaks:
                p2_test = np.array([other_peak[0], other_peak[1]])
                center_dist = np.linalg.norm(p2_test - p1)
                trace_radius = center_dist / 2

                dist_to_p1 = np.linalg.norm(pts_xy - p1, axis=1)
                in_cylinder_p1 = dist_to_p1 <= trace_radius
                if in_cylinder_p1.sum() > 0:
                    p1_min_z = pts_z[in_cylinder_p1].min()
                    p1_height_above_ground = p1_min_z - cluster_z_min
                else:
                    p1_min_z = None
                    p1_height_above_ground = None

                dist_to_p2 = np.linalg.norm(pts_xy - p2_test, axis=1)
                in_cylinder_p2 = dist_to_p2 <= trace_radius
                if in_cylinder_p2.sum() > 0:
                    p2_min_z = pts_z[in_cylinder_p2].min()
                    p2_height_above_ground = p2_min_z - cluster_z_min
                else:
                    p2_min_z = None
                    p2_height_above_ground = None
                test_peak_heights.append({
                    'xy': (other_peak[0], other_peak[1]),
                    'min_z': p2_min_z,
                    'height_above_ground': p2_height_above_ground,
                    'n_points': int(in_cylinder_p2.sum()),
                    'trace_radius': trace_radius,
                    'p1_min_z': p1_min_z,
                    'p1_height_above_ground': p1_height_above_ground,
                    'p1_n_points': int(in_cylinder_p1.sum()),
                })

            if debug_clustering:
                log.info(f"{indent}    [峰值高度追踪] 聚类最低Z={cluster_z_min:.2f}m")
                for ti, tph in enumerate(test_peak_heights):
                    log.info(f"{indent}      测试配对{ti+1}: 峰距={tph['trace_radius']*2:.2f}m, 圆柱半径={tph['trace_radius']:.2f}m")
                    p1_min_z_str = f"{tph['p1_min_z']:.2f}m" if tph['p1_min_z'] is not None else "N/A"
                    p1_hag_str = f"{tph['p1_height_above_ground']:.2f}m" if tph['p1_height_above_ground'] is not None else "N/A"
                    log.info(f"{indent}        基准峰({p1[0]:.2f},{p1[1]:.2f}): 最低Z={p1_min_z_str}, 离地{p1_hag_str}, {tph['p1_n_points']}点")
                    p2_min_z_str = f"{tph['min_z']:.2f}m" if tph['min_z'] is not None else "N/A"
                    p2_hag_str = f"{tph['height_above_ground']:.2f}m" if tph['height_above_ground'] is not None else "N/A"
                    log.info(f"{indent}        测试峰({tph['xy'][0]:.2f},{tph['xy'][1]:.2f}): 最低Z={p2_min_z_str}, 离地{p2_hag_str}, {tph['n_points']}点")

            cylinder_radius = 1.5
            z_lo = z_min_full + 0.3
            z_hi = z_min_full + 2.3

            cluster_pos_np = pos[cluster].cpu().numpy()
            pts_xy = cluster_pos_np[:, :2]
            pts_z = cluster_pos_np[:, 2]

            first_slice_mask = (pts_z >= z_lo) & (pts_z <= z_hi)
            first_slice_xy = pts_xy[first_slice_mask]
            first_slice_z = pts_z[first_slice_mask]

            if len(first_slice_xy) < 10:
                if debug_clustering:
                    log.info(f"{indent}    [单峰遍历测试] 第一层切片点数{len(first_slice_xy)}<10，跳过")
                single_peak_test_mode = False

            if single_peak_test_mode:
                all_test_viz = []

                for other_peak in single_peak_other_peaks:
                    p2 = np.array([other_peak[0], other_peak[1]])
                    center_dist = np.linalg.norm(p2 - p1)

                    if debug_clustering:
                        log.info(f"{indent}      测试配对: ({p1[0]:.2f},{p1[1]:.2f}) <-> ({p2[0]:.2f},{p2[1]:.2f}), 距离{center_dist:.2f}m")

                    direction = p2 - p1
                    direction = direction / (np.linalg.norm(direction) + 1e-10)

                    n_samples = 20
                    t_values = np.linspace(0.2, 0.8, n_samples)
                    sample_positions = [p1 + t * (p2 - p1) for t in t_values]
                    search_width = 0.3

                    densities_along_line = []
                    for sp in sample_positions:
                        proj_dist = np.abs((first_slice_xy - sp) @ np.array([-direction[1], direction[0]]))
                        along_line_dist = np.abs((first_slice_xy - sp) @ direction)
                        near_sample = (proj_dist < search_width) & (along_line_dist < search_width)
                        densities_along_line.append(near_sample.sum())

                    dens_arr = np.asarray(densities_along_line)
                    _mid_fallback = False
                    if dens_arr.max() == 0 or (dens_arr.max() - dens_arr.min()) <= 1:
                        mid_xy = 0.5 * (p1 + p2)
                        _mid_fallback = True
                    else:
                        min_density_idx = int(np.argmin(dens_arr))
                        t_norm = min_density_idx / (len(dens_arr) - 1)
                        if t_norm < 0.35 or t_norm > 0.65:
                            mid_xy = 0.5 * (p1 + p2)
                            _mid_fallback = True
                        else:
                            mid_xy = sample_positions[min_density_idx]

                    if debug_clustering and _mid_fallback:
                        log.info(f"{indent}        分割面改用几何中点(密度剖面退化): "
                                 f"密度范围[{dens_arr.min()},{dens_arr.max()}], "
                                 f"中点({mid_xy[0]:.2f},{mid_xy[1]:.2f})")

                    dist_to_mid = np.linalg.norm(pts_xy - mid_xy, axis=1)
                    in_cylinder = (dist_to_mid <= cylinder_radius) & (pts_z >= z_lo) & (pts_z <= z_hi)

                    if in_cylinder.sum() == 0:
                        if debug_clustering:
                            log.info(f"{indent}        圆柱内无点，跳过")
                        continue

                    pts_in_cyl = pts_xy[in_cylinder]
                    z_in_cyl = pts_z[in_cylinder]
                    signed_dist = (pts_in_cyl - mid_xy) @ direction

                    layer_height = 0.5
                    min_continuity = 0.6
                    min_points_per_layer = 4
                    max_consecutive_empty = 4

                    z_min_cyl = z_in_cyl.min()
                    z_max_cyl = z_in_cyl.max()
                    z_layers = np.arange(z_min_cyl, z_max_cyl + layer_height, layer_height)

                    left_layers_with_points = 0
                    right_layers_with_points = 0
                    total_layers = 0

                    left_has_points_per_layer = []
                    right_has_points_per_layer = []

                    for z_layer in z_layers[:-1]:
                        layer_mask = (z_in_cyl >= z_layer) & (z_in_cyl < z_layer + layer_height)
                        if layer_mask.sum() < min_points_per_layer:
                            continue
                        total_layers += 1

                        left_in_layer = (signed_dist < 0) & layer_mask
                        left_has_point = left_in_layer.sum() >= min_points_per_layer
                        if left_has_point:
                            left_layers_with_points += 1
                        left_has_points_per_layer.append(left_has_point)

                        right_in_layer = (signed_dist > 0) & layer_mask
                        right_has_point = right_in_layer.sum() >= min_points_per_layer
                        if right_has_point:
                            right_layers_with_points += 1
                        right_has_points_per_layer.append(right_has_point)

                    left_continuity = left_layers_with_points / total_layers if total_layers > 0 else 0
                    right_continuity = right_layers_with_points / total_layers if total_layers > 0 else 0
                    min_continuity_both = min(left_continuity, right_continuity)

                    def max_consecutive_empty_layers(has_points_list):
                        max_empty = 0
                        current_empty = 0
                        for has_point in has_points_list:
                            if not has_point:
                                current_empty += 1
                                max_empty = max(max_empty, current_empty)
                            else:
                                current_empty = 0
                        return max_empty

                    left_max_consecutive_empty = max_consecutive_empty_layers(left_has_points_per_layer)
                    right_max_consecutive_empty = max_consecutive_empty_layers(right_has_points_per_layer)
                    max_consecutive_empty_both = max(left_max_consecutive_empty, right_max_consecutive_empty)

                    split_plane_threshold = 0.2
                    near_plane = np.abs(signed_dist) < split_plane_threshold
                    n_near_plane = near_plane.sum()
                    n_total = len(signed_dist)
                    near_plane_ratio = n_near_plane / n_total if n_total > 0 else 0

                    test_passed = True
                    fail_reason = None

                    if total_layers < 4:
                        test_passed = False
                        fail_reason = f"总层数{total_layers}<4"

                    if test_passed and min_continuity_both < min_continuity:
                        test_passed = False
                        fail_reason = f"连贯性{min_continuity_both:.0%}<{min_continuity:.0%}"

                    if test_passed and max_consecutive_empty_both >= max_consecutive_empty:
                        test_passed = False
                        fail_reason = f"连续空缺{max_consecutive_empty_both}层>={max_consecutive_empty}层"

                    if test_passed and near_plane_ratio >= 0.25:
                        test_passed = False
                        fail_reason = f"分割面附近{near_plane_ratio:.0%}>=25%"

                    if debug_clustering:
                        if test_passed:
                            log.info(f"{indent}        ✓ 通过！连贯性左{left_continuity:.0%}右{right_continuity:.0%}, 分割面附近{near_plane_ratio:.0%}")
                        else:
                            log.info(f"{indent}        ✗ 未通过: {fail_reason}")

                    if test_passed:
                        single_peak_valid_pair = {
                            'p1': tuple(p1.astype(float)),
                            'p2': tuple(p2.astype(float)),
                            'mid_xy': tuple(mid_xy.astype(float)),
                            'direction': tuple(direction.astype(float)),
                            'center_dist': float(center_dist),
                            'left_continuity': float(left_continuity),
                            'right_continuity': float(right_continuity),
                            'near_plane_ratio': float(near_plane_ratio),
                        }
                        break
                    else:
                        _cyl_gt_labels = None
                        if gt_labels is not None:
                            _cyl_indices = np.where(in_cylinder)[0]
                            _original_indices = cluster.cpu().numpy()[_cyl_indices]
                            _cyl_gt_labels = gt_labels[_original_indices].numpy()

                        all_test_viz.append({
                            'center1': tuple(p1.astype(float)),
                            'center2': tuple(p2.astype(float)),
                            'mid': tuple(mid_xy.astype(float)),
                            'direction': tuple(direction.astype(float)),
                            'cylinder_radius': cylinder_radius,
                            'z_range': (float(z_lo), float(z_hi)),
                            'center_dist': float(center_dist),
                            'signed_dist': signed_dist,
                            'z_values': z_in_cyl,
                            'gt_labels': _cyl_gt_labels,
                            'n_points': int(in_cylinder.sum()),
                            'n_near_plane': int(n_near_plane),
                            'near_plane_ratio': float(near_plane_ratio),
                            'split_plane_threshold': float(split_plane_threshold),
                            'split_plane_density_ok': False,
                            'n_left_bottom': 0,
                            'n_right_bottom': 0,
                            'n_left_top': 0,
                            'n_right_top': 0,
                            'split_line_source': 'single_peak_test_failed',
                            'left_continuity': float(left_continuity),
                            'right_continuity': float(right_continuity),
                            'total_layers': int(total_layers),
                            'fail_reason': fail_reason,
                        })

            if single_peak_valid_pair is None:
                if debug_clustering:
                    log.info(f"{indent}    [单峰遍历测试] 无配对通过测试，取消分割")
                disable_viz = slice_params.get('disable_slice_visualization', False)
                visualize_all = slice_params.get('visualize_all_clusters', False)
                visualize_ids = slice_params.get('visualize_cluster_ids', [])
                should_visualize = not disable_viz and (visualize_all or save_visualization)
                if visualize_ids and not disable_viz:
                    should_visualize = cluster_idx in visualize_ids
                if should_visualize and len(all_test_viz) > 0:
                    for _sd in slice_density_maps:
                        if _sd.get('big_slice_label') == '全高下采样':
                            _sd['vertical_splits'] = all_test_viz
                            break
                    self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent, gt_labels, cluster, None, tree_id_mapping, unique_id=len(cluster), _bones=_bones)
                self._reg_leaf_bones(cluster, _bones)
                return [cluster], 0
            else:
                if debug_clustering:
                    log.info(f"{indent}    [单峰遍历测试] 找到有效配对: ({single_peak_valid_pair['p1'][0]:.2f},{single_peak_valid_pair['p1'][1]:.2f}) <-> ({single_peak_valid_pair['p2'][0]:.2f},{single_peak_valid_pair['p2'][1]:.2f})")
                split_line_source = 'single_peak_pair'

        has_first_slice_separation = any(sep.get('slice_idx') == 0 for sep in slice_separations)
        required_slices = 1 if (depth >= 1 or has_first_slice_separation) else min_slices_to_confirm
        if len(slice_separations) < required_slices:
            if slice_debug_info and debug_clustering:
                log.info(f"{indent}    [切片调试] 仅{len(slice_separations)}层支持 < {required_slices}层阈值")
            if _seg_ids is not None and len(slice_separations) > 0:
                seg_with_sep = set()
                for sep in slice_separations:
                    z = sep['z']
                    for si, sz in enumerate(slice_z_values):
                        if abs(z - sz) < 0.01:
                            seg_with_sep.add(_seg_ids[si])
                            break
                if len(seg_with_sep) >= 2:
                    if debug_clustering:
                        log.info(f"{indent}    [多段验证] {len(seg_with_sep)}个段有分离信号，通过!")
                else:
                    self._reg_leaf_bones(cluster, _bones)
                    return [cluster], 0
            else:
                self._reg_leaf_bones(cluster, _bones)
                return [cluster], 0

        if not vertical_dist_ok:
            if debug_clustering:
                log.info(f"{indent}    [切片分离] 竖直两组中心距<{min_peak_distance}m，判定为单树分叉/侧枝，取消分割")
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        vertical_viz = None
        split_plane_density_ok = True

        split_line_source = None
        if single_peak_valid_pair is not None:
            p1 = np.array(single_peak_valid_pair['p1'])
            p2 = np.array(single_peak_valid_pair['p2'])
            split_line_source = 'single_peak_pair'
            mid_xy_preset = np.array(single_peak_valid_pair['mid_xy'])
            direction_preset = np.array(single_peak_valid_pair['direction'])
        elif full_height_peaks is not None and len(full_height_peaks) >= 2:
            peaks_sorted = sorted(full_height_peaks, key=lambda p: -p[2])
            p1 = np.array([peaks_sorted[0][0], peaks_sorted[0][1]])
            p2 = np.array([peaks_sorted[1][0], peaks_sorted[1][1]])
            split_line_source = 'full_height_top2'
            mid_xy_preset = None
            direction_preset = None
        elif peak_group_centers is not None:
            p1 = np.array(peak_group_centers['center1'])
            p2 = np.array(peak_group_centers['center2'])
            split_line_source = 'hierarchical_groups'
            mid_xy_preset = None
            direction_preset = None
        else:
            mid_xy_preset = None
            direction_preset = None

        if split_line_source is not None:
            center_dist = np.linalg.norm(p2 - p1)

            if direction_preset is not None:
                direction = direction_preset
            else:
                direction = p2 - p1
                direction = direction / (np.linalg.norm(direction) + 1e-10)

            cylinder_radius = 999.0
            z_lo = z_min_full
            z_hi = z_max_full

            cluster_pos_np = pos[cluster].cpu().numpy()
            pts_xy = cluster_pos_np[:, :2]
            pts_z = cluster_pos_np[:, 2]

            if mid_xy_preset is not None:
                mid_xy = mid_xy_preset
                if debug_clustering:
                    log.info(f"{indent}    [竖直切割] 分割面位置: 预设点({mid_xy[0]:.2f},{mid_xy[1]:.2f})")
            else:
                n_samples = 20
                t_values = np.linspace(0.2, 0.8, n_samples)
                sample_positions = [p1 + t * (p2 - p1) for t in t_values]

                densities_along_line = []
                search_width = 0.3
                for sp in sample_positions:
                    proj_dist = np.abs((pts_xy - sp) @ np.array([-direction[1], direction[0]]))
                    along_line_dist = np.abs((pts_xy - sp) @ direction)
                    near_sample = (proj_dist < search_width) & (along_line_dist < search_width)
                    densities_along_line.append(near_sample.sum())

                min_density_idx = np.argmin(densities_along_line)
                mid_xy = sample_positions[min_density_idx]

                if debug_clustering:
                    min_density = densities_along_line[min_density_idx]
                    mid_density_at_center = densities_along_line[len(densities_along_line)//2] if len(densities_along_line) > 0 else 0
                    log.info(f"{indent}    [竖直切割] 分割面位置: 密度最低点({mid_xy[0]:.2f},{mid_xy[1]:.2f}), 密度{min_density}点 (中点密度{mid_density_at_center}点)")

            dist_to_mid = np.linalg.norm(pts_xy - mid_xy, axis=1)
            in_cylinder = (dist_to_mid <= cylinder_radius) & (pts_z >= z_lo) & (pts_z <= z_hi)

            if in_cylinder.sum() > 0:
                pts_in_cyl = pts_xy[in_cylinder]
                z_in_cyl = pts_z[in_cylinder]

                signed_dist = (pts_in_cyl - mid_xy) @ direction

                split_plane_threshold = 0.2
                near_plane = np.abs(signed_dist) < split_plane_threshold
                n_near_plane = near_plane.sum()
                n_total = len(signed_dist)
                near_plane_ratio = n_near_plane / n_total if n_total > 0 else 0

                z_mid = (z_in_cyl.min() + z_in_cyl.max()) / 2

                region_left_bottom = (signed_dist < 0) & (z_in_cyl < z_mid)
                region_right_bottom = (signed_dist > 0) & (z_in_cyl < z_mid)
                region_left_top = (signed_dist < 0) & (z_in_cyl >= z_mid)
                region_right_top = (signed_dist > 0) & (z_in_cyl >= z_mid)

                n_left_bottom = region_left_bottom.sum()
                n_right_bottom = region_right_bottom.sum()
                n_left_top = region_left_top.sum()
                n_right_top = region_right_top.sum()
                n_bottom_total = n_left_bottom + n_right_bottom

                left_bottom_ratio = n_left_bottom / n_bottom_total if n_bottom_total > 0 else 0
                right_bottom_ratio = n_right_bottom / n_bottom_total if n_bottom_total > 0 else 0

                layer_height = 0.5
                min_continuity = 0.6
                min_points_per_layer = 4
                max_consecutive_empty = 4

                z_min_cyl = z_in_cyl.min()
                z_max_cyl = z_in_cyl.max()
                z_layers = np.arange(z_min_cyl, z_max_cyl + layer_height, layer_height)

                left_layers_with_points = 0
                right_layers_with_points = 0
                total_layers = 0

                left_has_points_per_layer = []
                right_has_points_per_layer = []

                for z_layer in z_layers[:-1]:
                    layer_mask = (z_in_cyl >= z_layer) & (z_in_cyl < z_layer + layer_height)
                    if layer_mask.sum() < min_points_per_layer:
                        continue
                    total_layers += 1

                    left_in_layer = (signed_dist < 0) & layer_mask
                    left_has_point = left_in_layer.sum() >= min_points_per_layer
                    if left_has_point:
                        left_layers_with_points += 1
                    left_has_points_per_layer.append(left_has_point)

                    right_in_layer = (signed_dist > 0) & layer_mask
                    right_has_point = right_in_layer.sum() >= min_points_per_layer
                    if right_has_point:
                        right_layers_with_points += 1
                    right_has_points_per_layer.append(right_has_point)

                left_continuity = left_layers_with_points / total_layers if total_layers > 0 else 0
                right_continuity = right_layers_with_points / total_layers if total_layers > 0 else 0
                min_continuity_both = min(left_continuity, right_continuity)
                continuity_fail_side = "左侧" if left_continuity < right_continuity else "右侧"
                continuity_fail_value = min(left_continuity, right_continuity)

                def max_consecutive_empty_layers(has_points_list):
                    max_empty = 0
                    current_empty = 0
                    for has_point in has_points_list:
                        if not has_point:
                            current_empty += 1
                            max_empty = max(max_empty, current_empty)
                        else:
                            current_empty = 0
                    return max_empty

                left_max_consecutive_empty = max_consecutive_empty_layers(left_has_points_per_layer)
                right_max_consecutive_empty = max_consecutive_empty_layers(right_has_points_per_layer)
                max_consecutive_empty_both = max(left_max_consecutive_empty, right_max_consecutive_empty)

                if total_layers >= 4:
                    bottom_n_layers = max(3, int(total_layers * (1.0 / 3.0)))
                    bottom_z_layers = z_layers[:bottom_n_layers]
                    bottom_left_with_points = 0
                    bottom_right_with_points = 0
                    bottom_total = 0
                    for i, z_layer in enumerate(bottom_z_layers[:-1]):
                        layer_mask = (z_in_cyl >= z_layer) & (z_in_cyl < z_layer + layer_height)
                        if layer_mask.sum() < min_points_per_layer:
                            continue
                        bottom_total += 1
                        left_in_layer = (signed_dist < 0) & layer_mask
                        if left_in_layer.sum() >= min_points_per_layer:
                            bottom_left_with_points += 1
                        right_in_layer = (signed_dist > 0) & layer_mask
                        if right_in_layer.sum() >= min_points_per_layer:
                            bottom_right_with_points += 1
                    if bottom_total >= 3:
                        left_missing = bottom_total - bottom_left_with_points
                        right_missing = bottom_total - bottom_right_with_points
                        side_missing = max(left_missing, right_missing)
                        _max_side_missing = max(2, int(np.ceil(bottom_total * 0.25)))
                        if side_missing > _max_side_missing:
                            split_plane_density_ok = False
                            if debug_clustering:
                                log.info(f"{indent}    [竖直切割] 下层{bottom_total}层中{continuity_fail_side}缺失{side_missing}层>{_max_side_missing}层 → 判定同树，拒绝分割")
                        elif min(bottom_left_with_points, bottom_right_with_points) / bottom_total < min_continuity:
                            split_plane_density_ok = False
                            if debug_clustering:
                                b_min_c = min(bottom_left_with_points, bottom_right_with_points) / bottom_total
                                log.info(f"{indent}    [竖直切割] 下层{bottom_total}层中{continuity_fail_side}连贯性{b_min_c:.0%}<{min_continuity:.0%} → 判定非同树，允许分割")

                if depth > 0 and split_line_source in ['hierarchical_groups', 'single_peak_pair']:
                    max_near_plane_ratio = 0.25
                    if debug_clustering:
                        if near_plane_ratio >= max_near_plane_ratio:
                            log.info(f"{indent}    [竖直切割] 分割面附近{near_plane_ratio:.0%}>={max_near_plane_ratio:.0%}（仅供参考，不阻断分割）")

                    if split_plane_density_ok and debug_clustering:
                        pts_left = pts_in_cyl[signed_dist < 0]
                        pts_right = pts_in_cyl[signed_dist > 0]
                        if len(pts_left) >= 10 and len(pts_right) >= 10:
                            center_left = pts_left.mean(axis=0)
                            center_right = pts_right.mean(axis=0)
                            radius_left = np.max(np.linalg.norm(pts_left - center_left, axis=1))
                            radius_right = np.max(np.linalg.norm(pts_right - center_right, axis=1))
                            circle_dist = np.linalg.norm(center_left - center_right)
                            log.info(f"{indent}    [竖直切割] 圆拟合(仅参考): 左圆r={radius_left:.2f}m, "
                                     f"右圆r={radius_right:.2f}m, 心距={circle_dist:.2f}m" +
                                     (" (重叠, 旧版会误杀此处)" if circle_dist < max(radius_left, radius_right) else ""))

                gt_in_cyl = None
                if gt_labels is not None:
                    gt_all = gt_labels[cluster.cpu().numpy()]
                    gt_in_cyl = gt_all[in_cylinder]

                full_signed_dist = (cluster_pos_np[:, :2] - mid_xy) @ direction
                full_z_values = cluster_pos_np[:, 2]
                gt_all_full = None
                if gt_labels is not None:
                    gt_all_full = gt_labels[cluster.cpu().numpy()]

                vertical_viz = {
                    'center1': tuple(p1.astype(float)),
                    'center2': tuple(p2.astype(float)),
                    'mid': tuple(mid_xy.astype(float)),
                    'direction': tuple(direction.astype(float)),
                    'cylinder_radius': cylinder_radius,
                    'z_range': (float(z_lo), float(z_hi)),
                    'center_dist': center_dist,
                    'signed_dist': signed_dist,
                    'z_values': z_in_cyl,
                    'gt_labels': gt_in_cyl,
                    'full_signed_dist': full_signed_dist,
                    'full_z_values': full_z_values,
                    'full_gt_labels': gt_all_full,
                    'n_points': int(in_cylinder.sum()),
                    'n_near_plane': int(n_near_plane),
                    'near_plane_ratio': float(near_plane_ratio),
                    'split_plane_threshold': float(split_plane_threshold),
                    'split_plane_density_ok': split_plane_density_ok,
                    'n_left_bottom': int(n_left_bottom),
                    'n_right_bottom': int(n_right_bottom),
                    'n_left_top': int(n_left_top),
                    'n_right_top': int(n_right_top),
                    'split_line_source': split_line_source,
                    'left_continuity': float(left_continuity),
                    'right_continuity': float(right_continuity),
                    'total_layers': int(total_layers),
                }
                for _sd in slice_density_maps:
                    if _sd.get('big_slice_label') == '全高下采样':
                        vertical_viz['split_plane_density_ok'] = split_plane_density_ok
                        _sd['vertical_split'] = vertical_viz
                        break
                if debug_clustering:
                    n_c1 = (signed_dist < 0).sum()
                    n_c2 = (signed_dist > 0).sum()
                    if split_line_source == 'full_height_top2':
                        src_label = '全高下采样top-2峰'
                    elif split_line_source == 'single_peak_pair':
                        src_label = '单峰遍历配对'
                    else:
                        src_label = '层次聚类两组中心'
                    log.info(f"{indent}    [竖直切割] 分割线来源={src_label}, 圆柱内{n_total}点，组1:{n_c1}点, 组2:{n_c2}点")
                    log.info(f"{indent}    [竖直切割] 分割面附近(|dist|<{split_plane_threshold}m): {n_near_plane}点 ({near_plane_ratio:.1%})")
                    log.info(f"{indent}    [竖直切割] 下方区域: 左下{n_left_bottom}点({left_bottom_ratio:.1%}), 右下{n_right_bottom}点({right_bottom_ratio:.1%})")
                    log.info(f"{indent}    [竖直切割] 垂直连贯性: 左侧{left_continuity:.0%}({left_layers_with_points}/{total_layers}层), 右侧{right_continuity:.0%}({right_layers_with_points}/{total_layers}层), 最多连续空缺{max_consecutive_empty_both}层")
                    log.info(f"{indent}    [竖直切割] {'检测通过，允许分割' if split_plane_density_ok else '否决，拒绝分割（同树误判）'}")

        if not split_plane_density_ok:
            disable_viz = slice_params.get('disable_slice_visualization', False)
            visualize_all = slice_params.get('visualize_all_clusters', False)
            visualize_ids = slice_params.get('visualize_cluster_ids', [])
            should_visualize = not disable_viz and (visualize_all or save_visualization)
            if visualize_ids and not disable_viz:
                should_visualize = cluster_idx in visualize_ids
            if should_visualize:
                if vertical_viz is not None:
                    for _sd in slice_density_maps:
                        _sd['vertical_split'] = vertical_viz
                self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent, gt_labels, cluster, None, tree_id_mapping, unique_id=len(cluster), _bones=_bones)
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        _eg_enabled = self.opt.get("embed_gate_enabled", False)
        if _eg_enabled and embed_logits is not None and len(valid_peak_centers) >= 2:
            try:
                _eg_block = self.opt.get("embed_gate_block", False)
                _eg_thr = float(self.opt.get("embed_gate_threshold", 0.03))
                _eg_top2 = sorted(valid_peak_centers, key=lambda v: -v[2])[:2]
                _eg_pos = pos[cluster].cpu().numpy()
                _eg_emb = F.normalize(embed_logits[cluster], dim=1)
                _eg_ctrs = []
                for _v in _eg_top2:
                    _dd = np.linalg.norm(_eg_pos[:, :2] - np.array([_v[0], _v[1]]), axis=1)
                    _sel = np.where(_dd < 0.3)[0]
                    if len(_sel) >= 5:
                        _ci = torch.from_numpy(_sel).to(_eg_emb.device)
                        _eg_ctrs.append(F.normalize(_eg_emb[_ci].mean(0, keepdim=True), dim=1)[0])
                if len(_eg_ctrs) == 2:
                    _eg_d = float(1 - (_eg_ctrs[0] * _eg_ctrs[1]).sum())
                    _eg_same = _eg_d < _eg_thr
                    log.info(f"{indent}[嵌入闸门] 聚类{cluster_idx}(深度{depth}): "
                             f"两峰嵌入距离={_eg_d:.4f}, 阈值={_eg_thr}, "
                             f"判定={'同树→拒绝分割' if _eg_same else '异树→允许分割'}"
                             f" [{'阻断' if _eg_block else 'Shadow'}]")
                    if _eg_block and _eg_same:
                        disable_viz = slice_params.get('disable_slice_visualization', False)
                        visualize_all = slice_params.get('visualize_all_clusters', False)
                        visualize_ids = slice_params.get('visualize_cluster_ids', [])
                        should_visualize = not disable_viz and (visualize_all or save_visualization)
                        if visualize_ids and not disable_viz:
                            should_visualize = cluster_idx in visualize_ids
                        if should_visualize:
                            if vertical_viz is not None:
                                for _sd in slice_density_maps:
                                    _sd['vertical_split'] = vertical_viz
                            self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent,
                                                           gt_labels, cluster, None, tree_id_mapping,
                                                           unique_id=len(cluster), _bones=_bones)
                        self._reg_leaf_bones(cluster, _bones)
                        return [cluster], 0
            except Exception as _eg_e:
                log.warning(f"{indent}[嵌入闸门] 计算失败(忽略): {_eg_e}")

        if debug_clustering:
            log.info(f"{indent}[切片分离] 聚类{cluster_idx}(深度{depth}): 确认分割！{len(slice_separations)}层支持")

        from skimage.segmentation import watershed

        cluster_pos_sub = pos[cluster]
        cluster_xy = cluster_pos_sub[:, :2].cpu().numpy()

        ws_slice = None
        ws_slice_label = None

        skeleton_rep_markers = None
        _vertical_split_passed = False
        for _sd in slice_density_maps:
            if _sd.get('big_slice_label') == '全高下采样':
                _vs = _sd.get('vertical_split', None)
                if _vs is not None and _vs.get('split_plane_density_ok', False):
                    _vertical_split_passed = True
                    break
        if _bones and not _vertical_split_passed:
            _rep_bones = [b for b in _bones if b.get('rep', True)]
            if len(_rep_bones) >= 2:
                _mk = []
                for _b in _rep_bones:
                    if 'peak_xy' in _b:
                        _mk.append((float(_b['peak_xy'][0]), float(_b['peak_xy'][1])))
                    else:
                        _sk0 = _b['skeleton']
                        _mk.append((float(_sk0[0, 0]), float(_sk0[0, 1])))
                _mk_uniq = []
                for _p in _mk:
                    if all(np.hypot(_p[0] - _q[0], _p[1] - _q[1]) >= 0.4 for _q in _mk_uniq):
                        _mk_uniq.append(_p)
                if len(_mk_uniq) >= 2:
                    skeleton_rep_markers = _mk_uniq

        if skeleton_rep_markers is not None:
            for _sd in slice_density_maps:
                if _sd.get('big_slice_label') == '全高下采样' and _sd.get('density_map') is not None:
                    _peaks = _sd.get('peak_positions', [])
                    if len(_peaks) >= 2:
                        ws_slice = _sd
                        ws_slice_label = '全高下采样(骨架marker)'
                        break
            if ws_slice is None:
                for _sd in slice_density_maps:
                    if _sd.get('big_slice_label') == '下段原始' and _sd.get('density_map') is not None:
                        ws_slice = _sd
                        ws_slice_label = '下段原始(骨架marker)'
                        break
            if ws_slice is not None:
                marker_xy = skeleton_rep_markers
                if debug_clustering:
                    log.info(f"{indent}[分水岭] 骨架代表线marker {len(marker_xy)}个(地形={ws_slice_label}): " +
                             ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in marker_xy))
        elif single_peak_valid_pair is not None:
            for _sd in slice_density_maps:
                if _sd.get('big_slice_label') == '全高下采样' and _sd.get('density_map') is not None:
                    ws_slice = _sd
                    ws_slice_label = '全高下采样(单峰遍历配对)'
                    break
            if ws_slice is not None:
                marker_xy = [single_peak_valid_pair['p1'][:2], single_peak_valid_pair['p2'][:2]]
                if debug_clustering:
                    log.info(f"{indent}[分水岭] 单峰遍历配对标记: " +
                             ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in marker_xy))
        else:
            for _sd in slice_density_maps:
                if _sd.get('big_slice_label') == '全高下采样' and _sd.get('density_map') is not None:
                    _peaks = _sd.get('peak_positions', [])
                    if len(_peaks) >= 2:
                        ws_slice = _sd
                        ws_slice_label = '全高下采样'
                        break
                    elif depth > 0:
                        ws_slice_label = '全高下采样_1峰'

            if depth > 0 and ws_slice is None and ws_slice_label == '全高下采样_1峰':
                for _sd in slice_density_maps:
                    if _sd.get('slice_idx', -1) == 0 and _sd.get('density_map') is not None:
                        _peaks = _sd.get('peak_positions', [])
                        if len(_peaks) >= 2:
                            ws_slice = _sd
                            ws_slice_label = _sd.get('big_slice_label', '第一层切片')
                            if debug_clustering:
                                log.info(f"{indent}[分水岭] 全高下采样仅1峰，回退到{ws_slice_label}")
                            break

        if ws_slice is None:
            if debug_clustering:
                if ws_slice_label == '全高下采样_1峰':
                    log.info(f"{indent}[分水岭] 全高下采样仅1峰，第一层切片峰也<2，取消分割")
                else:
                    log.info(f"{indent}[分水岭] 无有效切片地形，取消分割")
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        if single_peak_valid_pair is None and skeleton_rep_markers is None:
            ws_peaks = ws_slice.get('peak_positions', [])
            if len(ws_peaks) < 2:
                if debug_clustering:
                    log.info(f"{indent}[分水岭] {ws_slice_label}峰<2，取消分割")
                self._reg_leaf_bones(cluster, _bones)
                return [cluster], 0

            marker_xy = None
            if len(valid_peak_centers) >= 3:
                _vp_cand = []
                for _vx, _vy, _vcnt, _vsl, _vlab in valid_peak_centers:
                    if any(np.hypot(_vx - _p[0], _vy - _p[1]) < 0.4 for _p in ws_peaks):
                        if all(np.hypot(_vx - _q[0], _vy - _q[1]) >= 0.4 for _q in _vp_cand):
                            _vp_cand.append((float(_vx), float(_vy)))
                if len(_vp_cand) >= 3:
                    marker_xy = _vp_cand
                    if debug_clustering:
                        log.info(f"{indent}[分水岭] 地形={ws_slice_label}，"
                                 f"用{len(_vp_cand)}个跨切片验证峰作标记: " +
                                 ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in marker_xy))

            if marker_xy is None:
                marker_xy = [p[:2] for p in sorted(ws_peaks, key=lambda p: -p[2])[:2]]
                if debug_clustering:
                    top2_sep = np.linalg.norm(np.array(marker_xy[0]) - np.array(marker_xy[1]))
                    log.info(f"{indent}[分水岭] 地形={ws_slice_label}，top-2峰间距{top2_sep:.2f}m，标记: " +
                             ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in marker_xy))

        density = ws_slice['density_map']
        grid_size = density.shape[0]
        ws_x_min = ws_slice['kde_x_min']
        ws_x_max = ws_slice['kde_x_max']
        ws_y_min = ws_slice['kde_y_min']
        ws_y_max = ws_slice['kde_y_max']
        xs = np.linspace(ws_x_min, ws_x_max, grid_size)
        ys = np.linspace(ws_y_min, ws_y_max, grid_size)

        markers = np.zeros(density.shape, dtype=np.int32)
        for i, (px, py) in enumerate(marker_xy):
            ix = int(np.argmin(np.abs(xs - px)))
            iy = int(np.argmin(np.abs(ys - py)))
            markers[iy, ix] = i + 1

        ws_labels = watershed(-density, markers)

        xi = np.clip(np.round((cluster_xy[:, 0] - ws_x_min) / (ws_x_max - ws_x_min + 1e-10) * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)
        yi = np.clip(np.round((cluster_xy[:, 1] - ws_y_min) / (ws_y_max - ws_y_min + 1e-10) * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)
        pt_labels = ws_labels[yi, xi]

        group_sizes = sorted([(l, int((pt_labels == l).sum())) for l in np.unique(pt_labels) if l >= 1], key=lambda s: -s[1])

        if debug_clustering:
            log.info(f"{indent}    [分水岭] 标记{len(marker_xy)}个 → 区域{len(group_sizes)}个: " +
                     ", ".join(f"区域{l}:{n}点" for l, n in group_sizes))

        _max_n = group_sizes[0][1] if group_sizes else 0
        _merged = True
        while _merged and len(group_sizes) >= 2:
            _merged = False
            for idx in range(len(group_sizes) - 1, -1, -1):
                l, n = group_sizes[idx]
                small_center = cluster_xy[pt_labels == l].mean(axis=0)
                best_l, best_d = None, float('inf')
                for j, (l2, n2) in enumerate(group_sizes):
                    if j == idx:
                        continue
                    c2 = cluster_xy[pt_labels == l2].mean(axis=0)
                    d = np.linalg.norm(c2 - small_center)
                    if d < best_d:
                        best_d, best_l = d, l2
                if n >= min_cluster_size and (n >= _max_n * 0.1 or best_d >= 0.6):
                    continue
                group_sizes.pop(idx)
                pt_labels[pt_labels == l] = best_l
                ws_labels[ws_labels == l] = best_l
                for gi2, (l2, n2) in enumerate(group_sizes):
                    if l2 == best_l:
                        group_sizes[gi2] = (l2, n2 + n)
                        break
                if debug_clustering:
                    log.info(f"{indent}    [分水岭] 区域{l}({n}点,距{best_d:.2f}m)并入最近区域{best_l}")
                _merged = True
                break

        if len(group_sizes) < 2:
            if debug_clustering:
                log.info(f"{indent}[分水岭] 有效区域<2，取消分割")
            _disable_viz = slice_params.get('disable_slice_visualization', False)
            _visualize_all = slice_params.get('visualize_all_clusters', False)
            if not _disable_viz and _visualize_all:
                self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent, gt_labels, cluster, None, tree_id_mapping, unique_id=len(cluster), _bones=_bones)
            self._reg_leaf_bones(cluster, _bones)
            return [cluster], 0

        if len(group_sizes) > 2:
            peak_center_map = {i + 1: np.asarray(marker_xy[i], dtype=np.float64)
                               for i in range(len(marker_xy))}
            while len(group_sizes) > 2:
                best_pair, best_d = None, float('inf')
                for i in range(len(group_sizes)):
                    li, _ni = group_sizes[i]
                    ci = peak_center_map.get(li)
                    if ci is None:
                        ci = cluster_xy[pt_labels == li].mean(axis=0)
                    for j in range(i + 1, len(group_sizes)):
                        lj, _nj = group_sizes[j]
                        cj = peak_center_map.get(lj)
                        if cj is None:
                            cj = cluster_xy[pt_labels == lj].mean(axis=0)
                        d = np.linalg.norm(ci - cj)
                        if d < best_d:
                            best_d, best_pair = d, (i, j)
                i, j = best_pair
                li, ni = group_sizes[i]
                lj, nj = group_sizes[j]
                ci = peak_center_map.get(li)
                if ci is None:
                    ci = cluster_xy[pt_labels == li].mean(axis=0)
                cj = peak_center_map.get(lj)
                if cj is None:
                    cj = cluster_xy[pt_labels == lj].mean(axis=0)
                peak_center_map[li] = (ci * ni + cj * nj) / (ni + nj)
                group_sizes[i] = (li, ni + nj)
                group_sizes.pop(j)
                pt_labels[pt_labels == lj] = li
                ws_labels[ws_labels == lj] = li
                if debug_clustering:
                    log.info(f"{indent}    [分水岭] 峰值组{lj}({nj}点)并入{li}({ni}点)，峰值中心距{best_d:.2f}m → 剩余{len(group_sizes)}组")

        groups = [(cluster[pt_labels == l], l) for l, n in group_sizes]

        if debug_clustering:
            log.info(f"{indent}[分水岭] 聚类{cluster_idx}(深度{depth}) 分割为{len(groups)}个区域: " +
                     ", ".join(f"{len(g)}点" for g, _l in groups))

        if gt_labels is not None and debug_clustering:
            for gi2, (g, _l) in enumerate(groups):
                g_gt = gt_labels[g.cpu()].numpy()
                unique_g, cnt_g = np.unique(g_gt[g_gt > 0], return_counts=True)
                info_g = [(_format_gt_id(gt), int(c)) for gt, c in sorted(zip(unique_g, cnt_g), key=lambda x: -x[1])] if len(unique_g) > 0 else []
                log.info(f"{indent}    [GT分布] 分割后 组{gi2+1}({len(g)}点): {info_g}")

        ws_viz = {'density': density, 'labels': ws_labels, 'xs': xs, 'ys': ys, 'markers': marker_xy}
        for _sd in slice_density_maps:
            _sd['watershed'] = ws_viz

        if vertical_viz is not None:
            for _sd in slice_density_maps:
                _sd['vertical_split'] = vertical_viz

        self._save_slice_visualization(slice_density_maps, cluster_idx, depth, indent, gt_labels, cluster, None, tree_id_mapping, unique_id=len(cluster), _bones=_bones)

        result_clusters = []
        total_split_count = 1
        max_depth = 2
        if depth < max_depth:
            for g, l in groups:
                ws_region = {
                    'labels': ws_labels, 'label': l, 'grid_size': grid_size,
                    'x_min': ws_x_min, 'x_max': ws_x_max, 'y_min': ws_y_min, 'y_max': ws_y_max,
                }
                sub_clusters, sub_splits = self._split_single_cluster_recursive(
                    g, cluster_idx, pos, offset_logits, embed_logits,
                    gt_labels, slice_params, tree_id_mapping, depth + 1, save_visualization=True, skip_size_check=True,
                    original_pos=original_pos, origin_id=origin_id, parent_split=None, ws_region=ws_region
                )
                result_clusters.extend(sub_clusters)
                total_split_count += sub_splits
        else:
            result_clusters.extend([g for g, _l in groups])

        if debug_clustering:
            log.info(f"{indent}    [完成] 聚类{cluster_idx}深度{depth}分水岭分割完成: 子聚类={len(result_clusters)}个, 累计分割{total_split_count}次")

        return result_clusters, total_split_count

    def _reg_leaf_bones(self, cluster, bones):
        try:
            if not hasattr(self, '_leaf_bone_map'):
                self._leaf_bone_map = {}
            if isinstance(cluster, torch.Tensor):
                _reps = [b for b in bones if b.get('rep', True)]
                if _reps:
                    self._leaf_bone_map[len(self._leaf_bone_map)] = {
                        'tensor': cluster.detach().cpu().sort().values,
                        'reps': _reps,
                    }
        except Exception:
            pass

    def _lookup_leaf_bones(self, cluster_pos_idx):
        try:
            if not hasattr(self, '_leaf_bone_map') or not self._leaf_bone_map:
                return []
            _c = cluster_pos_idx.detach().cpu().sort().values
            for _v in self._leaf_bone_map.values():
                if _v['tensor'].shape == _c.shape and torch.equal(_v['tensor'], _c):
                    return _v['reps']
        except Exception:
            pass
        return []

    def _merge_bones_at_intersections(self, bones, cluster_pos, indent, debug_clustering,
                                      merge_eps=0.5, start_alt=2.0, truncate=True):
        try:
            if len(bones) < 2:
                return bones
            z_ground = float(cluster_pos[:, 2].min().cpu()) if hasattr(cluster_pos[:, 2], 'cpu') \
                else float(cluster_pos[:, 2].min())

            valid = []
            for i, b in enumerate(bones):
                sk = b['skeleton']
                if sk is None or len(sk) < 2:
                    continue
                if float(sk[0, 2]) - z_ground > start_alt:
                    if debug_clustering:
                        log.info(f"{indent}    [骨架合并] 组{b['label']}: 起点离地{float(sk[0,2]) - z_ground:.1f}m>"
                                 f"{start_alt}m, 剔除(空中噪声)")
                    continue
                valid.append(i)
            if len(valid) < 2:
                return bones

            def _h_array(_b):
                _sk = _b['skeleton']
                return _sk[:, 2] - float(_sk[0, 2])

            def _pair_intersect(_i, _j):
                sk_i = bones[_i]['skeleton']
                sk_j = bones[_j]['skeleton']
                hi, hj = _h_array(bones[_i]), _h_array(bones[_j])
                h_max = min(float(hi[-1]), float(hj[-1]))
                if h_max < 0.6:
                    return None
                dists = []
                for k in range(1, len(sk_i)):
                    hk = float(hi[k])
                    if hk > h_max:
                        break
                    jk = int(np.argmin(np.abs(hj - hk)))
                    if abs(hj[jk] - hk) > 0.75:
                        dists.append(np.inf)
                    else:
                        dists.append(float(np.hypot(sk_i[k, 0] - sk_j[jk, 0], sk_i[k, 1] - sk_j[jk, 1])))
                if len(dists) < 3:
                    return None
                darr = np.array(dists)
                n = len(darr)
                for k in range(n):
                    if darr[k] < merge_eps:
                        rest = darr[k:]
                        if (rest < merge_eps).mean() >= 0.9:
                            return k + 1
                return None

            n_b = len(bones)
            parent = list(range(n_b))

            def _find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a, b):
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            for ai in range(len(valid)):
                for bi in range(ai + 1, len(valid)):
                    i, j = valid[ai], valid[bi]
                    i_ij = _pair_intersect(i, j)
                    i_ji = _pair_intersect(j, i)
                    if i_ij is not None or i_ji is not None:
                        _union(i, j)

            groups = {}
            for i in valid:
                groups.setdefault(_find(i), []).append(i)
            merged_out = list(bones)
            for i in valid:
                merged_out[i]['rep'] = True
            for g in groups.values():
                if len(g) < 2:
                    continue
                rep = max(g, key=lambda i: (bones[i].get('n_pts_layer1', 0), len(bones[i]['skeleton'])))
                for i in g:
                    if i == rep:
                        continue
                    if not truncate:
                        merged_out[i]['rep'] = False
                        if debug_clustering:
                            log.info(f"{indent}    [骨架合并] 组{bones[rep]['label']}(代表,{bones[rep].get('n_pts_layer1',0)}点) "
                                     f"副线组{bones[i]['label']}: 同树分组(保留原样)")
                        continue
                    i_rep = _pair_intersect(i, rep)
                    keep_n = i_rep if i_rep is not None else None
                    if keep_n is None or keep_n < 2:
                        merged_out[i] = None
                        if debug_clustering:
                            log.info(f"{indent}    [骨架合并] 组{bones[rep]['label']}(代表) 副线组{bones[i]['label']}: "
                                     f"无独立底部段, 整条删除")
                    else:
                        sk = merged_out[i]['skeleton']
                        merged_out[i] = dict(bones[i])
                        merged_out[i]['skeleton'] = sk[:keep_n].copy()
                        merged_out[i]['rep'] = False
                        if debug_clustering:
                            log.info(f"{indent}    [骨架合并] 组{bones[rep]['label']}(代表) 副线组{bones[i]['label']}: "
                                     f"交点第{keep_n}层, 截断保留{keep_n}点"
                                     f"({float(sk[0,2]):.2f}~{float(sk[keep_n-1,2]):.2f})")

            result = [b for b in merged_out if b is not None]
            if debug_clustering and len(result) < len(bones):
                log.info(f"{indent}    [骨架合并] {len(bones)}条 → {len(result)}条 (交点合并多干线, 每组保留代表)")
            return result
        except Exception as e:
            log.warning(f"{indent}[骨架合并] 异常, 跳过合并: {e}")
            return bones

    def _estimate_wood_height(self, cluster_indices, pos, trunk_radius=0.5, max_branch_dist=1.0):
        cluster_pos = pos[cluster_indices]
        cluster_xy = cluster_pos[:, :2].cpu().numpy()
        cluster_z = cluster_pos[:, 2].cpu().numpy()

        if len(cluster_z) == 0:
            return 0.0

        z_min = cluster_z.min()
        bottom_mask = cluster_z < (z_min + 0.5)
        if bottom_mask.sum() == 0:
            return z_min

        bottom_xy = cluster_xy[bottom_mask]
        center_x = np.median(bottom_xy[:, 0])
        center_y = np.median(bottom_xy[:, 1])

        distances = np.sqrt(
            (cluster_xy[:, 0] - center_x)**2 +
            (cluster_xy[:, 1] - center_y)**2
        )
        trunk_mask = distances < trunk_radius

        trunk_z_values = cluster_z[trunk_mask]
        if len(trunk_z_values) == 0:
            return z_min
        z_max_trunk = trunk_z_values.max()

        slice_height = 0.3
        z_current = z_max_trunk
        empty_layers = 0
        max_empty_layers = 2

        while z_current < cluster_z.max() and empty_layers < max_empty_layers:
            next_layer_mask = (
                (cluster_z >= z_current) &
                (cluster_z < z_current + slice_height) &
                trunk_mask
            )

            if next_layer_mask.sum() >= 3:
                z_max_trunk = z_current + slice_height
                empty_layers = 0
            else:
                current_z_mask = (
                    (cluster_z >= z_current) &
                    (cluster_z < z_current + slice_height)
                )

                if current_z_mask.sum() > 0:
                    current_xy = cluster_xy[current_z_mask]
                    current_distances = np.sqrt(
                        (current_xy[:, 0] - center_x)**2 +
                        (current_xy[:, 1] - center_y)**2
                    )

                    expand_indices = np.where(current_z_mask)[0]
                    close_points = current_distances < max_branch_dist

                    if close_points.sum() >= 1:
                        z_max_trunk = z_current + slice_height
                        trunk_mask[expand_indices[close_points]] = True
                        empty_layers = 0
                    else:
                        empty_layers += 1
                else:
                    empty_layers += 1

            z_current += slice_height

        return z_max_trunk

    def _save_peak_tracking_visualization(self, cluster, pos, global_peaks, peak_heights, tracking_radius,
                                          cluster_z_min, cluster_z_max, slice_height, peak_min_samples, min_peak_distance,
                                          initial_slice_z_max=None):
        try:
            import matplotlib.pyplot as plt
            import os
            from sklearn.cluster import DBSCAN

            viz_dir = "peak_tracking_viz"
            if not os.path.exists(viz_dir):
                os.makedirs(viz_dir)

            full_cluster_pos = pos[cluster]
            full_cluster_z = full_cluster_pos[:, 2].cpu().numpy()
            full_cluster_xy = full_cluster_pos[:, :2].cpu().numpy()

            viz_start_z = initial_slice_z_max if initial_slice_z_max is not None else -14.0

            all_z_max = [peak_heights[i]['z_max_slice'] for i in range(len(peak_heights))]
            viz_z_max = max(all_z_max)

            key_heights = []
            viz_slice_height = 0.6
            z = viz_start_z + viz_slice_height
            while z <= viz_z_max + viz_slice_height:
                key_heights.append(z)
                z += viz_slice_height

            max_layers = 40
            if len(key_heights) > max_layers:
                key_heights = key_heights[:max_layers]

            if len(key_heights) == 0:
                key_heights.append(viz_start_z)

            log.info(f"    [峰值追踪可视化] 显示{len(key_heights)}层，从z={key_heights[0]:.1f}m到z={key_heights[-1]:.1f}m")

            n_heights = len(key_heights)
            n_peaks = len(global_peaks)

            fig, axes = plt.subplots(n_peaks, n_heights, figsize=(4*n_heights, 4*n_peaks))
            if n_peaks == 1:
                axes = axes.reshape(1, -1)
            if n_heights == 1:
                axes = axes.reshape(-1, 1)

            for peak_idx, peak in enumerate(global_peaks):
                peak_center = peak['center']

                for height_idx, z_height in enumerate(key_heights):
                    ax = axes[peak_idx, height_idx]

                    slice_mask = (full_cluster_z >= z_height - 0.3) & \
                                (full_cluster_z < z_height + 0.3)
                    slice_xy = full_cluster_xy[slice_mask]

                    if len(slice_xy) < 5:
                        ax.text(0.5, 0.5, f"z={z_height:.1f}m\n点数<5",
                               transform=ax.transAxes, ha='center', va='center')
                        ax.set_xlim(-10, 10)
                        ax.set_ylim(-10, 10)
                        continue

                    ax.scatter(slice_xy[:, 0], slice_xy[:, 1], c='gray', s=2, alpha=0.3)

                    ax.scatter([peak_center[0]], [peak_center[1]],
                              c='red', s=100, marker='x', linewidths=2, label='Peak Center')

                    circle = plt.Circle(peak_center, tracking_radius,
                                       fill=False, color='blue', linestyle='--', linewidth=1)
                    ax.add_patch(circle)

                    distances = np.sqrt(
                        (slice_xy[:, 0] - peak_center[0])**2 +
                        (slice_xy[:, 1] - peak_center[1])**2
                    )
                    radius_mask = distances < tracking_radius
                    radius_points = slice_xy[radius_mask]

                    if len(radius_points) > 0:
                        ax.scatter(radius_points[:, 0], radius_points[:, 1],
                                  c='green', s=5, alpha=0.7, label='In Radius')

                    clustering = DBSCAN(eps=min_peak_distance, min_samples=peak_min_samples).fit(slice_xy)
                    labels = clustering.labels_
                    unique_labels = set(labels) - {-1}

                    for label in unique_labels:
                        peak_points = slice_xy[labels == label]
                        center_x = peak_points[:, 0].mean()
                        center_y = peak_points[:, 1].mean()
                        ax.scatter([center_x], [center_y],
                                  c='cyan', s=50, marker='o', alpha=0.8)

                    is_continuous = z_height <= peak_heights[peak_idx]['z_max_slice']
                    status = "连续" if is_continuous else "中断"

                    ax.set_title(f"峰值{peak_idx+1}, z={z_height:.1f}m\n{status}, {len(radius_points)}点")
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    ax.set_aspect('equal')
                    ax.legend(loc='upper right', fontsize=6)

            plt.tight_layout()
            viz_path = os.path.join(viz_dir, f"cluster_6_peak_tracking.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            log.info(f"    [峰值追踪可视化] 保存: {viz_path}")

        except Exception as e:
            log.warning(f"    [峰值追踪可视化] 失败: {e}")

    def _save_base_skeleton_visualization(self, bones, pts_np, cluster_idx, depth, n_total_pts, indent="",
                                          gt_labels=None, cluster=None):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D

            viz_dir = "skeleton_viz"
            if not os.path.exists(viz_dir):
                os.makedirs(viz_dir)

            gt_vals = None
            if gt_labels is not None and cluster is not None:
                try:
                    gt_vals = gt_labels[cluster.cpu()].numpy()
                except Exception:
                    gt_vals = None

            try:
                if gt_vals is not None:
                    _uids = sorted(set(int(v) for v in gt_vals[gt_vals > 0]))
                    _map_disp = ""
                    try:
                        _has_orig = getattr(self.input, 'original_instance_labels', None) is not None
                        if _has_orig:
                            _map_disp = " (original直显=TreeN, mapping不适用)"
                        else:
                            _tmap = getattr(self.input, 'tree_id_mapping', None)
                            if isinstance(_tmap, list) and len(_tmap) > 0:
                                _tmap = _tmap[0] if isinstance(_tmap[0], dict) else None
                            if isinstance(_tmap, dict) and _uids:
                                _mapped = sorted(set(int(_tmap.get(u, u)) for u in _uids))
                                _map_disp = f", 经tree_id_mapping→Tree{_mapped}"
                                _samples = {u: _tmap.get(u, u) for u in _uids}
                                _map_disp += f" (uid→orig样例: {_samples})"
                    except Exception:
                        pass
                    _xy_min = pts_np[:, :2].min(axis=0)
                    _xy_max = pts_np[:, :2].max(axis=0)
                    _z_lo = float(pts_np[:, 2].min())
                    _z_hi = float(pts_np[:, 2].max())
                    log.info(f"[骨架图对账] cluster_{cluster_idx} depth{depth} wood={len(pts_np)}点: "
                             f"图例GT uid集合={_uids}{_map_disp} | wood XY范围"
                             f"[{_xy_min[0]:.2f},{_xy_max[0]:.2f}]×[{_xy_min[1]:.2f},{_xy_max[1]:.2f}] "
                             f"Z[{_z_lo:.2f},{_z_hi:.2f}]m")
            except Exception:
                pass

            _bg = pts_np
            _bg_gt = gt_vals
            if len(_bg) > 8000:
                _idx = np.random.choice(len(_bg), 8000, replace=False)
                _bg = pts_np[_idx]
                if _bg_gt is not None:
                    _bg_gt = _bg_gt[_idx]

            def _gt_rgba(tid):
                if _bg_gt is None or tid <= 0:
                    return (0.65, 0.65, 0.65, 1.0)
                import colorsys
                h = (float(tid) * 0.61803398875) % 1.0
                r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.9)
                return (r, g, b, 1.0)

            colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'cyan', 'magenta']
            fig = plt.figure(figsize=(20, 8))
            ax_xz = fig.add_subplot(1, 3, 1)
            ax_yz = fig.add_subplot(1, 3, 2)
            ax_3d = fig.add_subplot(1, 3, 3, projection='3d')

            if _bg_gt is not None:
                ax_xz.scatter(_bg[:, 0], _bg[:, 2], s=3, c=[_gt_rgba(v) for v in _bg_gt], alpha=1.0, linewidths=0)
                ax_yz.scatter(_bg[:, 1], _bg[:, 2], s=3, c=[_gt_rgba(v) for v in _bg_gt], alpha=1.0, linewidths=0)
                ax_3d.scatter(_bg[:, 0], _bg[:, 1], _bg[:, 2], s=5,
                              c=[_gt_rgba(v) for v in _bg_gt], linewidths=0, depthshade=False)
            else:
                ax_xz.scatter(_bg[:, 0], _bg[:, 2], s=3, c='lightgray', alpha=1.0, linewidths=0)
                ax_yz.scatter(_bg[:, 1], _bg[:, 2], s=3, c='lightgray', alpha=1.0, linewidths=0)
                ax_3d.scatter(_bg[:, 0], _bg[:, 1], _bg[:, 2], s=5,
                              c=(0.65, 0.65, 0.65, 1.0), linewidths=0, depthshade=False)

            for _bi, _b in enumerate(bones):
                _c = colors[_bi % len(colors)]
                _sk = _b['skeleton']
                _lab = _b['label']
                ax_xz.plot(_sk[:, 0], _sk[:, 2], '-o', color=_c, ms=3.5, lw=1.3,
                           label=f"G{_lab} ({len(_sk)}pts)")
                ax_yz.plot(_sk[:, 1], _sk[:, 2], '-o', color=_c, ms=3.5, lw=1.3, label=f"G{_lab}")
                ax_xz.scatter([_sk[0, 0]], [_sk[0, 2]], marker='*', s=130, color=_c, edgecolors='white', zorder=5)
                ax_yz.scatter([_sk[0, 1]], [_sk[0, 2]], marker='*', s=130, color=_c, edgecolors='white', zorder=5)
                ax_xz.scatter([_sk[-1, 0]], [_sk[-1, 2]], marker='^', s=60, color=_c, edgecolors='white', zorder=5)
                ax_yz.scatter([_sk[-1, 1]], [_sk[-1, 2]], marker='^', s=60, color=_c, edgecolors='white', zorder=5)
                ax_3d.plot(_sk[:, 0], _sk[:, 1], _sk[:, 2], '-o', color=_c, ms=5, lw=2.0, alpha=0.95,
                           label=f"G{_lab} ({len(_sk)}pts)")
                ax_3d.scatter([_sk[0, 0]], [_sk[0, 1]], [_sk[0, 2]], marker='*', s=180, color=_c,
                              edgecolors='black', linewidths=0.5, zorder=10)
                ax_3d.scatter([_sk[-1, 0]], [_sk[-1, 1]], [_sk[-1, 2]], marker='^', s=90, color=_c,
                              edgecolors='black', linewidths=0.5, zorder=10)

            _z_min_all, _z_max_all = float(_bg[:, 2].min()), float(_bg[:, 2].max())
            for _ax in (ax_xz, ax_yz):
                _ax.set_ylim(_z_min_all - 1.0, _z_max_all + 1.0)
                _ax.set_ylabel('Z (m)')
                _ax.legend(loc='lower right', fontsize=8)
            ax_xz.set_xlabel('X (m)')
            ax_yz.set_xlabel('Y (m)')
            ax_xz.set_title('X-Z projection (upward from base)')
            ax_yz.set_title('Y-Z projection (upward from base)')

            ax_3d.set_xlabel('X (m)')
            ax_3d.set_ylabel('Y (m)')
            ax_3d.set_zlabel('Z (m)')
            ax_3d.set_zlim(_z_min_all - 1.0, _z_max_all + 1.0)
            ax_3d.set_title('3D (GT-colored wood pts, translucent)')
            ax_3d.view_init(elev=18, azim=-58)
            ax_3d.legend(loc='upper right', fontsize=7)

            if _bg_gt is not None:
                _unique_ids = sorted(set(_bg_gt[_bg_gt > 0]))
                if _unique_ids:
                    _tmap = None
                    try:
                        _has_orig = getattr(self.input, 'original_instance_labels', None) is not None
                        if not _has_orig:
                            _tmap = getattr(self.input, 'tree_id_mapping', None)
                            if isinstance(_tmap, list) and len(_tmap) > 0:
                                _tmap = _tmap[0] if isinstance(_tmap[0], dict) else None
                            if not isinstance(_tmap, dict):
                                _tmap = None
                    except Exception:
                        _tmap = None
                    ax_inset = fig.add_axes([0.88, 0.55, 0.11, 0.35])
                    ax_inset.axis('off')
                    ax_inset.set_title('GT Tree ID', fontsize=8, pad=3)
                    for _tid in _unique_ids:
                        _color = _gt_rgba(_tid)
                        _orig = _tmap.get(int(_tid), int(_tid)) if _tmap else int(_tid)
                        _lab = f'Tree {_orig}' if _orig == int(_tid) else f'Tree {_orig} (uid{int(_tid)})'
                        ax_inset.bar(0, 0, color=_color, label=_lab, linewidth=0)
                    ax_inset.legend(loc='center', ncol=1, fontsize=7, framealpha=0.9,
                                   handlelength=1.2, handleheight=0.8)

            fig.suptitle(f"Skeleton cluster_{cluster_idx} depth{depth} wood={n_total_pts}pts bones={len(bones)}",
                         fontsize=12)

            plt.tight_layout()
            viz_path = os.path.join(viz_dir, f"cluster_{cluster_idx}_depth{depth}_{n_total_pts}_skeleton.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            log.info(f"{indent}[骨架可视化] 保存: {viz_path} ({len(bones)}棵树)")
        except Exception as e:
            log.warning(f"{indent}[骨架可视化] 失败: {e}")

    def _save_slice_visualization(self, slice_density_maps, cluster_idx, depth, indent, gt_labels=None, cluster=None, actual_split=None, tree_id_mapping=None, unique_id=None, _bones=None):
        try:
            import matplotlib
            import matplotlib.pyplot as plt
            import os
            import matplotlib.cm as cm
            from scipy.stats import gaussian_kde

            matplotlib.rcParams['font.sans-serif'] = ['AR PL UKai CN', 'Noto Sans CJK JP', 'AR PL UMing CN', 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False

            def _format_gt_id(gt_id):
                if tree_id_mapping and isinstance(tree_id_mapping, dict) and int(gt_id) in tree_id_mapping:
                    return f"Tree{tree_id_mapping[int(gt_id)]}"
                return f"Tree{int(gt_id)}"

            def _treeid_color(tid):
                if tid <= 0:
                    return [0.5, 0.5, 0.5]
                import colorsys
                h = (tid * 0.61803398875) % 1.0
                r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
                return [r, g, b]

            n_slices = len(slice_density_maps)
            if n_slices == 0:
                return

            viz_dir = "slice_viz"
            if not os.path.exists(viz_dir):
                os.makedirs(viz_dir)

            extra_vertical_cols = 0

            n_methods = 2
            n_cols = 1 + n_methods + 1 + 1 + extra_vertical_cols
            extra_split_start_col = 5
            n_slices_viz = n_slices
            n_rows = n_slices_viz

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
            axes = np.atleast_2d(axes)

            def _mark_peaks(ax, peaks):
                if len(peaks) > 0:
                    for i, (px, py, pd) in enumerate(peaks):
                        ax.scatter([px], [py], c='lime', s=150, marker='*', edgecolors='white', linewidths=2)
                        ax.annotate(f'{i+1}', (px, py), fontsize=10, color='white', ha='center', va='center', fontweight='bold')

            def _finalize_ax(ax, title):
                ax.set_title(title)
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.set_aspect('equal')
                ax.set_xlim(global_x_min, global_x_max)
                ax.set_ylim(global_y_min, global_y_max)

            cluster_gt = None
            if gt_labels is not None and cluster is not None:
                cluster_gt = gt_labels[cluster.cpu()].numpy()

            all_xy = np.vstack([slice_data['slice_xy'] for slice_data in slice_density_maps])
            global_x_min = all_xy[:, 0].min() - 0.5
            global_x_max = all_xy[:, 0].max() + 0.5
            global_y_min = all_xy[:, 1].min() - 0.5
            global_y_max = all_xy[:, 1].max() + 0.5
            global_x_range = global_x_max - global_x_min
            global_y_range = global_y_max - global_y_min

            for idx, slice_data in enumerate(slice_density_maps[:n_slices_viz]):
                col_base = 0
                row = idx

                z = slice_data['z']
                z1 = slice_data.get('z1', z + 2.0)
                peaks = slice_data['peak_positions']
                slice_xy = slice_data['slice_xy']
                slice_indices = slice_data.get('slice_indices', None)
                using_expanded = slice_data.get('using_expanded', False)
                use_kde = slice_data.get('use_kde', False)
                density_map = slice_data.get('density_map', None)
                kde_bandwidth = slice_data.get('kde_bandwidth') or 0.3

                x_min, x_max = global_x_min, global_x_max
                y_min, y_max = global_y_min, global_y_max
                x_range = global_x_range

                kde_x_min = slice_data.get('kde_x_min')
                kde_x_max = slice_data.get('kde_x_max')
                kde_y_min = slice_data.get('kde_y_min')
                kde_y_max = slice_data.get('kde_y_max')
                y_range = global_y_range

                ax1 = axes[row, col_base]

                slice_treeid = slice_data.get('slice_treeid', None)
                if slice_treeid is not None:
                    unique_gts = np.unique(slice_treeid[slice_treeid > 0])
                    if len(unique_gts) > 0:
                        for gt_val in unique_gts:
                            mask = slice_treeid == gt_val
                            label = _format_gt_id(gt_val)
                            ax1.scatter(slice_xy[mask, 0], slice_xy[mask, 1],
                                      c=[_treeid_color(int(gt_val))], s=8, alpha=0.8,
                                      label=label, edgecolors='white', linewidths=0.3)
                        if (slice_treeid == 0).any():
                            ax1.scatter(slice_xy[slice_treeid == 0, 0], slice_xy[slice_treeid == 0, 1],
                                      c='gray', s=5, alpha=0.5, label='No GT')
                    else:
                        ax1.scatter(slice_xy[:, 0], slice_xy[:, 1], c='blue', s=5, alpha=0.6, label='Points')
                elif not using_expanded and cluster_gt is not None and slice_indices is not None:
                    if slice_indices.max() < len(cluster_gt):
                        slice_gt = cluster_gt[slice_indices]
                        unique_gts = np.unique(slice_gt[slice_gt > 0])
                        if len(unique_gts) > 0:
                            colors = cm.tab20(np.linspace(0, 1, max(20, len(unique_gts)+1)))
                            for i, gt_val in enumerate(unique_gts):
                                mask = slice_gt == gt_val
                                color_idx = int(gt_val) % 20
                                label = _format_gt_id(gt_val)
                                ax1.scatter(slice_xy[mask, 0], slice_xy[mask, 1],
                                          c=[colors[color_idx]], s=8, alpha=0.8, label=label, edgecolors='white', linewidths=0.3)
                            if (slice_gt == 0).any():
                                ax1.scatter(slice_xy[slice_gt==0, 0], slice_xy[slice_gt==0, 1],
                                          c='gray', s=5, alpha=0.5, label='No GT')
                        else:
                            ax1.scatter(slice_xy[:, 0], slice_xy[:, 1], c='blue', s=5, alpha=0.6, label='Points')
                    else:
                        ax1.scatter(slice_xy[:, 0], slice_xy[:, 1], c='blue', s=5, alpha=0.6, label='Points')
                else:
                    label = f'Points ({len(slice_xy)})' if using_expanded else 'Points'
                    ax1.scatter(slice_xy[:, 0], slice_xy[:, 1], c='lime', s=8, alpha=0.7, label=label, edgecolors='white', linewidths=0.3)

                if len(peaks) > 0:
                    for i, (px, py, pd) in enumerate(peaks):
                        ax1.scatter([px], [py], c='red', s=150, marker='*', edgecolors='black', linewidths=1)
                        ax1.annotate(f'{i+1}', (px, py), fontsize=10, color='white', ha='center', va='center', fontweight='bold')

                if len(peaks) >= 2:
                    peaks_sorted = sorted(peaks, key=lambda p: -p[2])
                    p1, p2 = peaks_sorted[0][:2], peaks_sorted[1][:2]
                    mid_x = (p1[0] + p2[0]) / 2
                    mid_y = (p1[1] + p2[1]) / 2
                    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                    nx, ny = -dy, dx
                    length = np.sqrt(nx**2 + ny**2)
                    if length > 0:
                        nx, ny = nx/length, ny/length
                    line_length = max(x_range, y_range, 1.0) * 0.6
                    ax1.plot([mid_x - nx*line_length, mid_x + nx*line_length],
                            [mid_y - ny*line_length, mid_y + ny*line_length],
                            'r--', linewidth=2, label='Split Line')

                if actual_split is not None:
                    act_mid = actual_split['mid']
                    act_normal = actual_split['normal']
                    act_perp = (-act_normal[1], act_normal[0])
                    line_length = max(x_range, y_range, 1.0) * 0.8
                    ax1.plot([act_mid[0] - act_perp[0]*line_length, act_mid[0] + act_perp[0]*line_length],
                            [act_mid[1] - act_perp[1]*line_length, act_mid[1] + act_perp[1]*line_length],
                            'm-', linewidth=3, label='Actual Split')

                ws_viz = slice_data.get('watershed', None)
                if ws_viz is not None:
                    n_ws = ws_viz['labels'].max()
                    if n_ws >= 1:
                        ax1.contour(ws_viz['xs'], ws_viz['ys'], ws_viz['labels'].astype(float),
                                    levels=np.arange(0.5, n_ws + 1.5, 1.0), colors='black', linewidths=1.5)

                _is_big = slice_data.get('is_big_slice', False)
                _big_label = slice_data.get('big_slice_label', '')
                if _is_big:
                    if _big_label:
                        ax1.set_title(f'大切片{_big_label}[{z:.2f}m~{z1:.2f}m] ({len(slice_xy)}pts, {len(peaks)}peaks)')
                    else:
                        ax1.set_title(f'大切片[{z:.2f}m~{z1:.2f}m] ({len(slice_xy)}pts, {len(peaks)}peaks)')
                else:
                    ax1.set_title(f'z={z:.2f}m Point Clusters ({len(slice_xy)}pts, {len(peaks)}peaks)')
                ax1.set_xlabel('X (m)')
                ax1.set_ylabel('Y (m)')
                ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=6, ncol=1)
                ax1.grid(True, alpha=0.3)
                ax1.set_aspect('equal')
                ax1.set_xlim(global_x_min, global_x_max)
                ax1.set_ylim(global_y_min, global_y_max)

                ax2 = axes[row, col_base + 1]

                if density_map is not None and kde_x_min is not None:
                    viz_x_min, viz_x_max = kde_x_min, kde_x_max
                    viz_y_min, viz_y_max = kde_y_min, kde_y_max
                elif len(slice_xy) >= 3:
                    try:
                        viz_x_min, viz_x_max = slice_xy[:, 0].min() - 0.5, slice_xy[:, 0].max() + 0.5
                        viz_y_min, viz_y_max = slice_xy[:, 1].min() - 0.5, slice_xy[:, 1].max() + 0.5
                        grid_res = 100
                        X = np.linspace(viz_x_min, viz_x_max, grid_res)
                        Y = np.linspace(viz_y_min, viz_y_max, grid_res)
                        xx, yy = np.meshgrid(X, Y)
                        grid_coords = np.vstack([xx.ravel(), yy.ravel()])

                        kde = gaussian_kde(slice_xy.T, bw_method=kde_bandwidth)
                        density = kde(grid_coords).reshape(xx.shape)
                        density_map = density / (density.max() + 1e-10)
                    except:
                        density_map = None
                        viz_x_min, viz_x_max = x_min, x_max
                        viz_y_min, viz_y_max = y_min, y_max
                else:
                    viz_x_min, viz_x_max = x_min, x_max
                    viz_y_min, viz_y_max = y_min, y_max

                if density_map is not None:
                    grid_res = density_map.shape[0]
                    X = np.linspace(viz_x_min, viz_x_max, grid_res)
                    Y = np.linspace(viz_y_min, viz_y_max, grid_res)
                    contour = ax2.contourf(X, Y, density_map, levels=20, cmap='jet', alpha=0.7)
                    plt.colorbar(contour, ax=ax2, label='Density', fraction=0.046, pad=0.04)
                else:
                    ax2.text(0.5, 0.5, 'KDE Failed', ha='center', va='center', transform=ax2.transAxes)

                if len(peaks) > 0:
                    for i, (px, py, pd) in enumerate(peaks):
                        ax2.scatter([px], [py], c='lime', s=150, marker='*', edgecolors='white', linewidths=2)
                        ax2.annotate(f'{i+1}', (px, py), fontsize=10, color='white', ha='center', va='center', fontweight='bold')

                _density_title = f'KDE (bw={kde_bandwidth:.2f})' if use_kde else '自适应kNN密度'
                if _is_big:
                    if _big_label:
                        _slice_title = f'大切片{_big_label}[{z:.2f}m~{z1:.2f}m]'
                        ax2.set_title(f'{_slice_title} {_density_title}')
                    else:
                        _slice_title = f'大切片[{z:.2f}m~{z1:.2f}m]'
                        ax2.set_title(f'{_slice_title} {_density_title}')
                else:
                    _slice_title = f'z={z:.2f}m'
                    ax2.set_title(f'{_slice_title} {_density_title}')
                ax2.set_xlabel('X (m)')
                ax2.set_ylabel('Y (m)')
                ax2.set_aspect('equal')
                ax2.set_xlim(global_x_min, global_x_max)
                ax2.set_ylim(global_y_min, global_y_max)

                ax7 = axes[row, 2]
                ws_viz = slice_data.get('watershed', None)
                if ws_viz is not None and ws_viz.get('labels') is not None:
                    try:
                        _ws_lab = ws_viz['labels']
                        _n_ws = _ws_lab.max()
                        if _n_ws >= 1:
                            ax7.imshow(_ws_lab,
                                       extent=(ws_viz['xs'][0], ws_viz['xs'][-1], ws_viz['ys'][0], ws_viz['ys'][-1]),
                                       origin='lower', cmap='tab10', alpha=0.5, interpolation='nearest')
                            ax7.contour(ws_viz['xs'], ws_viz['ys'], _ws_lab.astype(float),
                                        levels=np.arange(0.5, _n_ws + 0.5), colors='black', linewidths=1.5)
                            _markers = ws_viz.get('markers', None)
                            if _markers is not None:
                                for _mi, (_mx, _my) in enumerate(_markers):
                                    ax7.scatter([_mx], [_my], c='red', s=200, marker='*', edgecolors='white', linewidths=2, zorder=10)
                                    ax7.annotate(f'M{_mi+1}', (_mx, _my), fontsize=10, color='white', ha='center', va='center', fontweight='bold', zorder=11)
                            _finalize_ax(ax7, f'{_slice_title} 分水岭 (区域={_n_ws}, ★=标记峰)')
                        else:
                            ax7.text(0.5, 0.5, '无有效分水岭区域', ha='center', va='center', transform=ax7.transAxes)
                            _finalize_ax(ax7, f'{_slice_title} 分水岭')
                    except Exception as e:
                        ax7.text(0.5, 0.5, f'watershed viz failed: {e}', ha='center', va='center', transform=ax7.transAxes)
                        _finalize_ax(ax7, f'{_slice_title} 分水岭')
                else:
                    ax7.text(0.5, 0.5, '无分水岭数据', ha='center', va='center', transform=ax7.transAxes)
                    _finalize_ax(ax7, f'{_slice_title} 分水岭')

                ax8 = axes[row, 3]
                _vertical_split = slice_data.get('vertical_split', None)
                if _vertical_split is not None:
                    try:
                        _signed_dist = _vertical_split['signed_dist']
                        _z_vals = _vertical_split['z_values']
                        _gt_labels = _vertical_split.get('gt_labels', None)

                        ax8.axvline(x=0, color='k', linestyle='--', linewidth=2, label='分割面')

                        _threshold = _vertical_split.get('split_plane_threshold', 0.2)
                        ax8.axvline(x=-_threshold, color='orange', linestyle=':', linewidth=1, alpha=0.7)
                        ax8.axvline(x=_threshold, color='orange', linestyle=':', linewidth=1, alpha=0.7, label=f'±{_threshold:.1f}m范围')

                        _z_mid = (_z_vals.min() + _z_vals.max()) / 2
                        ax8.axhline(y=_z_mid, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='高度中点')

                        if _gt_labels is not None:
                            _unique_gt = np.unique(_gt_labels)
                            _cmap = plt.cm.get_cmap('tab20', max(len(_unique_gt), 2))
                            for _gi, _gt in enumerate(_unique_gt):
                                _mask = _gt_labels == _gt
                                ax8.scatter(_signed_dist[_mask], _z_vals[_mask],
                                          s=3, c=[_cmap(_gi)], label=f'GT{_gt}', alpha=0.7)
                        else:
                            _colors = np.where(_signed_dist > 0, 'green', 'red')
                            ax8.scatter(_signed_dist, _z_vals, s=3, c=_colors, alpha=0.7)

                        _max_abs = max(abs(_signed_dist.min()), abs(_signed_dist.max())) if len(_signed_dist) > 0 else 1.0
                        ax8.set_xlim(-_max_abs - 1.0, _max_abs + 1.0)

                        _n_c1 = (_signed_dist < 0).sum()
                        _n_c2 = (_signed_dist > 0).sum()
                        ax8.text(-0.8, _z_vals.min(), f'组1\n{_n_c1}点', fontsize=8, ha='center')
                        ax8.text(0.8, _z_vals.min(), f'组2\n{_n_c2}点', fontsize=8, ha='center')

                        _src = _vertical_split.get('split_line_source', '')
                        _src_label = '全高top-2峰' if _src == 'full_height_top2' else ('层次聚类' if _src == 'hierarchical_groups' else '')
                        _near_ratio = _vertical_split.get('near_plane_ratio', 0)
                        _n_lb = _vertical_split.get('n_left_bottom', 0)
                        _n_rb = _vertical_split.get('n_right_bottom', 0)
                        _n_bottom = _n_lb + _n_rb
                        _lb_ratio = _n_lb / _n_bottom if _n_bottom > 0 else 0
                        _rb_ratio = _n_rb / _n_bottom if _n_bottom > 0 else 0
                        _ok = _vertical_split.get('split_plane_density_ok', True)

                        ax8.set_xlabel('到分割面距离 (m)')
                        ax8.set_ylabel('Z高度 (m)')
                        title_info = f'来源={_src_label}, 附近{_near_ratio:.0%}, 下区左{_lb_ratio:.0%}/右{_rb_ratio:.0%}'
                        status = '[通过]' if _ok else '[拒绝]'
                        ax8.set_title(f'竖直切割 (距{_vertical_split["center_dist"]:.2f}m, {_vertical_split["n_points"]}点) {status}\n{title_info}', fontsize=8)
                        ax8.legend(loc='upper right', fontsize=6, ncol=2)
                    except Exception as e:
                        ax8.text(0.5, 0.5, f'可视化失败: {e}', ha='center', va='center', transform=ax8.transAxes)
                        ax8.set_title('竖直切割')
                else:
                    ax8.text(0.5, 0.5, '未分割', ha='center', va='center', transform=ax8.transAxes)
                    ax8.set_title('竖直切割')

                ax_skel = axes[row, 4]
                _vertical_split = slice_data.get('vertical_split', None)
                if _bones and _vertical_split is not None and len(_bones) > 0:
                    try:
                        _direction = np.array(_vertical_split.get('direction', [1.0, 0.0]))
                        _mid_xy = np.array(_vertical_split.get('mid', [0.0, 0.0]))
                        _center_dist = _vertical_split.get('center_dist', 0)

                        _nx, _ny = -_direction[1], _direction[0]

                        _skel_colors = plt.cm.Set1(np.linspace(0, 1, max(len(_bones), 2)))
                        _proj_x_min, _proj_x_max = -_center_dist * 0.5, _center_dist * 0.5
                        _proj_y_min, _proj_y_max = -5.0, 5.0

                        for _bi, _bone in enumerate(_bones):
                            _sk = _bone.get('skeleton', None)
                            if _sk is None or len(_sk) < 2:
                                continue
                            _sk_xy = _sk[:, :2]
                            _proj_dist = (_sk_xy - _mid_xy) @ _direction
                            _sk_z = _sk[:, 2]
                            _bone_label = _bone.get('label', _bi)
                            _color = _skel_colors[_bi % len(_skel_colors)]
                            ax_skel.plot(_proj_dist, _sk_z, '-', color=_color, linewidth=2, alpha=0.9)
                            ax_skel.scatter([_proj_dist[0]], [_sk_z[0]], c=[_color], s=50, marker='v',
                                          edgecolors='black', linewidths=1, zorder=5)
                            ax_skel.scatter([_proj_dist[-1]], [_sk_z[-1]], c=[_color], s=50, marker='^',
                                          edgecolors='black', linewidths=1, zorder=5)

                        ax_skel.axvline(x=0, color='k', linestyle='--', linewidth=2, label='分割面')
                        ax_skel.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='地面')

                        _all_signed = _vertical_split.get('full_signed_dist', None)
                        _all_z = _vertical_split.get('full_z_values', None)
                        _all_gt = _vertical_split.get('full_gt_labels', None)
                        if _all_signed is not None and _all_z is not None:
                            if _all_gt is not None:
                                _unique_gt = np.unique(_all_gt)
                                for _gi, _gt in enumerate(_unique_gt):
                                    _mask = _all_gt == _gt
                                    ax_skel.scatter(_all_signed[_mask], _all_z[_mask],
                                                  s=3, c=[_skel_colors[_gi % len(_skel_colors)]],
                                                  label=f'GT{int(_gt)}', alpha=0.4)
                            else:
                                ax_skel.scatter(_all_signed, _all_z, s=3, c='blue', alpha=0.3, label='点分布')

                        ax_skel.set_xlabel('到分割面距离 (m)')
                        ax_skel.set_ylabel('Z高度 (m)')
                        ax_skel.set_title(f'切割面骨架视图\n({len(_bones)}条骨架)', fontsize=9)
                        ax_skel.legend(loc='upper right', fontsize=6, ncol=2)
                        ax_skel.set_xlim(_proj_x_min, _proj_x_max)
                        ax_skel.grid(True, alpha=0.3)
                    except Exception as e:
                        ax_skel.text(0.5, 0.5, f'可视化失败: {e}', ha='center', va='center',
                                    transform=ax_skel.transAxes, fontsize=8)
                        ax_skel.set_title('切割面骨架视图')
                else:
                    ax_skel.text(0.5, 0.5, '无可用骨架', ha='center', va='center',
                                transform=ax_skel.transAxes)
                    ax_skel.set_title('切割面骨架视图')

                _vertical_splits = None
                if _vertical_splits is not None:
                    for _vi, _vs in enumerate(_vertical_splits):
                        _extra_col = extra_split_start_col + _vi
                        if _extra_col >= n_cols:
                            break
                        ax_extra = axes[row, _extra_col]
                        try:
                            _signed_dist = _vs['signed_dist']
                            _z_vals = _vs['z_values']
                            _gt_labels = _vs.get('gt_labels', None)

                            ax_extra.axvline(x=0, color='k', linestyle='--', linewidth=2, label='分割面')

                            _threshold = _vs.get('split_plane_threshold', 0.2)
                            ax_extra.axvline(x=-_threshold, color='orange', linestyle=':', linewidth=1, alpha=0.7)
                            ax_extra.axvline(x=_threshold, color='orange', linestyle=':', linewidth=1, alpha=0.7)

                            _z_mid = (_z_vals.min() + _z_vals.max()) / 2
                            ax_extra.axhline(y=_z_mid, color='gray', linestyle=':', linewidth=1, alpha=0.5)

                            if _gt_labels is not None:
                                _unique_gt = np.unique(_gt_labels)
                                _cmap = plt.cm.get_cmap('tab20', max(len(_unique_gt), 2))
                                for _gi, _gt in enumerate(_unique_gt):
                                    _mask = _gt_labels == _gt
                                    ax_extra.scatter(_signed_dist[_mask], _z_vals[_mask],
                                              s=3, c=[_cmap(_gi)], label=f'GT{_gt}', alpha=0.7)
                            else:
                                _colors = np.where(_signed_dist > 0, 'green', 'red')
                                ax_extra.scatter(_signed_dist, _z_vals, s=3, c=_colors, alpha=0.7)

                            _n_c1 = (_signed_dist < 0).sum()
                            _n_c2 = (_signed_dist > 0).sum()
                            ax_extra.text(-0.8, _z_vals.min(), f'组1\n{_n_c1}点', fontsize=8, ha='center')
                            ax_extra.text(0.8, _z_vals.min(), f'组2\n{_n_c2}点', fontsize=8, ha='center')

                            _fail_reason = _vs.get('fail_reason', '')
                            _left_cont = _vs.get('left_continuity', 0)
                            _right_cont = _vs.get('right_continuity', 0)
                            ax_extra.set_xlabel('到分割面距离 (m)')
                            ax_extra.set_ylabel('Z高度 (m)')
                            ax_extra.set_title(f'测试{_vi+1}: {_fail_reason}\n连贯性 左{_left_cont:.0%} 右{_right_cont:.0%}', fontsize=8)
                            ax_extra.legend(loc='upper right', fontsize=6, ncol=2)
                        except Exception as e:
                            ax_extra.text(0.5, 0.5, f'可视化失败: {e}', ha='center', va='center', transform=ax_extra.transAxes)
                            ax_extra.set_title(f'测试{_vi+1}')

            total_plots = n_slices_viz * n_cols
            for idx in range(total_plots, n_rows * n_cols):
                row = idx // n_cols
                col = idx % n_cols
                axes[row, col].axis('off')

            plt.tight_layout()
            if unique_id is not None:
                viz_path = os.path.join(viz_dir, f"cluster_{cluster_idx}_depth{depth}_{unique_id}_slices.png")
            else:
                viz_path = os.path.join(viz_dir, f"cluster_{cluster_idx}_depth{depth}_slices.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            log.info(f"{indent}    [可视化] 保存切面图: {viz_path}")
        except Exception as e:
            log.warning(f"{indent}    [可视化] 生成切面图失败: {e}")

    def _split_clusters_by_energy(self, clusters, pos, offset_logits, embed_logits, predicted_labels,
                                   offset_threshold=0.5, embed_threshold=0.3, min_cluster_size=10):
        if embed_logits is None:
            return clusters

        debug_clustering = self.opt.get("debug_clustering", False)
        import torch.nn.functional as F
        split_clusters = []
        split_count = 0

        for cluster in clusters:
            if len(cluster) < min_cluster_size:
                split_clusters.append(cluster)
                continue

            cluster_sem = predicted_labels[cluster]
            wood_count = (cluster_sem == 1).sum().item()
            leaf_count = (cluster_sem == 2).sum().item()
            nontree_count = (cluster_sem == 0).sum().item()

            tree_points = wood_count + leaf_count
            wood_ratio = wood_count / tree_points if tree_points > 0 else 0

            offsets = offset_logits[cluster]
            mean_offset = offsets.mean(dim=0)
            cos_sim = F.cosine_similarity(offsets, mean_offset.unsqueeze(0), dim=1)
            offset_consistency = cos_sim.mean().item()

            embeddings = embed_logits[cluster]
            embed_variance = embeddings.var(dim=0).mean().item()

            can_split = (wood_ratio < 0.1) and len(cluster) >= min_cluster_size * 2
            need_split = (offset_consistency < offset_threshold) or (embed_variance > embed_threshold)

            if debug_clustering:
                log.debug(f"[能量诊断] 聚类{len(split_clusters)}: size={len(cluster)}, wood={wood_count}, leaf={leaf_count}, "
                          f"wood_ratio={wood_ratio:.2%}, offset_cons={offset_consistency:.3f}, embed_var={embed_variance:.4f}, "
                          f"阈值(offset<{offset_threshold}, embed>{embed_threshold}), can_split={can_split}, need_split={need_split}")

            if not can_split or not need_split:
                split_clusters.append(cluster)
                continue

            try:
                from sklearn.cluster import DBSCAN
                from sklearn.preprocessing import StandardScaler

                shifted_pos = pos[cluster].cpu().numpy() + offsets.cpu().numpy()

                embed_np = embeddings.cpu().numpy()
                embed_normalized = StandardScaler().fit_transform(embed_np)

                pos_normalized = StandardScaler().fit_transform(pos[cluster].cpu().numpy())
                combined_features = np.hstack([pos_normalized * 0.5, embed_normalized * 0.5])

                best_labels = None
                best_n_sub = 1

                embed_eps = 0.5
                clustering_embed = DBSCAN(eps=embed_eps, min_samples=max(3, min_cluster_size // 3)).fit(embed_normalized)
                labels_embed = clustering_embed.labels_
                n_sub_embed = len(set(labels_embed)) - (1 if -1 in labels_embed else 0)

                from scipy.spatial.distance import pdist
                if len(shifted_pos) > 50:
                    sample_idx = np.random.choice(len(shifted_pos), min(50, len(shifted_pos)), replace=False)
                    distances = pdist(shifted_pos[sample_idx])
                    pos_eps = np.median(distances) * 0.5
                    pos_eps = max(0.3, min(pos_eps, 1.5))
                else:
                    pos_eps = 0.5

                clustering_pos = DBSCAN(eps=pos_eps, min_samples=max(3, min_cluster_size // 3)).fit(shifted_pos)
                labels_pos = clustering_pos.labels_
                n_sub_pos = len(set(labels_pos)) - (1 if -1 in labels_pos else 0)

                max_expected_sub = max(2, len(cluster) // min_cluster_size)
                if n_sub_embed > 1 and n_sub_embed <= max_expected_sub:
                    best_labels = labels_embed
                    best_n_sub = n_sub_embed
                    if debug_clustering:
                        log.info(f"[能量分割] 嵌入聚类: eps={embed_eps:.2f}, n_sub={n_sub_embed}")
                elif n_sub_pos > 1 and n_sub_pos <= max_expected_sub:
                    best_labels = labels_pos
                    best_n_sub = n_sub_pos
                    if debug_clustering:
                        log.info(f"[能量分割] 偏移聚类: eps={pos_eps:.2f}, n_sub={n_sub_pos}")

                if best_n_sub <= 1:
                    if debug_clustering:
                        log.info(f"[能量分割] 无法分割: size={len(cluster)}, 嵌入n={n_sub_embed}, 偏移n={n_sub_pos}")
                    split_clusters.append(cluster)
                else:
                    sub_clusters_added = 0
                    for sub_label in set(best_labels):
                        if sub_label == -1:
                            continue
                        sub_indices = cluster[best_labels == sub_label]
                        if len(sub_indices) >= min_cluster_size:
                            split_clusters.append(sub_indices)
                            sub_clusters_added += 1
                    if -1 in best_labels:
                        noise_indices = cluster[best_labels == -1]
                        if len(noise_indices) > 0 and len(split_clusters) > 0:
                            noise_pos = pos[noise_indices].cpu().numpy()
                            for noise_idx in noise_indices:
                                min_dist = float('inf')
                                best_cluster_idx = 0
                                for i, sub_cluster in enumerate(split_clusters):
                                    sub_pos = pos[sub_cluster].cpu().numpy()
                                    dist = np.linalg.norm(noise_pos - sub_pos.mean(axis=0))
                                    if dist < min_dist:
                                        min_dist = dist
                                        best_cluster_idx = i
                                split_clusters[best_cluster_idx] = torch.cat([split_clusters[best_cluster_idx], noise_idx.unsqueeze(0)])

                    if sub_clusters_added > 1:
                        split_count += 1
                        if debug_clustering:
                            log.info(f"[能量分割成功] 聚类分割: {len(cluster)}点 → {sub_clusters_added}个子聚类")

            except Exception as e:
                log.warning(f"能量分割失败: {e}，保留原聚类")
                split_clusters.append(cluster)

        if split_count > 0 and debug_clustering:
            log.info(f"[能量分割统计] 共分割了 {split_count} 个聚类")
        return split_clusters

    def _find_endpoints_per_cluster(self, clusters, positions, semantic_preds):
        endpoints = []
        predicted_labels = torch.max(semantic_preds, 1)[1]

        for i, cluster in enumerate(clusters):
            cluster_labels = predicted_labels[cluster]
            wood_mask = cluster_labels == 1

            if wood_mask.sum() < 2:
                continue

            wood_points = positions[cluster][wood_mask]

            if wood_points.shape[0] < 3:
                continue

            try:
                centered = wood_points - wood_points.mean(dim=0)
                cov = centered.T @ centered / wood_points.shape[0]
                eigenvalues, eigenvectors = torch.linalg.eigh(cov.cpu())
                principal_axis = eigenvectors[:, -1].to(wood_points.device)
            except RuntimeError:
                continue

            projections = (wood_points @ principal_axis).squeeze()
            min_idx = torch.argmin(projections)
            max_idx = torch.argmax(projections)

            endpoints.append((i, cluster[wood_mask][min_idx].item(), cluster[wood_mask][max_idx].item()))

        return endpoints

    def _filter_wood_clusters_by_pca(self, wood_clusters, pos, min_variance=0.7, max_inclination=30):
        from sklearn.decomposition import PCA

        filtered = []
        for cluster in wood_clusters:
            cluster_pos = pos[cluster].cpu().numpy()

            if len(cluster_pos) < 3:
                continue

            pca = PCA(n_components=3)
            pca.fit(cluster_pos)

            cos_angle = np.dot(pca.components_[0], np.array([0, 0, 1]))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            inclination = np.degrees(np.arccos(cos_angle))

            if pca.explained_variance_ratio_[0] >= min_variance and inclination <= max_inclination:
                filtered.append(cluster)
            else:
                log.debug("[PCA_FILTER] 过滤聚类: 方差=%.3f, 倾斜=%.1f°",
                          pca.explained_variance_ratio_[0], inclination)

        log.debug("[PCA_FILTER] 输入=%d, 输出=%d, 过滤率=%.1f%%",
                  len(wood_clusters), len(filtered),
                  100 * (1 - len(filtered) / max(len(wood_clusters), 1)))
        return filtered

    def _filter_wood_clusters_by_height(self, wood_clusters, pos, min_height=1.5):
        filtered = []
        for cluster in wood_clusters:
            z_range = pos[cluster, 2].max() - pos[cluster, 2].min()
            if z_range >= min_height:
                filtered.append(cluster)
            else:
                log.debug("[HEIGHT_FILTER] 过滤聚类: 高度=%.3fm", z_range.item())

        log.debug("[HEIGHT_FILTER] 输入=%d, 输出=%d, 过滤率=%.1f%%",
                  len(wood_clusters), len(filtered),
                  100 * (1 - len(filtered) / max(len(wood_clusters), 1)))
        return filtered

    def _assign_leaf_to_wood(self, wood_clusters, leaf_offset_pos, leaf_batch, leaf_indices,
                             wood_offset_pos, wood_indices, wood_batch, z_scale=2.0,
                             leaf_embed=None, wood_embed=None, leaf_pos=None, leaf_gt=None,
                             wood_pos=None, gt_labels_full=None, cluster_bones=None,
                             cluster_heights=None, debug_tag="leafassign"):
        debug_clustering = self.opt.get("debug_clustering", False)
        device = leaf_offset_pos.device
        M = leaf_offset_pos.shape[0]

        if len(wood_clusters) == 0:
            return []
        if M == 0:
            return [wood_indices[cluster].clone() for cluster in wood_clusters]

        num_trees = len(wood_clusters)
        has_embed = (leaf_embed is not None and wood_embed is not None)
        if has_embed:
            cluster_embeds = torch.zeros(num_trees, wood_embed.shape[1], device=device)

        leaf_pos_scaled = leaf_offset_pos.clone()
        leaf_pos_scaled[:, 2] = leaf_pos_scaled[:, 2] / z_scale
        leaf_pos_np = leaf_pos_scaled.detach().cpu().numpy()

        from scipy.spatial import cKDTree
        nearest_dists = np.full((M, num_trees), np.inf)
        for tree_id, cluster in enumerate(wood_clusters):
            if cluster.shape[0] > 0:
                cluster_pos = wood_offset_pos[cluster].clone()
                cluster_pos[:, 2] = cluster_pos[:, 2] / z_scale
                kdt = cKDTree(cluster_pos.detach().cpu().numpy())
                nearest_dists[:, tree_id] = kdt.query(leaf_pos_np, k=1)[0]
                if has_embed:
                    cluster_embeds[tree_id] = wood_embed[cluster].mean(dim=0)

        spatial_dist = torch.from_numpy(nearest_dists).to(device)

        _leaf_space = os.environ.get("GITS_LEAF_ASSIGN_SPACE", "")
        if _leaf_space in ("mix", "orig") and leaf_pos is not None and wood_pos is not None:
            leaf_orig_np = leaf_pos.detach().cpu().numpy()
            orig_dists = np.full((M, num_trees), np.inf)
            for tree_id, cluster in enumerate(wood_clusters):
                if cluster.shape[0] > 0:
                    cp = wood_pos[cluster].detach().cpu().numpy()
                    orig_dists[:, tree_id] = cKDTree(cp).query(leaf_orig_np, k=1)[0]

            def _rownorm(d):
                return d / (d.min(axis=1, keepdims=True) + 1e-6)

            if _leaf_space == "orig":
                combined_np = _rownorm(orig_dists)
            else:
                combined_np = _rownorm(orig_dists) + _rownorm(nearest_dists)
            nearest_tree_idx = torch.from_numpy(combined_np).to(device).argmin(dim=1)
            if debug_clustering:
                log.info(f"[LeafAssign] 距离模式={_leaf_space} (原始空间+偏移空间, 不含嵌入)")
        elif has_embed:
            leaf_embed_norm = leaf_embed / (leaf_embed.norm(dim=1, keepdim=True) + 1e-8)
            cluster_embed_norm = cluster_embeds / (cluster_embeds.norm(dim=1, keepdim=True) + 1e-8)
            cos_sim = torch.mm(leaf_embed_norm, cluster_embed_norm.t())
            embed_dist = 1.0 - cos_sim

            spatial_std = spatial_dist.std(dim=1, keepdim=True).clamp(min=1e-8)
            spatial_dist_norm = spatial_dist / spatial_std

            lambda_w = self.opt.get("leaf_assign_lambda", 0.5)
            combined_dist = lambda_w * spatial_dist_norm + (1.0 - lambda_w) * embed_dist

            _embed_gate = float(os.environ.get("GITS_LEAF_EMBED_GATE", "0"))
            if _embed_gate > 0:
                _allowed = cos_sim >= _embed_gate
                _no_valid = ~_allowed.any(dim=1)
                _gated = combined_dist.clone()
                _gated[~_allowed] = float("inf")
                _gated[_no_valid] = combined_dist[_no_valid]
                combined_dist = _gated
                if debug_clustering:
                    log.info(f"[LeafAssign] 嵌入硬门控 gate={_embed_gate}, "
                             f"无合格簇叶点={int(_no_valid.sum())}")

            nearest_tree_idx = combined_dist.argmin(dim=1)
        else:
            nearest_tree_idx = spatial_dist.argmin(dim=1)

        if cluster_heights is not None and leaf_pos is not None:
            _margin = float(os.environ.get("GITS_LEAF_HEIGHT_MARGIN", "0"))
            _zb = torch.tensor([h[0] for h in cluster_heights], device=device, dtype=torch.float32)
            _H = torch.tensor([h[1] for h in cluster_heights], device=device, dtype=torch.float32)
            if _zb.numel() == num_trees:
                _allowed = ((leaf_pos[:, 2].unsqueeze(1) - _zb.unsqueeze(0))
                            <= (_H.unsqueeze(0) + _margin))
                _bad = ~_allowed[torch.arange(M, device=device), nearest_tree_idx]
                if _bad.any():
                    _has = _allowed.any(dim=1)
                    _cost = spatial_dist.clone()
                    _cost[~_allowed] = float("inf")
                    nearest_tree_idx = torch.where(
                        _bad & _has, _cost.argmin(dim=1), nearest_tree_idx
                    )
                    if debug_clustering:
                        log.info("[LeafAssign] 高度门控 margin=%.1f: 重分配 %d 个叶点, 无合格簇 %d 个",
                                 _margin, int((_bad & _has).sum()), int((_bad & ~_has).sum()))


        global_clusters = []
        for tree_id, cluster in enumerate(wood_clusters):
            wood_global = wood_indices[cluster].clone()
            leaf_mask = nearest_tree_idx == tree_id
            if leaf_mask.any():
                leaf_global = leaf_indices[leaf_mask]
                global_clusters.append(torch.cat([wood_global, leaf_global]))
            else:
                global_clusters.append(wood_global)

        if debug_clustering:
            log.info(f"[LeafAssign] {num_trees}个wood聚类，分配{M}个leaf点" +
                     (f"，λ={lambda_w}" if (has_embed and _leaf_space not in ("mix", "orig")) else ""))
            import numpy as _np
            _save = {
                'leaf_offset_pos': leaf_offset_pos.detach().cpu().numpy(),
                'leaf_indices': leaf_indices.detach().cpu().numpy(),
                'wood_offset_pos': wood_offset_pos.detach().cpu().numpy(),
                'wood_pos': wood_pos.detach().cpu().numpy() if wood_pos is not None else None,
                'wood_global': wood_indices.detach().cpu().numpy(),
                'nearest': nearest_tree_idx.detach().cpu().numpy(),
                'clusters_local': _np.empty(len(wood_clusters), dtype=object),
            }
            if leaf_pos is not None:
                _save['leaf_pos'] = leaf_pos.detach().cpu().numpy()
            if leaf_gt is not None:
                _save['leaf_gt'] = leaf_gt.detach().cpu().numpy()
            for _ci, _c in enumerate(wood_clusters):
                _save['clusters_local'][_ci] = _c.detach().cpu().numpy()
            _np.savez(f"/tmp/leafassign_{debug_tag}.npz", **_save)

        return global_clusters

    def _assign_leaf_by_region_growing(self, wood_clusters, leaf_offset_pos, leaf_batch, leaf_indices,
                                        wood_offset_pos, wood_indices, wood_batch, z_scale=2.0,
                                        leaf_embed=None, wood_embed=None, leaf_pos=None, leaf_gt=None,
                                        wood_pos=None, debug_tag="region_grow"):
        debug_clustering = self.opt.get("debug_clustering", False)
        device = leaf_offset_pos.device
        M = leaf_offset_pos.shape[0]

        if len(wood_clusters) == 0:
            return []
        if M == 0:
            return [wood_indices[cluster].clone() for cluster in wood_clusters]

        if leaf_pos is None or wood_pos is None:
            log.warning("[RegionGrow] 缺少原始坐标，回退到偏移坐标")
            leaf_pos = leaf_offset_pos
            wood_pos = wood_offset_pos

        num_trees = len(wood_clusters)
        has_embed = (leaf_embed is not None and wood_embed is not None)

        search_radius = self.opt.get("leaf_region_grow_radius", 0.8)
        max_gap = self.opt.get("leaf_region_grow_max_gap", 1.5)
        embed_weight = self.opt.get("leaf_region_grow_embed_weight", 0.3)
        bottom_ratio = self.opt.get("leaf_region_grow_bottom_ratio", 0.2)

        wood_tree_id = torch.zeros(len(wood_indices), dtype=torch.long, device=device)
        for tree_id, cluster in enumerate(wood_clusters):
            wood_tree_id[cluster] = tree_id

        seed_queue = []
        assigned_leaf = torch.zeros(M, dtype=torch.bool, device=device)
        assigned_wood_as_seed = torch.zeros(len(wood_indices), dtype=torch.bool, device=device)

        leaf_pos_np = leaf_pos.detach().cpu().numpy() if leaf_pos.is_cuda else leaf_pos.detach().numpy()
        wood_pos_np = wood_pos.detach().cpu().numpy() if wood_pos.is_cuda else wood_pos.detach().numpy()

        for tree_id, cluster in enumerate(wood_clusters):
            if len(cluster) == 0:
                continue
            cluster_np = cluster.detach().cpu().numpy() if cluster.is_cuda else cluster.detach().numpy()
            cluster_pos = wood_pos_np[cluster_np]
            z_values = cluster_pos[:, 2]
            z_min = z_values.min()
            z_max = z_values.max()
            z_threshold = z_min + (z_max - z_min) * bottom_ratio

            bottom_mask = z_values <= z_threshold
            bottom_indices = cluster_np[bottom_mask]

            for idx in bottom_indices:
                seed_queue.append((int(idx), tree_id, True))
                assigned_wood_as_seed[idx] = True

        if debug_clustering:
            log.info(f"[RegionGrow] 初始种子: {len(seed_queue)}个 (bottom_ratio={bottom_ratio}, 使用原始坐标)")

        from scipy.spatial import cKDTree

        all_pos_np = np.vstack([leaf_pos_np, wood_pos_np])
        all_kdtree = cKDTree(all_pos_np)


        leaf_tree_id = torch.full((M,), -1, dtype=torch.long, device=device)
        leaf_to_wood = {}

        iterations = 0
        max_iterations = M * 2

        while seed_queue and iterations < max_iterations:
            iterations += 1
            seed_local_idx, tree_id, is_wood = seed_queue.pop(0)

            if is_wood:
                seed_pos = wood_pos_np[seed_local_idx]
            else:
                seed_pos = leaf_pos_np[seed_local_idx]

            neighbor_indices = all_kdtree.query_ball_point(seed_pos, search_radius)

            for nb_global_idx in neighbor_indices:
                if nb_global_idx < M:
                    leaf_local_idx = nb_global_idx
                    if assigned_leaf[leaf_local_idx]:
                        continue

                    nb_pos = leaf_pos_np[leaf_local_idx]
                    dist = np.linalg.norm(seed_pos - nb_pos)
                    if dist > max_gap:
                        continue

                    if has_embed:
                        seed_embed = leaf_embed[seed_local_idx] if not is_wood else wood_embed[seed_local_idx]
                        nb_embed = leaf_embed[leaf_local_idx]
                        cos_sim = torch.nn.functional.cosine_similarity(
                            seed_embed.unsqueeze(0), nb_embed.unsqueeze(0)
                        ).item()
                        if cos_sim < (1 - embed_weight):
                            continue

                    leaf_tree_id[leaf_local_idx] = tree_id
                    assigned_leaf[leaf_local_idx] = True
                    leaf_to_wood[leaf_local_idx] = tree_id

                    seed_queue.append((leaf_local_idx, tree_id, False))
                else:
                    wood_local_idx = nb_global_idx - M
                    if assigned_wood_as_seed[wood_local_idx]:
                        continue

                    if wood_tree_id[wood_local_idx] != tree_id:
                        continue

                    nb_pos = wood_pos_np[wood_local_idx]
                    dist = np.linalg.norm(seed_pos - nb_pos)
                    if dist > max_gap:
                        continue

                    seed_queue.append((wood_local_idx, tree_id, True))
                    assigned_wood_as_seed[wood_local_idx] = True

        unassigned_leaf_mask = leaf_tree_id == -1
        if unassigned_leaf_mask.any():
            unassigned_count = unassigned_leaf_mask.sum().item()
            if debug_clustering:
                log.info(f"[RegionGrow] 未分配leaf: {unassigned_count}个，使用最近邻回退")

            assigned_mask = ~unassigned_leaf_mask
            if assigned_mask.any():
                assigned_leaf_pos = leaf_pos_np[assigned_mask.cpu().numpy()]
                assigned_leaf_tree_ids = leaf_tree_id[assigned_mask].cpu().numpy()
                assigned_kdtree = cKDTree(assigned_leaf_pos)

                unassigned_indices = torch.where(unassigned_leaf_mask)[0].cpu().numpy()
                for leaf_local_idx in unassigned_indices:
                    leaf_pos = leaf_pos_np[leaf_local_idx]
                    dist, nb_idx = assigned_kdtree.query(leaf_pos, k=1)
                    if dist < max_gap:
                        leaf_tree_id[leaf_local_idx] = assigned_leaf_tree_ids[nb_idx]

        global_clusters = []
        for tree_id, cluster in enumerate(wood_clusters):
            wood_global = wood_indices[cluster].clone()

            leaf_mask = leaf_tree_id == tree_id
            if leaf_mask.any():
                leaf_global = leaf_indices[leaf_mask]
                global_clusters.append(torch.cat([wood_global, leaf_global]))
            else:
                global_clusters.append(wood_global)

        if debug_clustering:
            total_leaf_assigned = (leaf_tree_id >= 0).sum().item()
            log.info(f"[RegionGrow] 完成: {num_trees}个聚类, 分配{total_leaf_assigned}/{M}个leaf点")

        return global_clusters

    def _find_k_nearest_endpoint_pairs(self, endpoints, positions, k=20):
        if len(endpoints) < 2:
            return []

        endpoint_points = []
        endpoint_info = []
        for cluster_id, ep1, ep2 in endpoints:
            endpoint_points.append(positions[ep1].cpu().numpy())
            endpoint_info.append((cluster_id, ep1))
            endpoint_points.append(positions[ep2].cpu().numpy())
            endpoint_info.append((cluster_id, ep2))

        endpoint_points = np.array(endpoint_points)

        from scipy.spatial import KDTree
        k_actual = min(k + 1, len(endpoint_points))
        if k_actual < 2:
            return []
        kdtree = KDTree(endpoint_points)
        distances, indices = kdtree.query(endpoint_points, k=k_actual)

        endpoint_pairs = []
        for i in range(len(endpoint_points)):
            for j_idx in range(1, k_actual):
                j = indices[i, j_idx]
                if i >= j:
                    continue

                dist = distances[i, j_idx]
                ep_i = endpoint_info[i]
                ep_j = endpoint_info[j]

                if ep_i[0] == ep_j[0]:
                    continue

                endpoint_pairs.append((ep_i[1], ep_j[1], dist))

        seen = set()
        unique_pairs = []
        for start_id, goal_id, dist in endpoint_pairs:
            key = (min(start_id, goal_id), max(start_id, goal_id))
            if key not in seen:
                seen.add(key)
                unique_pairs.append((start_id, goal_id, dist))

        return unique_pairs

    def _filter_points_in_parallelepiped(self, point1, point2, all_leaf_points, buffer_width=0.03):
        point1_np = point1.cpu().numpy() if torch.is_tensor(point1) else point1
        point2_np = point2.cpu().numpy() if torch.is_tensor(point2) else point2

        min_bound = np.minimum(point1_np, point2_np) - buffer_width
        max_bound = np.maximum(point1_np, point2_np) + buffer_width

        mask = (
            (all_leaf_points[:, 0] >= min_bound[0]) & (all_leaf_points[:, 0] <= max_bound[0]) &
            (all_leaf_points[:, 1] >= min_bound[1]) & (all_leaf_points[:, 1] <= max_bound[1]) &
            (all_leaf_points[:, 2] >= min_bound[2]) & (all_leaf_points[:, 2] <= max_bound[2])
        )

        return all_leaf_points[mask]

    def _find_shortest_path_in_graph(self, start_point, goal_point, local_points, knn=30, d_thres=0.05):
        import networkx as nx
        from sklearn.neighbors import NearestNeighbors

        if len(local_points) < 2:
            return None, False, 0

        nbrs = NearestNeighbors(n_neighbors=min(knn, len(local_points)), algorithm='auto').fit(local_points)
        distances, indices = nbrs.kneighbors(local_points)

        graph = nx.Graph()
        for i in range(len(local_points)):
            graph.add_node(i, pos=local_points[i])

        for i in range(len(local_points)):
            for j_idx in range(1, min(knn, len(local_points))):
                j = indices[i, j_idx]
                dist = distances[i, j_idx]
                if dist <= d_thres:
                    graph.add_edge(i, j, weight=dist)

        start_idx = 0
        goal_idx = len(local_points) - 1

        try:
            path = nx.shortest_path(graph, source=start_idx, target=goal_idx, weight='weight')
            path_length = nx.shortest_path_length(graph, source=start_idx, target=goal_idx, weight='weight')
            path_points = local_points[path]
            return path_points, True, path_length
        except nx.NetworkXNoPath:
            return None, False, 0

    def _filter_paths_by_smoothness(self, path_points, a_max=150, n_max=3):
        if path_points is None or len(path_points) < 3:
            return True

        angles = []
        for i in range(1, len(path_points) - 1):
            A = path_points[i - 1]
            B = path_points[i]
            C = path_points[i + 1]

            vec_AB = A - B
            vec_BC = C - B

            norm_AB = np.linalg.norm(vec_AB)
            norm_BC = np.linalg.norm(vec_BC)

            if norm_AB < 1e-6 or norm_BC < 1e-6:
                continue

            cos_angle = np.dot(vec_AB, vec_BC) / (norm_AB * norm_BC)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle_rad = np.arccos(cos_angle)
            angle_deg = np.degrees(angle_rad)
            angles.append(angle_deg)

        if len(angles) == 0:
            return True

        sharp_count = sum(1 for angle in angles if angle < a_max)

        return sharp_count <= n_max

    def _connect_branches(self, all_clusters, positions, semantic_logits):
        if len(all_clusters) <= 1:
            return all_clusters

        endpoints = self._find_endpoints_per_cluster(all_clusters, positions, semantic_logits)
        if len(endpoints) < 2:
            return all_clusters

        endpoint_pairs = self._find_k_nearest_endpoint_pairs(endpoints, positions, k=10)
        if len(endpoint_pairs) == 0:
            return all_clusters

        predicted_labels = torch.max(semantic_logits, 1)[1]
        leaf_mask = predicted_labels == 2
        leaf_points = positions[leaf_mask].cpu().numpy()

        if len(leaf_points) == 0:
            return all_clusters

        valid_merge_pairs = []
        buffer_width = 0.03
        d_thres = 0.05
        a_max = 150
        n_max = 3
        max_path_length = self.opt.cluster_radius_search * 6 if hasattr(self.opt, 'cluster_radius_search') else 1.5

        for start_id, goal_id, pair_dist in endpoint_pairs:
            if pair_dist > max_path_length:
                continue

            start_point = positions[start_id].cpu().numpy()
            goal_point = positions[goal_id].cpu().numpy()

            parallelepiped_points = self._filter_points_in_parallelepiped(
                start_point, goal_point, leaf_points, buffer_width
            )

            if len(parallelepiped_points) < 2:
                continue

            path_candidates = np.vstack([start_point, parallelepiped_points, goal_point])

            path_points, has_path, path_length = self._find_shortest_path_in_graph(
                start_point, goal_point, path_candidates, knn=30, d_thres=d_thres
            )

            if not has_path:
                continue

            if not self._filter_paths_by_smoothness(path_points, a_max=a_max, n_max=n_max):
                continue

            start_cluster = None
            goal_cluster = None
            for cluster_id, ep1, ep2 in endpoints:
                if ep1 == start_id or ep2 == start_id:
                    start_cluster = cluster_id
                if ep1 == goal_id or ep2 == goal_id:
                    goal_cluster = cluster_id

            if start_cluster is not None and goal_cluster is not None and start_cluster != goal_cluster:
                valid_merge_pairs.append((start_cluster, goal_cluster, path_length))

        if len(valid_merge_pairs) == 0:
            return all_clusters

        log.info("[_connect_branches] 找到 %d 个有效连接对, 合并 %d -> %d 个聚类", len(valid_merge_pairs), n, len(merged))

        n = len(all_clusters)
        parent = list(range(n))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        valid_merge_pairs.sort(key=lambda x: x[2])
        for c1, c2, _ in valid_merge_pairs:
            union(c1, c2)

        groups = {}
        for i in range(n):
            root = find(i)
            if root not in groups:
                groups[root] = []
            groups[root].append(i)

        merged = []
        for indices in groups.values():
            if len(indices) == 1:
                merged.append(all_clusters[indices[0]])
            else:
                merged.append(torch.cat([all_clusters[i] for i in indices]))

        log.info("[_connect_branches] 合并了 %d -> %d 个聚类", n, len(merged))
        return merged

    def _cluster(self, semantic_logits, offset_logits):
        predicted_labels = torch.max(semantic_logits, 1)[1]

        clusters_votes = region_grow(
            self.raw_pos + offset_logits,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            nsample=200,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        all_clusters = clusters_votes
        all_clusters = [c.to(self.device) for c in all_clusters]
        cluster_type = torch.zeros(len(all_clusters), dtype=torch.uint8).to(self.device)
        return all_clusters, cluster_type

    def _cluster2(self, semantic_logits, offset_logits):
        predicted_labels = torch.max(semantic_logits, 1)[1]

        clusters_pos = region_grow(
            self.raw_pos,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        clusters_votes = region_grow(
            self.raw_pos + offset_logits,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            nsample=200,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        all_clusters = clusters_pos + clusters_votes
        all_clusters = [c.to(self.device) for c in all_clusters]
        cluster_type = torch.zeros(len(all_clusters), dtype=torch.uint8).to(self.device)
        if len(clusters_pos):
            cluster_type[len(clusters_pos) :] = 1
        return all_clusters, cluster_type

    def _cluster3(self, semantic_logits, embed_logits):
        N = embed_logits.shape[0]
        predicted_labels = torch.max(semantic_logits, 1)[1]

        ind = torch.arange(0, N)
        unique_predicted_labels = torch.unique(predicted_labels)
        ignore_labels = self._stuff_classes.to(self.device)

        label_mask = torch.ones(predicted_labels.shape[0], dtype=torch.bool)
        for l in unique_predicted_labels:
            if l in ignore_labels:
                label_mask_l = predicted_labels == l
                label_mask[label_mask_l] = False

        local_ind = ind[label_mask]
        label_batch = self.input.batch[label_mask]
        unique_in_batch = torch.unique(label_batch)

        log.debug("[CLUSTER3] 前景点数: %d, batch数: %d, bandwidth: %.3f",
                   len(local_ind), len(unique_in_batch), self.opt.bandwidth)

        embeds_u = embed_logits[label_mask]

        clusters_embed, cluster_type_embeds = meanshift_cluster.cluster_single(embeds_u, unique_in_batch, label_batch, local_ind, 0, self.opt.bandwidth)

        log.debug("[CLUSTER3] MeanShift聚类完成, 聚类数量: %d", len(clusters_embed))

        all_clusters = clusters_embed
        all_clusters = [c.to(self.device) for c in all_clusters]
        cluster_type = torch.zeros(len(all_clusters), dtype=torch.uint8).to(self.device)
        return all_clusters, cluster_type

    def _cluster4(self, semantic_logits, embed_logits):
        predicted_labels = torch.max(semantic_logits, 1)[1]

        clusters_pos = []
        clusters_pos = region_grow(
            self.raw_pos,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        N = embed_logits.shape[0]
        ind = torch.arange(0, N)
        unique_predicted_labels = torch.unique(predicted_labels)
        ignore_labels = self._stuff_classes.to(self.device)

        label_mask = torch.ones(predicted_labels.shape[0], dtype=torch.bool)
        for l in unique_predicted_labels:
            if l in ignore_labels:
                label_mask_l = predicted_labels == l
                label_mask[label_mask_l] = False

        local_ind = ind[label_mask]
        label_batch = self.input.batch[label_mask]
        unique_in_batch = torch.unique(label_batch)

        embeds_u = embed_logits[label_mask]
        clusters_embed, cluster_type_embeds = meanshift_cluster.cluster_single(embeds_u, unique_in_batch, label_batch, local_ind, 1, self.opt.bandwidth)

        all_clusters = []
        cluster_type = []
        all_clusters = all_clusters + clusters_pos
        all_clusters = all_clusters + clusters_embed
        cluster_type = cluster_type + list(np.zeros(len(clusters_pos), dtype=np.uint8))
        cluster_type = cluster_type + cluster_type_embeds
        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.tensor(cluster_type).to(self.device)
        return all_clusters, cluster_type

    def _cluster5(self, semantic_logits, offset_logits, embed_logits):
        predicted_labels = torch.max(semantic_logits, 1)[1]

        clusters_pos = []
        clusters_pos = region_grow(
            self.raw_pos + offset_logits,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            nsample=200,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        clusters_pos = self._merge_clusters_by_iou(clusters_pos, threshold=0.5)

        N = embed_logits.shape[0]
        ind = torch.arange(0, N)
        unique_predicted_labels = torch.unique(predicted_labels)
        ignore_labels = self._stuff_classes.to(self.device)

        label_mask = torch.ones(predicted_labels.shape[0], dtype=torch.bool)
        for l in unique_predicted_labels:
            if l in ignore_labels:
                label_mask_l = predicted_labels == l
                label_mask[label_mask_l] = False

        local_ind = ind[label_mask]
        label_batch = self.input.batch[label_mask]
        unique_in_batch = torch.unique(label_batch)

        log.debug("[CLUSTER5] region_grow聚类数量: %d, 前景点数: %d, bandwidth: %.3f",
                   len(clusters_pos), len(local_ind), self.opt.bandwidth)

        embeds_u = embed_logits[label_mask]
        clusters_embed, cluster_type_embeds = meanshift_cluster.cluster_single(embeds_u, unique_in_batch, label_batch, local_ind, 1, self.opt.bandwidth)

        log.debug("[CLUSTER5] MeanShift聚类完成, 聚类数量: %d", len(clusters_embed))

        all_clusters = []
        cluster_type = []
        all_clusters = all_clusters + clusters_pos
        all_clusters = all_clusters + clusters_embed
        cluster_type = cluster_type + list(np.zeros(len(clusters_pos), dtype=np.uint8))
        cluster_type = cluster_type + cluster_type_embeds
        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.tensor(cluster_type).to(self.device)
        return all_clusters, cluster_type

    def _cluster6(self, semantic_logits, offset_logits, embed_logits):
        predicted_labels = torch.max(semantic_logits, 1)[1]

        clusters_pos = region_grow(
            self.raw_pos,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            nsample=200,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        clusters_votes = region_grow(
            self.raw_pos + offset_logits,
            predicted_labels,
            self.input.batch.to(self.device),
            ignore_labels=self._stuff_classes.to(self.device),
            radius=self.opt.cluster_radius_search,
            nsample=200,
            min_cluster_size=self.opt.get("min_cluster_size", 30)
        )

        clusters_pos = self._merge_clusters_by_iou(clusters_pos, threshold=0.5)

        N = embed_logits.shape[0]
        ind = torch.arange(0, N)
        unique_predicted_labels = torch.unique(predicted_labels)
        ignore_labels = self._stuff_classes.to(self.device)

        label_mask = torch.ones(predicted_labels.shape[0], dtype=torch.bool)
        for l in unique_predicted_labels:
            if l in ignore_labels:
                label_mask_l = predicted_labels == l
                label_mask[label_mask_l] = False

        local_ind = ind[label_mask]
        label_batch = self.input.batch[label_mask]
        unique_in_batch = torch.unique(label_batch)

        log.debug("[CLUSTER6] region_grow聚类: pos=%d, votes=%d, 前景点数: %d, bandwidth: %.3f",
                   len(clusters_pos), len(clusters_votes), len(local_ind), self.opt.bandwidth)

        embeds_u = embed_logits[label_mask]
        clusters_embed, cluster_type_embeds = meanshift_cluster.cluster_single(embeds_u, unique_in_batch, label_batch, local_ind, 2, self.opt.bandwidth)

        log.debug("[CLUSTER6] MeanShift聚类完成, 聚类数量: %d", len(clusters_embed))

        all_clusters = []
        cluster_type = []
        all_clusters = all_clusters + clusters_pos
        all_clusters = all_clusters + clusters_votes
        all_clusters = all_clusters + clusters_embed
        cluster_type = cluster_type + list(np.zeros(len(clusters_pos), dtype=np.uint8))
        cluster_type = cluster_type + list(np.ones(len(clusters_votes), dtype=np.uint8))
        cluster_type = cluster_type + cluster_type_embeds
        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.tensor(cluster_type).to(self.device)

        return all_clusters, cluster_type

    def _cluster7(self, semantic_logits, offset_logits, embed_logits=None):
        predicted_labels = torch.max(semantic_logits, 1)[1]
        batch = self.input.batch.to(self.device)
        pos = self.raw_pos.to(self.device)

        wood_mask = predicted_labels == 1
        leaf_mask = predicted_labels == 2

        wood_indices = torch.where(wood_mask)[0].to(self.device)
        leaf_indices = torch.where(leaf_mask)[0].to(self.device)

        if wood_mask.sum() == 0:
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        import os as _os
        _gt_offset_mode = _os.environ.get("GITS_CLUSTER7_GT_OFFSET", "0") == "1"
        _prefilt_h = _os.environ.get("GITS_CLUSTER7_HEIGHT_PREFILTER", "")
        _all_wood_indices = None

        if _prefilt_h:
            _h = float(_prefilt_h)
            _non_tree = predicted_labels == 0
            _ground_z = (torch.quantile(pos[_non_tree, 2], 0.02)
                         if _non_tree.sum() > 0 else pos[:, 2].min())
            _all_wood_indices = wood_indices.clone()
            _keep = (pos[wood_indices, 2] - _ground_z) < _h
            wood_indices = wood_indices[_keep]
            wood_mask = torch.zeros_like(wood_mask)
            wood_mask[wood_indices] = True
            log.info("[DIAG] wood 离地<%.1fm 过滤: 保留 %d 点 (地面z=%.2f)",
                     _h, len(wood_indices), float(_ground_z))
            if len(wood_indices) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        _low_leaf_h = float(_os.environ.get("GITS_CLUSTER7_LOW_LEAF_SEED_H", "0") or 0)
        low_leaf_seed_mask = None
        seed_mask = wood_mask
        seed_indices = wood_indices
        if _low_leaf_h > 0 and not _gt_offset_mode and leaf_mask.any():
            _ground = torch.empty(pos.shape[0], device=self.device)
            for _b in torch.unique(batch):
                _bm = batch == _b
                _nt = _bm & (predicted_labels == 0)
                _gz = torch.quantile(pos[_nt, 2], 0.02) if _nt.any() else pos[_bm, 2].min()
                _ground[_bm] = _gz
            low_leaf_seed_mask = leaf_mask & ((pos[:, 2] - _ground) < _low_leaf_h)
            seed_mask = wood_mask | low_leaf_seed_mask
            seed_indices = torch.where(seed_mask)[0].to(self.device)
            log.info("[LowLeafSeed] h=%.1fm: wood=%d, low_leaf=%d, seed_total=%d",
                     _low_leaf_h, int(wood_mask.sum()), int(low_leaf_seed_mask.sum()), len(seed_indices))
            if int(low_leaf_seed_mask.sum()) == 0:
                low_leaf_seed_mask = None
                seed_mask = wood_mask
                seed_indices = wood_indices

        z_scale = self.opt.get("cluster7_z_scale", 2.0)
        enable_filtering = self.opt.get("cluster7_enable_filtering", False)
        debug_clustering = self.opt.get("debug_clustering", False)
        cluster_radius = self.opt.cluster_radius_search
        leaf_assign_radius = self.opt.get("cluster7_initial_radius", cluster_radius)
        min_cluster_size = self.opt.get("min_cluster_size", 30)

        wood_pos = pos[seed_mask]
        wood_offset = offset_logits[seed_mask]
        wood_batch = batch[seed_mask]

        if _gt_offset_mode:
            _inst = getattr(self.input, 'instance_labels', None)
            if _inst is None:
                log.warning("[DIAG] 无 instance_labels，退回预测偏移")
            else:
                _inst = _inst.to(self.device)
                _gt_off = torch.zeros_like(pos)
                _valid = _inst > 0
                _ids = torch.unique(_inst[_valid])
                _gt_center_mode = _os.environ.get("GITS_CLUSTER7_GT_OFFSET_MODE", "aabb")
                for _i in _ids:
                    _m = _inst == _i
                    _q = pos[_m]
                    if _gt_center_mode == "base":
                        _z = _q[:, 2]
                        _k = min(10, max(1, len(_z) - 1))
                        _minz = torch.topk(_z, _k, largest=False).values[-1]
                        _band = _q[_z <= _minz + 0.5]
                        _c = _band.mean(0) if len(_band) > 0 else _q[_z.argmin()]
                    else:
                        _c = 0.5 * (_q.max(0)[0] + _q.min(0)[0])
                    _gt_off[_m] = _c - _q
                log.info("[DIAG] GT offset 中心模式=%s", _gt_center_mode)
                _keep_gt = _inst[wood_indices] > 0
                if not bool(_keep_gt.all()):
                    wood_indices = wood_indices[_keep_gt]
                    wood_mask = torch.zeros_like(wood_mask)
                    wood_mask[wood_indices] = True
                    wood_pos = pos[wood_mask]
                    wood_batch = batch[wood_mask]
                wood_offset = _gt_off[wood_mask]
                log.info("[DIAG] 使用 GT offset: 实例数=%d, wood点=%d (剔除无实例wood点=%d)",
                         len(_ids), len(wood_indices), int((~_keep_gt).sum()))

        wood_offset_pos = wood_pos + wood_offset

        wood_offset_pos_scaled = wood_offset_pos.clone()
        wood_offset_pos_scaled[:, 2] = wood_offset_pos_scaled[:, 2] / z_scale

        wood_predicted_labels = torch.ones(seed_mask.sum(), dtype=predicted_labels.dtype, device=self.device)

        wood_clusters_raw = region_grow(
            wood_offset_pos_scaled,
            wood_predicted_labels,
            wood_batch,
            ignore_labels=torch.tensor([0], device=self.device),
            radius=cluster_radius,
            nsample=200,
            min_cluster_size=min_cluster_size
        )

        merge_threshold = self.branch_connect_threshold if hasattr(self, 'branch_connect_threshold') else 0.3
        wood_clusters_raw = self._merge_clusters_by_iou(wood_clusters_raw, threshold=merge_threshold)

        wood_clusters = []
        for cluster in wood_clusters_raw:
            global_indices = seed_indices[cluster.to(self.device)]
            wood_clusters.append(global_indices)

        assigned_wood_indices = set()
        for cluster in wood_clusters:
            assigned_wood_indices.update(cluster.tolist())

        unassigned_wood_indices = wood_indices[~torch.tensor([i.item() in assigned_wood_indices for i in wood_indices], device=self.device)]
        num_unassigned = unassigned_wood_indices.shape[0]
        num_total_wood = wood_indices.shape[0]

        if num_unassigned > 0:
            if debug_clustering:
                log.info(f"[Cluster7调试] 未分配wood点: {num_unassigned}/{num_total_wood} ({100*num_unassigned/num_total_wood:.1f}%)")

            unassigned_pos = pos[unassigned_wood_indices].cpu().numpy()
            assigned_pos = pos[list(assigned_wood_indices)].cpu().numpy()

            if len(assigned_pos) > 0 and debug_clustering:
                from scipy.spatial import cKDTree
                tree = cKDTree(assigned_pos)
                distances, _ = tree.query(unassigned_pos, k=1)
                log.info(f"[Cluster7调试] 未分配点与已分配点距离: min={distances.min():.2f}m, max={distances.max():.2f}m, mean={distances.mean():.2f}m")

                isolated_count = (distances > 1.0).sum()
                if isolated_count > 0:
                    log.info(f"[Cluster7调试] 孤立wood点(距已分配>1m): {isolated_count}个")

            if len(unassigned_pos) >= 10 and debug_clustering:
                from sklearn.cluster import DBSCAN
                clustering = DBSCAN(eps=0.5, min_samples=5).fit(unassigned_pos)
                labels = clustering.labels_
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                if n_clusters > 0:
                    log.info(f"[Cluster7调试] 未分配wood点形成{n_clusters}个小群体（DBSCAN检测）")
                    for label in set(labels):
                        if label == -1:
                            continue
                        cluster_size = (labels == label).sum()
                        if cluster_size >= 30:
                            log.info(f"  - 群体{label}: {cluster_size}个点（可能形成小树）")

        if len(wood_clusters) == 0:
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        if low_leaf_seed_mask is not None:
            from sklearn.decomposition import PCA as _PCA
            _kept = []
            _n_leaf_only = 0
            for _c in wood_clusters:
                if int(wood_mask[_c].sum()) > 0:
                    _kept.append(_c)
                    continue
                _p = pos[_c].detach().cpu().numpy()
                if len(_p) < 30:
                    continue
                if float(_p[:, 2].max() - _p[:, 2].min()) < 1.5:
                    continue
                if len(_p) >= 3:
                    _pca = _PCA(n_components=3).fit(_p)
                    _vr = float(_pca.explained_variance_ratio_[0])
                    _cos = float(np.clip(abs(np.dot(_pca.components_[0], np.array([0.0, 0.0, 1.0]))), 0.0, 1.0))
                    _incl = float(np.degrees(np.arccos(_cos)))
                    if not (_vr >= 0.5 and _incl <= 60):
                        continue
                _n_leaf_only += 1
                _kept.append(_c)
            log.info("[LowLeafSeed] 纯 leaf 候选簇: 过滤前 %d, 保留 %d (其中纯 leaf %d)",
                     len(wood_clusters), len(_kept), _n_leaf_only)
            wood_clusters = _kept
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        enable_dbscan_split = self.opt.get("cluster7_enable_dbscan_split", True)
        if enable_dbscan_split:
            wood_clusters = self._split_merged_wood_clusters(
                wood_clusters,
                pos,
                min_cluster_size=min_cluster_size
            )
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        enable_seed_split = self.opt.get("cluster7_enable_seed_split", False)
        enable_slice_split = self.opt.get("cluster7_enable_slice_split", False)

        if enable_seed_split and self.seed_mask_enabled:
            wood_clusters = self._split_by_seed_mask(
                wood_clusters, pos, self._offset_pos, self._backbone_features_for_seed,
                min_cluster_size=min_cluster_size,
                embed=embed_logits,
            )
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)
        elif enable_slice_split:
            if debug_clustering:
                log.info(f"[切片分离配置] cluster7_enable_slice_split={enable_slice_split}")
            gt_labels = getattr(self.input, 'original_instance_labels', None)
            has_original = gt_labels is not None
            if gt_labels is None:
                gt_labels = getattr(self.input, 'instance_labels', None)
            tree_id_mapping = getattr(self.input, 'tree_id_mapping', None)
            if isinstance(tree_id_mapping, list) and len(tree_id_mapping) > 0:
                tree_id_mapping = tree_id_mapping[0] if isinstance(tree_id_mapping[0], dict) else None
            if has_original:
                tree_id_mapping = None
            original_pos = getattr(self.input, 'original_pos', None)
            origin_id = getattr(self.input, 'origin_id', None)
            if original_pos is not None and origin_id is not None:
                log.info(f"[原始坐标DEBUG] original_pos.shape={original_pos.shape}, origin_id.shape={origin_id.shape}, "
                         f"origin_id.max()={origin_id.max().item() if origin_id.numel() > 0 else 'N/A'}, "
                         f"pos.shape={pos.shape}")
            wood_clusters = self._split_wood_clusters_by_slicing(
                wood_clusters,
                pos,
                offset_logits,
                embed_logits,
                min_cluster_size=min_cluster_size,
                gt_labels=gt_labels,
                tree_id_mapping=tree_id_mapping,
                predicted_labels=predicted_labels,
                original_pos=original_pos,
                origin_id=origin_id
            )
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        if enable_filtering:
            pca_min_variance = self.opt.get("cluster7_pca_min_variance", 0.7)
            max_inclination = self.opt.get("cluster7_max_inclination", 30)
            min_height = self.opt.get("cluster7_min_height", 1.5)

            if debug_clustering:
                log.info(f"[过滤配置] enable_filtering={enable_filtering}, "
                          f"pca_min_variance={pca_min_variance}, "
                          f"max_inclination={max_inclination}, "
                          f"min_height={min_height}")
                log.info(f"[过滤前] wood聚类数={len(wood_clusters)}")

            wood_clusters = self._filter_wood_clusters_by_height(
                wood_clusters, pos,
                min_height=min_height
            )

            if debug_clustering:
                log.info(f"[过滤后] wood聚类数={len(wood_clusters)}")

            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        small_cluster_threshold = 200
        suspicious_clusters = []

        global_min_z = self.raw_pos[:, 2].min().item()
        ground_threshold = global_min_z + 2.0

        from sklearn.decomposition import PCA

        for i, cluster in enumerate(wood_clusters):
            if low_leaf_seed_mask is not None and int(wood_mask[cluster].sum()) == 0:
                continue
            if len(cluster) < small_cluster_threshold:
                cluster_pos = self.raw_pos[cluster]

                min_z_idx = cluster_pos[:, 2].argmin()
                lowest_point = cluster_pos[min_z_idx]
                lowest_z = lowest_point[2].item()

                cluster_pos_np = cluster_pos.cpu().numpy()
                z_range = cluster_pos_np[:, 2].max() - cluster_pos_np[:, 2].min()

                if len(cluster_pos_np) >= 3:
                    pca = PCA(n_components=3)
                    pca.fit(cluster_pos_np)

                    pc1 = pca.components_[0]
                    cos_angle = np.dot(pc1, np.array([0, 0, 1]))
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    inclination = np.degrees(np.arccos(cos_angle))

                    variance_ratio = pca.explained_variance_ratio_[0]

                    is_vertical = variance_ratio >= 0.5 and inclination <= 60
                else:
                    inclination = 0
                    variance_ratio = 0
                    is_vertical = False

                nearby_mask = torch.norm(self.raw_pos[:, :2] - lowest_point[:2], dim=1) < 0.5
                nearby_z_mask = torch.abs(self.raw_pos[:, 2] - lowest_z) < 0.3
                nearby_points = nearby_mask & nearby_z_mask

                nearby_wood = (predicted_labels[nearby_points] == 1).sum().item()
                nearby_nontree = (predicted_labels[nearby_points] == 0).sum().item()

                is_near_ground = lowest_z < ground_threshold

                if not is_near_ground and nearby_wood > nearby_nontree:
                    should_merge = True
                else:
                    should_merge = False

                is_ground_bump = z_range < 2.5

                if is_ground_bump:
                    should_merge = True
                    filter_reason = "地面凸包过滤"
                elif not is_near_ground and nearby_wood > nearby_nontree:
                    should_merge = True
                    filter_reason = "悬浮枝干合并"
                else:
                    should_merge = False
                    filter_reason = "保留"

                if debug_clustering:
                    log.info(f"[悬空检查] 聚类{i}: {len(cluster)}点, 最低点Z={lowest_z:.2f}m, "
                            f"Z范围={z_range:.2f}m, "
                            f"PCA方差={variance_ratio:.2f}, 倾斜={inclination:.1f}°, "
                            f"附近wood={nearby_wood}, nontree={nearby_nontree}, "
                            f"{'接近地面' if is_near_ground else '悬浮'}, "
                            f"判定={filter_reason}")

                if should_merge:
                    suspicious_clusters.append(i)

        if len(suspicious_clusters) > 0 and len(wood_clusters) > len(suspicious_clusters):
            if debug_clustering:
                log.info(f"[悬空合并] 将{len(suspicious_clusters)}个悬浮聚类合并到最近大聚类")

            large_clusters = [c for i, c in enumerate(wood_clusters) if i not in suspicious_clusters]
            small_clusters = [(i, c) for i, c in enumerate(wood_clusters) if i in suspicious_clusters]

            large_centers = []
            for c in large_clusters:
                large_centers.append(self.raw_pos[c, :2].mean(dim=0))
            large_centers = torch.stack(large_centers)

            merged_large = [c.clone() for c in large_clusters]
            for orig_idx, small_c in small_clusters:
                small_center = self.raw_pos[small_c, :2].mean(dim=0)
                dists = torch.norm(large_centers - small_center, dim=1)
                nearest_idx = dists.argmin().item()
                merged_large[nearest_idx] = torch.cat([merged_large[nearest_idx], small_c])
                if debug_clustering:
                    log.info(f"  悬浮聚类{orig_idx}({len(small_c)}点) → 大聚类{nearest_idx}")

            wood_clusters = merged_large
            if debug_clustering:
                log.info(f"[悬空合并] 合并后剩余{len(wood_clusters)}个wood聚类")

        skip_leaf_assignment = self.opt.get("cluster7_skip_leaf_assignment", False)
        if debug_clustering:
            log.info(f"[Cluster7] skip_leaf_assignment配置值: {skip_leaf_assignment}")
        if skip_leaf_assignment:
            if debug_clustering:
                log.info(f"[Cluster7] 跳过leaf分配，仅返回 {len(wood_clusters)} 个wood聚类")
            all_clusters = wood_clusters
        elif leaf_mask.sum() > 0:
            if low_leaf_seed_mask is not None:
                assign_leaf_mask = leaf_mask & ~low_leaf_seed_mask
                assign_leaf_indices = torch.where(assign_leaf_mask)[0].to(self.device)
            else:
                assign_leaf_mask = leaf_mask
                assign_leaf_indices = leaf_indices
            if debug_clustering:
                log.info(f"[Cluster7] 开启leaf分配，共 {assign_leaf_mask.sum().item()} 个leaf点，分配到 {len(wood_clusters)} 个wood聚类")
            all_clusters = []
            leaf_pos = pos[assign_leaf_mask]
            leaf_offset = offset_logits[assign_leaf_mask]
            leaf_offset_pos = leaf_pos + leaf_offset

            leaf_batch = batch[assign_leaf_mask]
            unique_batches = torch.unique(batch)

            for b in unique_batches:
                batch_leaf_mask = leaf_batch == b
                batch_leaf_indices = assign_leaf_indices[batch_leaf_mask]
                batch_leaf_offset_pos = leaf_offset_pos[batch_leaf_mask]
                batch_leaf_batch_local = leaf_batch[batch_leaf_mask]

                if batch_leaf_indices.shape[0] == 0:
                    continue

                batch_wood_global_indices = seed_indices[wood_batch == b]
                if batch_wood_global_indices.shape[0] == 0:
                    continue

                batch_wood_offset_pos_local = wood_offset_pos[wood_batch == b]
                batch_wood_batch_local = wood_batch[wood_batch == b]

                N_wood_local = batch_wood_global_indices.shape[0]
                global_to_local = {}
                for local_idx, global_idx in enumerate(batch_wood_global_indices.tolist()):
                    global_to_local[global_idx] = local_idx

                batch_wood_clusters_local = []
                for cluster in wood_clusters:
                    cluster_batch = batch[cluster]
                    if (cluster_batch == b).any():
                        batch_cluster_global = cluster[cluster_batch == b]
                        local_indices = []
                        for global_idx in batch_cluster_global.tolist():
                            if global_idx in global_to_local:
                                local_indices.append(global_to_local[global_idx])
                        if len(local_indices) > 0:
                            batch_wood_clusters_local.append(torch.tensor(local_indices, dtype=torch.long, device=self.device))

                if len(batch_wood_clusters_local) == 0:
                    continue

                batch_wood_clusters_local = [c for c in batch_wood_clusters_local if c.shape[0] >= 5]
                if len(batch_wood_clusters_local) == 0:
                    continue

                use_region_growing = self.opt.get("leaf_assign_region_grow", False)

                leaf_embed_src = self.embed_leaf_logits if self.use_dual_embed_head else embed_logits
                leaf_embed_batch = leaf_embed_src[batch_leaf_indices] if leaf_embed_src is not None else None
                wood_embed_batch = leaf_embed_src[batch_wood_global_indices] if leaf_embed_src is not None else None

                if use_region_growing:
                    merged_clusters = self._assign_leaf_by_region_growing(
                        batch_wood_clusters_local,
                        batch_leaf_offset_pos,
                        batch_leaf_batch_local,
                        batch_leaf_indices,
                        batch_wood_offset_pos_local,
                        batch_wood_global_indices,
                        batch_wood_batch_local,
                        z_scale=z_scale,
                        leaf_embed=leaf_embed_batch,
                        wood_embed=wood_embed_batch,
                    )
                else:
                    merged_clusters = self._assign_leaf_to_wood(
                        batch_wood_clusters_local,
                        batch_leaf_offset_pos,
                        batch_leaf_batch_local,
                        batch_leaf_indices,
                        batch_wood_offset_pos_local,
                        batch_wood_global_indices,
                        batch_wood_batch_local,
                        z_scale=z_scale,
                        leaf_embed=leaf_embed_batch,
                        wood_embed=wood_embed_batch,
                    )

                if len(merged_clusters) > 0 and debug_clustering:
                    total_points = sum(len(c) for c in merged_clusters)
                    log.info(f"[Cluster7] batch{b}: leaf分配完成，{len(merged_clusters)}个聚类，共{total_points}点")

                all_clusters.extend(merged_clusters)

            if len(all_clusters) == 0:
                all_clusters = wood_clusters

        if len(all_clusters) > 1:
            final_merge_threshold = self.opt.get("final_merge_threshold", 0.25)

            debug_merge_pairs = self.opt.get("debug_merge_pairs", None)
            if debug_merge_pairs:
                log.info(f"[DEBUG] 最终合并前聚类数: {len(all_clusters)}")
                for idx, cluster in enumerate(all_clusters):
                    log.info(f"  聚类{idx}: 点数={len(cluster)}")
                debug_pairs = [(int(p[0]), int(p[1])) for p in debug_merge_pairs]
                all_clusters = self._merge_clusters_by_iou(all_clusters, threshold=final_merge_threshold, debug_pairs=debug_pairs)
            else:
                all_clusters = self._merge_clusters_by_iou(all_clusters, threshold=final_merge_threshold)

            if debug_clustering:
                log.info(f"[Cluster7] 最终合并后: {len(all_clusters)}个聚类")
                total_wood = 0
                total_leaf = 0
                for i, cluster in enumerate(all_clusters[:5]):
                    cluster_pred = predicted_labels[cluster]
                    wood_cnt = (cluster_pred == 1).sum().item()
                    leaf_cnt = (cluster_pred == 2).sum().item()
                    total_wood += wood_cnt
                    total_leaf += leaf_cnt
                    if i < 3:
                        log.info(f"  cluster{i}: {len(cluster)}点, wood={wood_cnt}, leaf={leaf_cnt}")
                log.info(f"[Cluster7] 统计(前5个聚类): wood={total_wood}, leaf={total_leaf}")

        energy_split_enabled = self.opt.get("enable_energy_split", False)
        if energy_split_enabled and len(all_clusters) > 1 and embed_logits is not None:
            tree_clusters = all_clusters[1:] if (predicted_labels[0] == 0).all() else all_clusters
            if len(tree_clusters) > 0:
                offset_threshold = self.opt.get("energy_offset_threshold", 0.5)
                embed_threshold = self.opt.get("energy_embed_threshold", 0.3)
                min_split_size = self.opt.get("energy_min_split_size", 10)

                split_tree_clusters = self._split_clusters_by_energy(
                    tree_clusters,
                    self.raw_pos,
                    offset_logits,
                    embed_logits,
                    predicted_labels,
                    offset_threshold=offset_threshold,
                    embed_threshold=embed_threshold,
                    min_cluster_size=min_split_size
                )

                if (predicted_labels[0] == 0).all() and len(all_clusters) > 0:
                    all_clusters = [all_clusters[0]] + split_tree_clusters
                else:
                    all_clusters = split_tree_clusters

                if debug_clustering:
                    log.info(f"能量分割: {len(tree_clusters)} → {len(split_tree_clusters)} 个聚类")

        nontree_mask = predicted_labels == 0
        if nontree_mask.sum() > 0:
            nontree_indices = torch.where(nontree_mask)[0].to(self.device)
            all_clusters.insert(0, nontree_indices)

        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.full((len(all_clusters),), 7, dtype=torch.uint8).to(self.device)

        return all_clusters, cluster_type

    def _cluster8_root_first(self, semantic_logits, offset_logits, embed_logits=None):
        predicted_labels = torch.max(semantic_logits, 1)[1]
        batch = self.input.batch.to(self.device)
        pos = self.raw_pos.to(self.device)

        ground_contact_threshold = self.opt.get("cluster8_ground_contact", 0.5)
        upward_search_radius = self.opt.get("cluster8_upward_radius", 0.5)
        root_seed_eps = self.opt.get("cluster8_root_seed_eps", 0.5)
        min_cluster_size = self.opt.get("min_cluster_size", 30)

        nontree_mask = predicted_labels == 0
        wood_mask = predicted_labels == 1
        leaf_mask = predicted_labels == 2

        nontree_indices = torch.where(nontree_mask)[0].to(self.device)
        wood_indices = torch.where(wood_mask)[0].to(self.device)

        if wood_mask.sum() == 0:
            log.info("[Cluster8] 无wood点，返回空聚类")
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        log.info(f"[Cluster8] 点云统计: wood={wood_mask.sum()}, leaf={leaf_mask.sum()}")

        if nontree_mask.sum() > 0:
            ground_z = pos[nontree_mask][:, 2].min().item()
        else:
            ground_z = pos[:, 2].min().item()
        log.info(f"[Cluster8] 地面高度Z={ground_z:.2f}m")

        wood_pos = pos[wood_mask]
        wood_z_values = wood_pos[:, 2]

        ground_contact_threshold_strict = self.opt.get("cluster8_ground_contact", 0.3)

        root_candidate_mask = wood_z_values <= (ground_z + ground_contact_threshold_strict)
        root_candidate_indices = torch.where(root_candidate_mask)[0]

        if root_candidate_indices.sum() == 0:
            n_roots = min(50, wood_mask.sum().item())
            _, root_candidate_indices = torch.topk(wood_z_values, k=n_roots, largest=False)

        root_seed_global_indices = wood_indices[root_candidate_indices]
        log.info(f"[Cluster8] 找到{len(root_seed_global_indices)}个根部候选点")

        from sklearn.cluster import DBSCAN as SklearnDBSCAN
        from sklearn.preprocessing import normalize

        root_pos = pos[root_seed_global_indices].cpu().numpy()

        root_clustering_coarse = SklearnDBSCAN(eps=0.3, min_samples=3).fit(root_pos)
        root_labels_coarse = root_clustering_coarse.labels_

        unique_coarse = [l for l in set(root_labels_coarse) if l != -1]
        log.info(f"[Cluster8] 粗聚类发现{len(unique_coarse)}个根部区域")

        root_labels_final = root_labels_coarse.copy()

        if embed_logits is not None and len(unique_coarse) > 0:
            root_embed = embed_logits[root_seed_global_indices].cpu().numpy()
            root_embed_norm = normalize(root_embed, axis=1)

            for coarse_label in unique_coarse:
                coarse_mask = root_labels_coarse == coarse_label
                coarse_indices = np.where(coarse_mask)[0]

                if len(coarse_indices) < 5:
                    continue

                coarse_embed = root_embed_norm[coarse_indices]
                embed_sim = np.dot(coarse_embed, coarse_embed.T)

                avg_sim = (embed_sim.sum() - len(coarse_indices)) / (len(coarse_indices) * (len(coarse_indices) - 1))

                if avg_sim < 0.7:
                    embed_dist = 1 - embed_sim
                    embed_dist = np.clip(embed_dist, 0, 2)

                    from scipy.spatial.distance import cdist
                    spatial_dist = cdist(root_pos[coarse_indices], root_pos[coarse_indices])
                    spatial_dist_norm = spatial_dist / (spatial_dist.max() + 1e-6)

                    combined = 0.5 * spatial_dist_norm + 0.5 * embed_dist

                    fine_clustering = SklearnDBSCAN(eps=0.3, min_samples=2, metric='precomputed').fit(combined)
                    fine_labels = fine_clustering.labels_

                    max_label = root_labels_final.max()
                    for i, fine_label in enumerate(fine_labels):
                        if fine_label > 0:
                            global_idx = coarse_indices[i]
                            root_labels_final[global_idx] = max_label + fine_label

        unique_labels = [l for l in set(root_labels_final) if l != -1]
        n_trees = len(unique_labels)
        log.info(f"[Cluster8] 嵌入细分后发现{n_trees}棵潜在树木")

        from torch_geometric.nn import knn

        wood_offset_pos = pos[wood_mask] + offset_logits[wood_mask]

        z_scale = self.opt.get("cluster7_z_scale", 2.0)
        wood_offset_pos_scaled = wood_offset_pos.clone()
        wood_offset_pos_scaled[:, 2] = wood_offset_pos_scaled[:, 2] / z_scale

        all_clusters = []

        root_centers = []
        for label in unique_labels:
            mask = root_labels_final == label
            root_indices = root_seed_global_indices[torch.as_tensor(mask, device=self.device)]
            center = pos[root_indices].mean(dim=0)
            root_centers.append(center)
        root_centers = torch.stack(root_centers) if root_centers else torch.empty(0, 3, device=self.device)

        if len(root_centers) == 0:
            log.info("[Cluster8] 无有效根部中心，回退到cluster7")
            return self._cluster7(semantic_logits, offset_logits, embed_logits)

        wood_to_root_dist = torch.cdist(wood_offset_pos_scaled, root_centers)
        nearest_root = wood_to_root_dist.argmin(dim=1)

        for tree_id in range(n_trees):
            tree_wood_local_mask = nearest_root == tree_id
            tree_wood_indices = wood_indices[tree_wood_local_mask]

            if len(tree_wood_indices) >= min_cluster_size:
                all_clusters.append(tree_wood_indices)
                log.info(f"[Cluster8] 树{tree_id+1}: {len(tree_wood_indices)}个wood点")

        log.info(f"[Cluster8] 共分配{len(all_clusters)}个wood聚类")

        assigned_set = set()
        for cluster in all_clusters:
            assigned_set.update(cluster.tolist())

        unassigned_mask = torch.tensor([idx.item() not in assigned_set for idx in wood_indices], device=self.device)
        unassigned_wood_indices = wood_indices[unassigned_mask]

        if len(unassigned_wood_indices) > 0:
            log.info(f"[Cluster8] 未分配wood点: {len(unassigned_wood_indices)}个")
            if len(all_clusters) > 0:
                cluster_centers = torch.stack([pos[c].mean(dim=0) for c in all_clusters])
                unassigned_pos = pos[unassigned_wood_indices]
                dist_matrix = torch.cdist(unassigned_pos, cluster_centers)
                nearest_cluster = dist_matrix.argmin(dim=1)
                max_dist = dist_matrix.min(dim=1).values

                for i, (wood_idx, cluster_idx, d) in enumerate(zip(unassigned_wood_indices, nearest_cluster, max_dist)):
                    if d < 5.0:
                        all_clusters[cluster_idx] = torch.cat([all_clusters[cluster_idx], wood_idx.unsqueeze(0)])

        log.info(f"[Cluster8] 跳过leaf分配（测试wood分割）")

        if nontree_mask.sum() > 0:
            all_clusters.insert(0, nontree_indices)

        merge_threshold = self.opt.get("final_merge_threshold", 0.3)
        if len(all_clusters) > 1:
            all_clusters = self._merge_clusters_by_iou(all_clusters, threshold=merge_threshold)

        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.full((len(all_clusters),), 8, dtype=torch.uint8).to(self.device)

        log.info(f"[Cluster8] 最终聚类数: {len(all_clusters)}")
        return all_clusters, cluster_type

    def _save_skeleton_visualization(self, cluster_pos, centers, center_labels,
                                      assignments=None, n_sub_clusters=None, cluster_idx=0, prefix="skeleton"):
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            import os
            import numpy as np

            viz_dir = "skeleton_viz"
            os.makedirs(viz_dir, exist_ok=True)

            import matplotlib.cm as cm
            n_comp = len(set(center_labels))
            colors = cm.tab10(np.linspace(0, 1, max(n_comp, 1)))

            fig = plt.figure(figsize=(18, 6))

            comp_centers_list = []
            for label in range(n_comp):
                mask = center_labels == label
                comp_centers_list.append(centers[mask])

            ax1 = fig.add_subplot(131, projection='3d')
            ax1.view_init(elev=90, azim=-90)
            ax1.scatter(cluster_pos[:, 0], cluster_pos[:, 1], cluster_pos[:, 2],
                       c='lightgray', s=2, alpha=0.3, label='wood')

            for ci, comp_c in enumerate(comp_centers_list):
                ax1.scatter(comp_c[:, 0], comp_c[:, 1], comp_c[:, 2],
                          c=[colors[ci]], s=40, marker='o', label=f'cluster{ci}' if n_comp <= 10 else '')

            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            ax1.set_zlabel('Z')
            ax1.set_title(f'Top View ({n_comp} center clusters)')
            if n_comp <= 10:
                ax1.legend(fontsize=8)

            ax2 = fig.add_subplot(132, projection='3d')
            ax2.view_init(elev=20, azim=-60)
            ax2.scatter(cluster_pos[:, 0], cluster_pos[:, 1], cluster_pos[:, 2],
                       c='lightgray', s=2, alpha=0.3, label='wood')

            for ci, comp_c in enumerate(comp_centers_list):
                ax2.scatter(comp_c[:, 0], comp_c[:, 1], comp_c[:, 2],
                          c=[colors[ci]], s=40, marker='o')

            ax2.set_xlabel('X')
            ax2.set_ylabel('Y')
            ax2.set_zlabel('Z')
            ax2.set_title('Side View')

            ax3 = fig.add_subplot(133)
            if assignments is not None and len(set(assignments)) > 1:
                n_clusters = len(set(a for a in assignments if a >= 0))
                assign_colors = cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))
                for i in range(n_clusters):
                    mask = assignments == i
                    if mask.sum() > 0:
                        ax3.scatter(cluster_pos[mask, 0], cluster_pos[mask, 1],
                                  c=[assign_colors[i]], s=3, alpha=0.6,
                                  label=f'sub{i}({mask.sum()})' if n_clusters <= 10 else '')
                ax3.set_title(f'Split Result: {n_clusters} sub-clusters')
                if n_clusters <= 10:
                    ax3.legend(fontsize=7, markerscale=3)
            else:
                ax3.scatter(cluster_pos[:, 0], cluster_pos[:, 1], c='gray', s=3, alpha=0.5)
                ax3.set_title(f'Wood Points XY ({len(cluster_pos)} pts)')

            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_aspect('equal')

            title = f'Cluster {cluster_idx} Skeleton'
            if n_sub_clusters is not None:
                title += f' → {n_sub_clusters} trees'
            fig.suptitle(title, fontsize=14)

            plt.tight_layout()
            path = os.path.join(viz_dir, f"{prefix}_cluster{cluster_idx}.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            log.info(f"  [骨架可视化] 保存: {path}")
        except Exception as e:
            log.warning(f"  [骨架可视化] 失败: {e}")

            for ci, comp in enumerate(components):
                sorted_comp = sorted(comp, key=lambda idx: centers[idx, 2])
                for i in range(len(sorted_comp) - 1):
                    c1 = centers[sorted_comp[i]]
                    c2 = centers[sorted_comp[i + 1]]
                    dz = abs(c1[2] - c2[2])
                    if dz < 0.01:
                        continue
                    ax2.plot([c1[0], c2[0]], [c1[1], c2[1]], [c1[2], c2[2]],
                            c=colors[ci], linewidth=1.5, alpha=0.8)

            ax2.set_xlabel('X')
            ax2.set_ylabel('Y')
            ax2.set_zlabel('Z')
            ax2.set_title('Side View')

            ax3 = fig.add_subplot(133)
            if assignments is not None:
                n_clusters = len(set(assignments))
                assign_colors = cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))
                for i in range(n_clusters):
                    mask = assignments == i
                    if mask.sum() > 0:
                        ax3.scatter(cluster_pos[mask, 0], cluster_pos[mask, 1],
                                  c=[assign_colors[i]], s=3, alpha=0.6,
                                  label=f'sub{i}({mask.sum()})' if n_clusters <= 10 else '')
                ax3.set_title(f'Split Result: {n_clusters} sub-clusters')
                if n_clusters <= 10:
                    ax3.legend(fontsize=7, markerscale=3)
            else:
                ax3.scatter(cluster_pos[:, 0], cluster_pos[:, 1], c='gray', s=3, alpha=0.5)
                ax3.set_title(f'Wood Points XY ({len(cluster_pos)} pts)')

            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_aspect('equal')

            title = f'Cluster {cluster_idx} Skeleton'
            if n_sub_clusters is not None:
                title += f' → {n_sub_clusters} trees'
            fig.suptitle(title, fontsize=14)

            plt.tight_layout()
            path = os.path.join(viz_dir, f"{prefix}_cluster{cluster_idx}.png")
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            log.info(f"  [骨架可视化] 保存: {path}")
        except Exception as e:
            log.warning(f"  [骨架可视化] 失败: {e}")

    def _upsample_wood_cluster(self, cluster_pos, upsample_factor=2, k=3, random_seed=42):
        from sklearn.neighbors import NearestNeighbors
        n_points = len(cluster_pos)
        if n_points < 10 or upsample_factor <= 1:
            return cluster_pos

        np.random.seed(random_seed)

        nbrs = NearestNeighbors(n_neighbors=min(k + 1, n_points)).fit(cluster_pos)
        _, indices = nbrs.kneighbors(cluster_pos)

        new_points = []
        for i in range(n_points):
            for j in range(1, min(k + 1, n_points)):
                alpha = np.random.uniform(0.3, 0.7)
                interp = cluster_pos[i] + alpha * (cluster_pos[indices[i, j]] - cluster_pos[i])
                new_points.append(interp)

        max_new = int(n_points * (upsample_factor - 1))
        if max_new <= 0:
            return cluster_pos
        if len(new_points) > max_new:
            idx = np.random.choice(len(new_points), max_new, replace=False)
            new_points = [new_points[i] for i in idx]

        return np.vstack([cluster_pos, np.array(new_points)])

    def _extract_skeleton_components(self, cluster_pos, z_step=0.3, xy_eps=0.3, min_points_per_slice=3, debug=False):
        if len(cluster_pos) < 10:
            return [np.arange(len(cluster_pos))], cluster_pos, np.zeros(len(cluster_pos), dtype=int)

        z_min, z_max = cluster_pos[:, 2].min(), cluster_pos[:, 2].max()
        n_slices = max(1, int((z_max - z_min) / z_step) + 1)

        all_centers = []

        for s in range(n_slices):
            z_low = z_min + s * z_step
            z_high = z_low + z_step
            slice_mask = (cluster_pos[:, 2] >= z_low) & (cluster_pos[:, 2] < z_high)
            slice_points = cluster_pos[slice_mask]

            if len(slice_points) < min_points_per_slice:
                continue

            from sklearn.cluster import DBSCAN
            xy = slice_points[:, :2]
            clustering = DBSCAN(eps=xy_eps, min_samples=2).fit(xy)
            labels = clustering.labels_

            for label in set(labels):
                if label == -1:
                    continue
                mask = labels == label
                center = xy[mask].mean(axis=0)
                all_centers.append([center[0], center[1], slice_points[mask, 2].mean()])

        if len(all_centers) < 2:
            return [np.arange(len(cluster_pos))], cluster_pos, np.zeros(len(cluster_pos), dtype=int)

        all_centers = np.array(all_centers)

        from sklearn.cluster import DBSCAN
        center_clustering = DBSCAN(eps=xy_eps * 1.5, min_samples=1).fit(all_centers[:, :2])
        center_labels = center_clustering.labels_

        n_components = len(set(center_labels))
        components = []
        for label in range(n_components):
            mask = center_labels == label
            comp_centers = all_centers[mask]
            z_range = comp_centers[:, 2].max() - comp_centers[:, 2].min()
            if z_range > z_step * 0.5:
                components.append(np.where(mask)[0])

        if len(components) == 0:
            for label in range(n_components):
                mask = center_labels == label
                components.append(np.where(mask)[0])

        if debug:
            log.info(f"  骨架: {n_slices}层, {len(all_centers)}中心, DBSCAN→{n_components}簇, 过滤后{len(components)}分量")

        if len(components) == 1:
            return [np.arange(len(cluster_pos))], all_centers, center_labels

        comp_xy_centers = []
        for comp in components:
            comp_xy = all_centers[comp][:, :2].mean(axis=0)
            comp_xy_centers.append(comp_xy)
        comp_xy_centers = np.array(comp_xy_centers)

        from scipy.spatial.distance import cdist
        dists = cdist(cluster_pos[:, :2], comp_xy_centers)
        assignments = dists.argmin(axis=1)

        point_components = []
        for i in range(len(components)):
            mask = assignments == i
            point_components.append(np.where(mask)[0])

        return point_components, all_centers, center_labels

    def _cluster9_skeleton_based(self, semantic_logits, offset_logits, embed_logits=None):
        predicted_labels = torch.max(semantic_logits, 1)[1]
        batch = self.input.batch.to(self.device)
        pos = self.raw_pos.to(self.device)

        wood_mask = predicted_labels == 1
        leaf_mask = predicted_labels == 2
        nontree_mask = predicted_labels == 0

        wood_indices = torch.where(wood_mask)[0].to(self.device)
        leaf_indices = torch.where(leaf_mask)[0].to(self.device)

        if wood_mask.sum() == 0:
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        import os as _os
        _gt_offset_mode = _os.environ.get("GITS_CLUSTER7_GT_OFFSET", "0") == "1"
        _prefilt_h = _os.environ.get("GITS_CLUSTER7_HEIGHT_PREFILTER", "")
        _all_wood_indices = None

        if _prefilt_h:
            _h = float(_prefilt_h)
            _non_tree = predicted_labels == 0
            _ground_z = (torch.quantile(pos[_non_tree, 2], 0.02)
                         if _non_tree.sum() > 0 else pos[:, 2].min())
            _all_wood_indices = wood_indices.clone()
            _keep = (pos[wood_indices, 2] - _ground_z) < _h
            wood_indices = wood_indices[_keep]
            wood_mask = torch.zeros_like(wood_mask)
            wood_mask[wood_indices] = True
            log.info("[DIAG] wood 离地<%.1fm 过滤: 保留 %d 点 (地面z=%.2f)",
                     _h, len(wood_indices), float(_ground_z))
            if len(wood_indices) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        _low_leaf_h = float(_os.environ.get("GITS_CLUSTER7_LOW_LEAF_SEED_H", "0") or 0)
        low_leaf_seed_mask = None
        seed_mask = wood_mask
        seed_indices = wood_indices
        if _low_leaf_h > 0 and not _gt_offset_mode and leaf_mask.any():
            _ground = torch.empty(pos.shape[0], device=self.device)
            for _b in torch.unique(batch):
                _bm = batch == _b
                _nt = _bm & (predicted_labels == 0)
                _gz = torch.quantile(pos[_nt, 2], 0.02) if _nt.any() else pos[_bm, 2].min()
                _ground[_bm] = _gz
            low_leaf_seed_mask = leaf_mask & ((pos[:, 2] - _ground) < _low_leaf_h)
            seed_mask = wood_mask | low_leaf_seed_mask
            seed_indices = torch.where(seed_mask)[0].to(self.device)
            log.info("[LowLeafSeed][C9] h=%.1fm: wood=%d, low_leaf=%d, seed_total=%d",
                     _low_leaf_h, int(wood_mask.sum()), int(low_leaf_seed_mask.sum()), len(seed_indices))
            if int(low_leaf_seed_mask.sum()) == 0:
                low_leaf_seed_mask = None
                seed_mask = wood_mask
                seed_indices = wood_indices

        z_scale = self.opt.get("cluster7_z_scale", 2.0)
        cluster_radius = self.opt.cluster_radius_search
        min_cluster_size = self.opt.get("min_cluster_size", 30)
        small_cluster_min_size = self.opt.get("small_cluster_min_size", 5)
        small_cluster_compactness = self.opt.get("small_cluster_compactness", 0.3)
        small_cluster_min_z_range = self.opt.get("small_cluster_min_z_range", 0.2)
        debug_clustering = self.opt.get("debug_clustering", False)

        if self.opt.get("debug_dump_scene_data", False):
            try:
                import os
                import numpy as np
                _cdir = "cluster_data"
                if not os.path.exists(_cdir):
                    os.makedirs(_cdir)
                _dump_gt = getattr(self.input, 'original_instance_labels', None)
                if _dump_gt is None:
                    _dump_gt = getattr(self.input, 'instance_labels', None)
                _dump_tid = getattr(self.input, 'tree_id_mapping', None)
                if isinstance(_dump_tid, list) and len(_dump_tid) > 0:
                    _dump_tid = _dump_tid[0] if isinstance(_dump_tid[0], dict) else None
                _p = pos.cpu().numpy()
                _emb = embed_logits.cpu().numpy() if embed_logits is not None else None
                _sem = semantic_logits.softmax(dim=1).cpu().numpy() if semantic_logits is not None else None
                _off = offset_logits.cpu().numpy() if offset_logits is not None else None
                _gt = _dump_gt.cpu().numpy() if _dump_gt is not None else None
                np.savez(os.path.join(_cdir, "scene_data.npz"),
                         pos=_p, embed=_emb, semantic=_sem, offset=_off,
                         gt_labels=_gt, tree_id_mapping=np.array(str(_dump_tid)))
                log.info(f"[Cluster9][DUMP] 已保存整场景数据: {len(_p)}点 → cluster_data/scene_data.npz")
            except Exception as e:
                log.warning(f"[Cluster9][DUMP] 保存失败: {e}")

        wood_pos = pos[seed_mask]
        wood_offset = offset_logits[seed_mask]
        wood_batch = batch[seed_mask]

        if _gt_offset_mode:
            _inst = getattr(self.input, 'instance_labels', None)
            if _inst is None:
                log.warning("[DIAG] 无 instance_labels，退回预测偏移")
            else:
                _inst = _inst.to(self.device)
                _gt_off = torch.zeros_like(pos)
                _valid = _inst > 0
                _ids = torch.unique(_inst[_valid])
                _gt_center_mode = _os.environ.get("GITS_CLUSTER7_GT_OFFSET_MODE", "aabb")
                for _i in _ids:
                    _m = _inst == _i
                    _q = pos[_m]
                    if _gt_center_mode == "base":
                        _z = _q[:, 2]
                        _k = min(10, max(1, len(_z) - 1))
                        _minz = torch.topk(_z, _k, largest=False).values[-1]
                        _band = _q[_z <= _minz + 0.5]
                        _c = _band.mean(0) if len(_band) > 0 else _q[_z.argmin()]
                    else:
                        _c = 0.5 * (_q.max(0)[0] + _q.min(0)[0])
                    _gt_off[_m] = _c - _q
                log.info("[DIAG] GT offset 中心模式=%s", _gt_center_mode)
                _keep_gt = _inst[wood_indices] > 0
                if not bool(_keep_gt.all()):
                    wood_indices = wood_indices[_keep_gt]
                    wood_mask = torch.zeros_like(wood_mask)
                    wood_mask[wood_indices] = True
                    wood_pos = pos[wood_mask]
                    wood_batch = batch[wood_mask]
                wood_offset = _gt_off[wood_mask]
                log.info("[DIAG] 使用 GT offset: 实例数=%d, wood点=%d (剔除无实例wood点=%d)",
                         len(_ids), len(wood_indices), int((~_keep_gt).sum()))

        wood_offset_pos = wood_pos + wood_offset

        wood_offset_pos_scaled = wood_offset_pos.clone()
        wood_offset_pos_scaled[:, 2] = wood_offset_pos_scaled[:, 2] / z_scale

        wood_predicted_labels = torch.ones(seed_mask.sum(), dtype=predicted_labels.dtype, device=self.device)

        wood_clusters_raw = region_grow(
            wood_offset_pos_scaled,
            wood_predicted_labels,
            wood_batch,
            ignore_labels=torch.tensor([0], device=self.device),
            radius=cluster_radius,
            nsample=200,
            min_cluster_size=small_cluster_min_size
        )

        merge_threshold = self.branch_connect_threshold if hasattr(self, 'branch_connect_threshold') else 0.3
        wood_clusters_raw = self._merge_clusters_by_iou(wood_clusters_raw, threshold=merge_threshold)

        wood_clusters = []
        leaf_only_flags = []
        floating_clusters = []
        pre_filter_count = len(wood_clusters_raw)
        gt_instances = getattr(self.input, 'original_instance_labels', None)
        has_original = gt_instances is not None
        if gt_instances is None:
            gt_instances = getattr(self.input, 'instance_labels', None)
        tree_id_mapping = getattr(self.input, 'tree_id_mapping', None)
        if isinstance(tree_id_mapping, list) and len(tree_id_mapping) > 0:
            tree_id_mapping = tree_id_mapping[0] if isinstance(tree_id_mapping[0], dict) else None
        if has_original:
            tree_id_mapping = None
        for cluster in wood_clusters_raw:
            cluster = cluster.to(self.device)
            cluster_size = len(cluster)
            _is_leaf_only = False
            if low_leaf_seed_mask is not None:
                _gidx = seed_indices[cluster]
                _is_leaf_only = int(wood_mask[_gidx].sum()) == 0
                if _is_leaf_only:
                    _p = pos[_gidx].detach().cpu().numpy()
                    if len(_p) < 30 or float(_p[:, 2].max() - _p[:, 2].min()) < 1.5:
                        continue
                    if len(_p) >= 3:
                        from sklearn.decomposition import PCA as _PCA
                        _pca = _PCA(n_components=3).fit(_p)
                        _vr = float(_pca.explained_variance_ratio_[0])
                        _cos = float(np.clip(abs(np.dot(_pca.components_[0], np.array([0.0, 0.0, 1.0]))), 0.0, 1.0))
                        if not (_vr >= 0.5 and float(np.degrees(np.arccos(_cos))) <= 60):
                            continue
            gt_str = ""
            if gt_instances is not None:
                gt_ids = gt_instances[seed_indices[cluster]]
                unique_gt = torch.unique(gt_ids)
                gt_parts = []
                for uid in unique_gt[:5]:
                    cnt = (gt_ids == uid).sum().item()
                    if tree_id_mapping and uid.item() in tree_id_mapping:
                        orig_id = tree_id_mapping[uid.item()]
                        gt_parts.append(f"Tree{orig_id}({cnt})")
                    else:
                        gt_parts.append(f"#{uid.item()}({cnt})")
                if len(unique_gt) > 5:
                    gt_parts.append(f"...共{len(unique_gt)}个GT")
                gt_str = "GT=[" + ",".join(gt_parts) + "]"
            if _os.environ.get("GITS_CLUSTER7_DUMP_INITIAL", "0") == "1":
                log.info("[DIAG-INIT] cluster=%d点 %s", cluster_size, gt_str)
            if cluster_size >= min_cluster_size:
                global_indices = seed_indices[cluster]
                wood_clusters.append(global_indices)
                leaf_only_flags.append(_is_leaf_only)
            elif cluster_size >= small_cluster_min_size:
                cluster_offset_xy = wood_offset_pos[cluster][:, :2]
                center_xy = cluster_offset_xy.mean(dim=0)
                avg_xy_dist = (cluster_offset_xy - center_xy).norm(dim=1).mean().item()
                cluster_pos_raw = pos[seed_indices[cluster]]
                cluster_pos_z = cluster_pos_raw[:, 2]
                z_range = cluster_pos_z.max().item() - cluster_pos_z.min().item()

                if avg_xy_dist > small_cluster_compactness or z_range < small_cluster_min_z_range:
                    if debug_clustering:
                        log.info(f"  [噪声] {cluster_size}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m  {gt_str} → 过滤(不紧凑)")
                    continue

                lowest_z = cluster_pos_z.min().item()
                global_min_z = pos[:, 2].min().item()
                ground_threshold = global_min_z + 2.0
                is_near_ground = lowest_z < ground_threshold

                lowest_point_xy = cluster_pos_raw[cluster_pos_z.argmin()][:2]
                nearby_mask = torch.norm(pos[:, :2] - lowest_point_xy, dim=1) < 0.5
                nearby_z_mask = torch.abs(pos[:, 2] - lowest_z) < 0.3
                nearby_points = nearby_mask & nearby_z_mask
                nearby_wood = (predicted_labels[nearby_points] == 1).sum().item()
                nearby_nontree = (predicted_labels[nearby_points] == 0).sum().item()

                is_ground_bump = z_range < 2.5
                if is_ground_bump and gt_instances is not None:
                    gt_ids = gt_instances[seed_indices[cluster]]
                    zero_ratio = (gt_ids == 0).sum().item() / max(len(gt_ids), 1)
                    if zero_ratio > 0.5:
                        if debug_clustering:
                            log.info(f"  [地面凸包] {cluster_size}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m  {gt_str} → 过滤")
                        continue
                    is_ground_bump = False

                global_indices = seed_indices[cluster]
                if not is_near_ground and nearby_wood > nearby_nontree:
                    floating_clusters.append((cluster_size, global_indices, _is_leaf_only))
                    if debug_clustering:
                        log.info(f"  [悬浮] {cluster_size}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                                f"最低点Z={lowest_z:.2f}m, nearby_wood={nearby_wood}  {gt_str} → 待合并")
                else:
                    wood_clusters.append(global_indices)
                    leaf_only_flags.append(_is_leaf_only)
                    if debug_clustering:
                        log.info(f"  [小树] {cluster_size}点, avg_xy={avg_xy_dist:.3f}m, z_range={z_range:.3f}m, "
                                f"最低点Z={lowest_z:.2f}m, nearby_wood={nearby_wood}  {gt_str} → 保留")

        if len(floating_clusters) > 0 and len(wood_clusters) > 0:
            if debug_clustering:
                log.info(f"[悬空合并] 将{len(floating_clusters)}个悬浮聚类合并到最近聚类")
            large_centers = [pos[c, :2].mean(dim=0) for c in wood_clusters]
            large_centers = torch.stack(large_centers)
            for size, fc, _isl in floating_clusters:
                fc_center = pos[fc, :2].mean(dim=0)
                dists = torch.norm(large_centers - fc_center, dim=1)
                nearest_idx = dists.argmin().item()
                wood_clusters[nearest_idx] = torch.cat([wood_clusters[nearest_idx], fc])
                if debug_clustering:
                    log.info(f"  悬浮聚类({size}点) → 聚类{nearest_idx}")
            if debug_clustering:
                total_after = sum(len(c) for c in wood_clusters)
                log.info(f"[悬空合并] 合并后{len(wood_clusters)}个聚类, 共{total_after}点")

        if low_leaf_seed_mask is not None:
            log.info("[LowLeafSeed][C9] 保留聚类中纯 leaf 簇: %d / %d",
                     int(sum(leaf_only_flags)) if leaf_only_flags else 0, len(wood_clusters))

        _low_merge_dist = float(_os.environ.get("GITS_CLUSTER7_LOW_LEAF_MERGE_DIST", "0.6") or 0)
        _merge_space = _os.environ.get("GITS_CLUSTER7_LOW_LEAF_MERGE_SPACE", "orig")
        if low_leaf_seed_mask is not None and _low_merge_dist > 0 and len(wood_clusters) > 1:
            def _cluster_center_xy(c):
                if _merge_space == "shifted":
                    return (pos[c] + offset_logits[c])[:, :2].mean(dim=0)
                return pos[c, :2].mean(dim=0)
            _wood_refs = [(i, _cluster_center_xy(c)) for i, c in enumerate(wood_clusters) if not leaf_only_flags[i]]
            if _wood_refs:
                _ref_idx = [i for i, _ in _wood_refs]
                _ref_centers = torch.stack([p for _, p in _wood_refs])
                _merge_target = {}
                for i, c in enumerate(wood_clusters):
                    if not leaf_only_flags[i]:
                        continue
                    _cc = _cluster_center_xy(c)
                    _d = torch.norm(_ref_centers - _cc, dim=1)
                    _j = int(_d.argmin())
                    if float(_d[_j]) < _low_merge_dist:
                        _merge_target[i] = _ref_idx[_j]
                if _merge_target:
                    _keep_idx = [i for i in range(len(wood_clusters)) if i not in _merge_target]
                    _old_to_new = {old: new for new, old in enumerate(_keep_idx)}
                    _new_clusters = [wood_clusters[i] for i in _keep_idx]
                    _new_flags = [leaf_only_flags[i] for i in _keep_idx]
                    for src, tgt in _merge_target.items():
                        _new_clusters[_old_to_new[tgt]] = torch.cat(
                            [_new_clusters[_old_to_new[tgt]], wood_clusters[src]])
                    wood_clusters = _new_clusters
                    leaf_only_flags = _new_flags
                    log.info("[LowLeafSeed][C9] 近距离合并纯 leaf 簇: %d 个 (dist<%.1fm)",
                             len(_merge_target), _low_merge_dist)

        if debug_clustering:
            kept = len(wood_clusters)
            log.info(f"[紧凑过滤] region_grow:{pre_filter_count}聚类, 保留{kept}个")

        if len(wood_clusters) == 0:
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        enable_seed_split = self.opt.get("cluster7_enable_seed_split", False)
        enable_slice_split = self.opt.get("cluster7_enable_slice_split", False)

        if enable_seed_split and self.seed_mask_enabled:
            pre_split_count = len(wood_clusters)
            wood_clusters = self._split_by_seed_mask(
                wood_clusters, pos, self._offset_pos, self._backbone_features_for_seed,
                min_cluster_size=min_cluster_size,
                embed=embed_logits,
            )
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)
            if debug_clustering:
                post_split_count = len(wood_clusters)
                if post_split_count > pre_split_count:
                    log.info(f"[Cluster9] SeedSplit: {pre_split_count}→{post_split_count}聚类")
        elif enable_slice_split:
            pre_split_count = len(wood_clusters)
            gt_labels_slice = getattr(self.input, 'original_instance_labels', None)
            has_original = gt_labels_slice is not None
            if gt_labels_slice is None:
                gt_labels_slice = getattr(self.input, 'instance_labels', None)
            tree_id_mapping_slice = getattr(self.input, 'tree_id_mapping', None)
            if isinstance(tree_id_mapping_slice, list) and len(tree_id_mapping_slice) > 0:
                tree_id_mapping_slice = tree_id_mapping_slice[0] if isinstance(tree_id_mapping_slice[0], dict) else None
            if has_original:
                tree_id_mapping_slice = None
            original_pos_slice = getattr(self.input, 'original_pos', None)
            origin_id_slice = getattr(self.input, 'origin_id', None)
            wood_clusters = self._split_wood_clusters_by_slicing(
                wood_clusters, pos, offset_logits, embed_logits,
                min_cluster_size=min_cluster_size,
                gt_labels=gt_labels_slice,
                tree_id_mapping=tree_id_mapping_slice,
                predicted_labels=predicted_labels,
                original_pos=original_pos_slice,
                origin_id=origin_id_slice
            )
            if len(wood_clusters) == 0:
                return [], torch.tensor([], dtype=torch.uint8).to(self.device)
            if debug_clustering:
                log.info(f"[Cluster9] 切片分离完成: {pre_split_count}→{len(wood_clusters)}聚类")

        if len(wood_clusters) == 0:
            return [], torch.tensor([], dtype=torch.uint8).to(self.device)

        if (_os.environ.get("GITS_CLUSTER7_REFILL_WOOD", "0") == "1"
                and _all_wood_indices is not None and len(wood_clusters) > 0):
            _all_set = torch.zeros(len(pos), dtype=torch.bool, device=self.device)
            _all_set[_all_wood_indices] = True
            _excluded = torch.where(_all_set & ~wood_mask)[0]
            if len(_excluded) > 0:
                import numpy as _np
                from scipy.spatial import cKDTree
                _refill_space = _os.environ.get("GITS_CLUSTER7_REFILL_SPACE", "shifted")
                _ex_shift = (pos[_excluded] + offset_logits[_excluded]).clone()
                _ex_shift[:, 2] = _ex_shift[:, 2] / z_scale
                _ex_shift_np = _ex_shift.detach().cpu().numpy()
                _ex_orig_np = pos[_excluded].detach().cpu().numpy()
                _n_ex, _n_cl = len(_excluded), len(wood_clusters)
                _d_s = _np.full((_n_ex, _n_cl), _np.inf)
                _d_o = _np.full((_n_ex, _n_cl), _np.inf)
                for _ci, _cl in enumerate(wood_clusters):
                    _cp_s = (pos[_cl] + offset_logits[_cl]).clone()
                    _cp_s[:, 2] = _cp_s[:, 2] / z_scale
                    _d_s[:, _ci] = cKDTree(_cp_s.detach().cpu().numpy()).query(_ex_shift_np, k=1)[0]
                    if _refill_space in ("original", "mix"):
                        _cp_o = pos[_cl].detach().cpu().numpy()[:, :2]
                        _d_o[:, _ci] = cKDTree(_cp_o).query(_ex_orig_np[:, :2], k=1)[0]
                if _refill_space == "original":
                    _dists = _d_o
                elif _refill_space == "mix":
                    _dists = (_d_s / (_d_s.min(1, keepdims=True) + 1e-6)
                              + _d_o / (_d_o.min(1, keepdims=True) + 1e-6))
                else:
                    _dists = _d_s
                _assign = _dists.argmin(1)
                for _ci in range(len(wood_clusters)):
                    _m = _assign == _ci
                    if _m.any():
                        wood_clusters[_ci] = torch.cat(
                            [wood_clusters[_ci], _excluded[torch.from_numpy(_m).to(self.device)]])
                log.info("[DIAG] 回填被过滤 wood 点: %d 点 -> %d 个簇",
                         len(_excluded), len(wood_clusters))
                wood_indices = _all_wood_indices
                wood_mask = torch.zeros_like(wood_mask)
                wood_mask[wood_indices] = True
                wood_pos = pos[wood_mask]
                wood_offset = offset_logits[wood_mask]
                wood_batch = batch[wood_mask]
                wood_offset_pos = wood_pos + wood_offset
                if low_leaf_seed_mask is not None:
                    seed_mask = wood_mask | low_leaf_seed_mask
                    seed_indices = torch.where(seed_mask)[0].to(self.device)
                else:
                    seed_mask = wood_mask
                    seed_indices = wood_indices

        _sl = getattr(self, '_current_scale_logits', None)
        if _os.environ.get("GITS_CLUSTER7_DUMP_SCALE", "0") == "1" and _sl is not None:
            for _ci, _cl in enumerate(wood_clusters):
                _s = float(torch.exp(_sl[_cl]).mean())
                _zb = float(pos[_cl][:, 2].min())
                log.info("[DIAG-SCALE] cluster%d: n=%d, mean_scale=%.2f, H_est(2x)=%.1f, zbase=%.2f",
                         _ci, len(_cl), _s, 2.0 * _s, _zb)

        _cluster_heights = None
        if _sl is not None:
            _cluster_heights = []
            for _cl in wood_clusters:
                _s = float(torch.exp(_sl[_cl]).mean())
                _cluster_heights.append((float(pos[_cl][:, 2].min()), 2.0 * _s))

        skip_leaf_assignment = self.opt.get("cluster9_skip_leaf_assignment", False)
        if skip_leaf_assignment:
            if debug_clustering:
                log.info(f"[Cluster9] 跳过leaf分配，仅返回 {len(wood_clusters)} 个wood聚类")
            all_clusters = wood_clusters
        elif leaf_mask.sum() > 0:
            if low_leaf_seed_mask is not None:
                assign_leaf_mask = leaf_mask & ~low_leaf_seed_mask
                assign_leaf_indices = torch.where(assign_leaf_mask)[0].to(self.device)
            else:
                assign_leaf_mask = leaf_mask
                assign_leaf_indices = leaf_indices
            leaf_pos = pos[assign_leaf_mask]
            leaf_offset = offset_logits[assign_leaf_mask]
            leaf_offset_pos = leaf_pos + leaf_offset
            leaf_batch = batch[assign_leaf_mask]
            unique_batches = torch.unique(batch)

            all_clusters = []
            for b in unique_batches:
                batch_leaf_mask = leaf_batch == b
                batch_leaf_indices = assign_leaf_indices[batch_leaf_mask]
                batch_leaf_offset_pos = leaf_offset_pos[batch_leaf_mask]
                batch_leaf_batch_local = leaf_batch[batch_leaf_mask]

                if batch_leaf_indices.shape[0] == 0:
                    continue

                batch_wood_global_indices = seed_indices[wood_batch == b]
                if batch_wood_global_indices.shape[0] == 0:
                    continue

                batch_wood_offset_pos_local = wood_offset_pos[wood_batch == b]
                batch_wood_batch_local = wood_batch[wood_batch == b]

                global_to_local = {}
                for local_idx, global_idx in enumerate(batch_wood_global_indices.tolist()):
                    global_to_local[global_idx] = local_idx

                batch_wood_clusters_local = []
                batch_cluster_heights = []
                for _ci, cluster in enumerate(wood_clusters):
                    cluster_batch = batch[cluster]
                    if (cluster_batch == b).any():
                        batch_cluster_global = cluster[cluster_batch == b]
                        local_indices = []
                        for global_idx in batch_cluster_global.tolist():
                            if global_idx in global_to_local:
                                local_indices.append(global_to_local[global_idx])
                        if len(local_indices) > 0:
                            batch_wood_clusters_local.append(
                                torch.tensor(local_indices, dtype=torch.long, device=self.device)
                            )
                            if _cluster_heights is not None:
                                batch_cluster_heights.append(_cluster_heights[_ci])

                _keep = [i for i, c in enumerate(batch_wood_clusters_local) if c.shape[0] >= 5]
                batch_wood_clusters_local = [batch_wood_clusters_local[i] for i in _keep]
                batch_cluster_heights = (
                    [batch_cluster_heights[i] for i in _keep]
                    if _cluster_heights is not None else None
                )
                if len(batch_wood_clusters_local) == 0:
                    continue

                leaf_embed_src = self.embed_leaf_logits if self.use_dual_embed_head else embed_logits
                leaf_embed_batch = leaf_embed_src[batch_leaf_indices] if leaf_embed_src is not None else None
                wood_embed_batch = leaf_embed_src[batch_wood_global_indices] if leaf_embed_src is not None else None
                leaf_pos_global = pos[assign_leaf_mask] if low_leaf_seed_mask is not None else pos[leaf_mask]
                gt_assign = getattr(self.input, 'original_instance_labels', None)
                if gt_assign is None:
                    gt_assign = getattr(self.input, 'instance_labels', None)

                use_region_growing = self.opt.get("leaf_assign_region_grow", False)

                if use_region_growing:
                    merged_clusters = self._assign_leaf_by_region_growing(
                        batch_wood_clusters_local,
                        batch_leaf_offset_pos,
                        batch_leaf_batch_local,
                        batch_leaf_indices,
                        batch_wood_offset_pos_local,
                        batch_wood_global_indices,
                        batch_wood_batch_local,
                        z_scale=z_scale,
                        leaf_embed=leaf_embed_batch,
                        wood_embed=wood_embed_batch,
                        leaf_pos=leaf_pos_global[batch_leaf_mask],
                        leaf_gt=gt_assign[batch_leaf_indices] if gt_assign is not None else None,
                        wood_pos=pos[batch_wood_global_indices],
                        debug_tag="cluster9_region",
                    )
                else:
                    _bone_lists = [self._lookup_leaf_bones(batch_wood_global_indices[_c])
                                   for _c in batch_wood_clusters_local]
                    if hasattr(self, '_leaf_bone_map') and self.opt.get("debug_clustering", False):
                        _bone_hits = sum(1 for _b in _bone_lists if _b)
                        log.info(f"[LeafAssign骨架] wood聚类{len(batch_wood_clusters_local)}个, "
                                 f"rep骨架注册{len(self._leaf_bone_map)}个, 内容命中{_bone_hits}个")
                    merged_clusters = self._assign_leaf_to_wood(
                        batch_wood_clusters_local,
                        batch_leaf_offset_pos,
                        batch_leaf_batch_local,
                        batch_leaf_indices,
                        batch_wood_offset_pos_local,
                        batch_wood_global_indices,
                        batch_wood_batch_local,
                        z_scale=z_scale,
                        leaf_embed=leaf_embed_batch,
                        wood_embed=wood_embed_batch,
                        leaf_pos=leaf_pos_global[batch_leaf_mask],
                        leaf_gt=gt_assign[batch_leaf_indices] if gt_assign is not None else None,
                        wood_pos=pos[batch_wood_global_indices],
                        gt_labels_full=gt_assign if gt_assign is not None else None,
                        cluster_bones=_bone_lists if hasattr(self, '_leaf_bone_map') else None,
                        cluster_heights=batch_cluster_heights,
                        debug_tag="cluster9",
                    )
                all_clusters.extend(merged_clusters)

            if len(all_clusters) == 0:
                all_clusters = wood_clusters
        else:
            all_clusters = wood_clusters

        if len(all_clusters) > 1:
            final_merge_threshold = self.opt.get("final_merge_threshold", 0.25)
            all_clusters = self._merge_clusters_by_iou(all_clusters, threshold=final_merge_threshold)

        if nontree_mask.sum() > 0:
            nontree_indices = torch.where(nontree_mask)[0].to(self.device)
            all_clusters.insert(0, nontree_indices)

        all_clusters = [c.clone().detach().to(self.device) for c in all_clusters]
        cluster_type = torch.full((len(all_clusters),), 9, dtype=torch.uint8).to(self.device)

        if _os.environ.get("GITS_CLUSTER7_DUMP_FINAL", "0") == "1":
            _gtf = getattr(self.input, 'original_instance_labels', None)
            if _gtf is None:
                _gtf = getattr(self.input, 'instance_labels', None)
            if _gtf is not None:
                _gtf = _gtf.to(self.device)
                for _ci, _cl in enumerate(all_clusters):
                    _g = _gtf[_cl]
                    _u, _c = torch.unique(_g, return_counts=True)
                    _pairs = sorted(zip(_c.tolist(), _u.tolist()), reverse=True)[:6]
                    _s = ",".join(f"#{int(t)}:{int(n)}" for n, t in _pairs)
                    log.info("[DIAG-FINAL] cluster%d: %d点 GT=[%s]", _ci, len(_cl), _s)

        log.info(f"[Cluster9] 最终聚类数: {len(all_clusters)}")
        return all_clusters, cluster_type

    def _compute_score(self, epoch, all_clusters, backbone_features, semantic_logits):
        mask_scores = None
        if self._scorer_type:
            x = []
            coords = []
            batch = []
            pos = []
            for i, cluster in enumerate(all_clusters):
                x.append(backbone_features[cluster])
                coords.append(self.input.coords[cluster])
                batch.append(i * torch.ones(cluster.shape[0]))
                pos.append(self.input.pos[cluster])

            batch_cluster = Data(x=torch.cat(x), coords=torch.cat(coords), batch=torch.cat(batch),)

            original_batch = batch_cluster.batch.clone()
            original_coords = batch_cluster.coords.float().clone()
            original_num_points = batch_cluster.coords.shape[0]

            if self._voxelizer:
                batch_cluster.pos = torch.cat(pos)
                batch_cluster = batch_cluster.to(self.device)
                batch_cluster = self._voxelizer(batch_cluster)

            batch_cluster = batch_cluster.to("cpu")
            if self._scorer_type == "MLP":
                score_backbone_out = self.ScorerMLP(batch_cluster.x.to(self.device))
                cluster_feats = scatter(
                    score_backbone_out, batch_cluster.batch.long().to(self.device), dim=0, reduce="max"
                )
            elif self._scorer_type == "encoder":
                score_backbone_out = self.ScorerEncoder(batch_cluster)
                cluster_feats = score_backbone_out.x
            else:
                score_backbone_out = self.ScorerUnet(batch_cluster)

                output_num_points = score_backbone_out.x.shape[0]
                need_interpolate = output_num_points != original_num_points

                if need_interpolate:
                    output_pos = score_backbone_out.pos.float().to(self.device)
                    input_pos = original_coords.to(self.device)

                    score_features = knn_interpolate(
                        score_backbone_out.x, output_pos, input_pos, k=3
                    )
                    log.debug("[DEBUG] 特征KNN插值: %d -> %d 点", output_num_points, original_num_points)

                    if self.mask_supervise:
                        raw_mask_scores = self.MaskScore(score_backbone_out.x)
                        mask_scores = knn_interpolate(raw_mask_scores, output_pos, input_pos, k=3)

                        mask_filter_epoch = self.use_mask_filter_score_feature_start_epoch
                        if self.use_mask_filter_score_feature and (mask_filter_epoch is not None and epoch > mask_filter_epoch):
                            mask_index_select = torch.ones_like(mask_scores)
                            mask_index_select[torch.sigmoid(mask_scores) < self.mask_filter_score_feature_thre] = 0.
                            score_features = score_features * mask_index_select
                else:
                    score_features = score_backbone_out.x
                    if self.mask_supervise:
                        mask_scores = self.MaskScore(score_backbone_out.x)

                        mask_filter_epoch = self.use_mask_filter_score_feature_start_epoch
                        if self.use_mask_filter_score_feature and (mask_filter_epoch is not None and epoch > mask_filter_epoch):
                            mask_index_select = torch.ones_like(mask_scores)
                            mask_index_select[torch.sigmoid(mask_scores) < self.mask_filter_score_feature_thre] = 0.
                            score_features = score_features * mask_index_select

                cluster_feats = scatter(
                    score_features, original_batch.long().to(self.device), dim=0, reduce="max"
                )

            if self.score_memory is not None and cluster_feats.shape[0] > 0:
                cluster_feats = self.score_memory(cluster_feats)

            cluster_scores = self.ScorerHead(cluster_feats).squeeze(-1)

        else:
            with torch.no_grad():
                cluster_semantic = []
                batch = []
                for i, cluster in enumerate(all_clusters):
                    cluster_semantic.append(semantic_logits[cluster, :])
                    batch.append(i * torch.ones(cluster.shape[0]))
                cluster_semantic = torch.cat(cluster_semantic)
                batch = torch.cat(batch)
                cluster_semantic = scatter(cluster_semantic, batch.long().to(self.device), dim=0, reduce="mean")
                cluster_scores = torch.max(torch.exp(cluster_semantic), 1)[0]

        return cluster_scores, mask_scores

    def _compute_score_batch(self, epoch, all_clusters, cluster_type, backbone_features, semantic_logits):
        mask_scores = None
        cluster_scores = torch.zeros(len(all_clusters), dtype=backbone_features.dtype, device=self.device)
        cluster_type_unique = torch.unique(cluster_type)

        for type_i in cluster_type_unique:
            type_mask_l = cluster_type == type_i
            type_mask_l = torch.where(type_mask_l)[0]

            if self._scorer_type:
                x = []
                coords = []
                batch = []
                pos = []
                for i, mask_i in enumerate(type_mask_l):
                    cluster = all_clusters[mask_i]
                    x.append(backbone_features[cluster])
                    coords.append(self.input.coords[cluster])
                    batch.append(i * torch.ones(cluster.shape[0]))
                    pos.append(self.input.pos[cluster])

                batch_cluster = Data(x=torch.cat(x), coords=torch.cat(coords), batch=torch.cat(batch),)

                original_batch = batch_cluster.batch.clone()
                original_coords = batch_cluster.coords.float().clone()
                original_num_points = batch_cluster.coords.shape[0]

                if self._voxelizer:
                    batch_cluster.pos = torch.cat(pos)
                    batch_cluster = batch_cluster.to(self.device)
                    batch_cluster = self._voxelizer(batch_cluster)

                batch_cluster = batch_cluster.to("cpu")
                if self._scorer_type == "MLP":
                    score_backbone_out = self.ScorerMLP(batch_cluster.x.to(self.device))
                    cluster_feats = scatter(
                        score_backbone_out, batch_cluster.batch.long().to(self.device), dim=0, reduce="max"
                    )
                elif self._scorer_type == "encoder":
                    score_backbone_out = self.ScorerEncoder(batch_cluster)
                    cluster_feats = score_backbone_out.x
                else:
                    score_backbone_out = self.ScorerUnet(batch_cluster)

                    output_num_points = score_backbone_out.x.shape[0]
                    need_interpolate = output_num_points != original_num_points

                    if need_interpolate:
                        output_pos = score_backbone_out.pos.float().to(self.device)
                        input_pos = original_coords.to(self.device)

                        score_features = knn_interpolate(
                            score_backbone_out.x, output_pos, input_pos, k=3
                        )

                        if self.mask_supervise:
                            raw_mask_scores = self.MaskScore(score_backbone_out.x)
                            mask_scores = knn_interpolate(raw_mask_scores, output_pos, input_pos, k=3)

                            mask_filter_epoch = self.use_mask_filter_score_feature_start_epoch
                            if self.use_mask_filter_score_feature and (mask_filter_epoch is not None and epoch > mask_filter_epoch):
                                mask_index_select = torch.ones_like(mask_scores)
                                mask_index_select[torch.sigmoid(mask_scores) < self.mask_filter_score_feature_thre] = 0.
                                score_features = score_features * mask_index_select
                    else:
                        score_features = score_backbone_out.x
                        if self.mask_supervise:
                            raw_mask_scores = self.MaskScore(score_backbone_out.x)
                            mask_scores = raw_mask_scores

                            mask_filter_epoch = self.use_mask_filter_score_feature_start_epoch
                            if self.use_mask_filter_score_feature and (mask_filter_epoch is not None and epoch > mask_filter_epoch):
                                mask_index_select = torch.ones_like(mask_scores)
                                mask_index_select[torch.sigmoid(mask_scores) < self.mask_filter_score_feature_thre] = 0.
                                score_features = score_features * mask_index_select

                    cluster_feats = scatter(
                        score_features, original_batch.long().to(self.device), dim=0, reduce="max"
                    )

                cluster_scores[type_mask_l] = self.ScorerHead(cluster_feats).squeeze(-1)

            else:
                with torch.no_grad():
                    cluster_semantic = []
                    batch = []
                    for i, cluster in enumerate(all_clusters):
                        cluster_semantic.append(semantic_logits[cluster, :])
                        batch.append(i * torch.ones(cluster.shape[0]))
                    cluster_semantic = torch.cat(cluster_semantic)
                    batch = torch.cat(batch)
                    cluster_semantic = scatter(cluster_semantic, batch.long().to(self.device), dim=0, reduce="mean")
                    cluster_scores = torch.max(torch.exp(cluster_semantic), 1)[0]

        return cluster_scores, mask_scores

    def _compute_real_score(self, epoch, all_clusters, cluster_type, backbone_features, semantic_logits):
        mask_scores = None
        cluster_scores = torch.zeros(len(all_clusters))

        if self.input.num_instances > 0:
            ious = instance_ious(
                all_clusters,
                None,
                self.input.instance_labels.to(self.device),
                self.input.batch.to(self.device),
                None,
                cal_iou_based_on_mask=False
            )
            ious = ious.max(1)[0]

            min_iou_threshold = 0
            max_iou_threshold = 1
            lower_mask = ious < min_iou_threshold
            higher_mask = ious > max_iou_threshold
            middle_mask = torch.logical_and(torch.logical_not(lower_mask), torch.logical_not(higher_mask))
            assert torch.sum(lower_mask + higher_mask + middle_mask) == ious.shape[0]

            cluster_scores = torch.zeros_like(ious)
            iou_middle = ious[middle_mask]
            cluster_scores[higher_mask] = 1
            cluster_scores[middle_mask] = (iou_middle - min_iou_threshold) / (max_iou_threshold - min_iou_threshold)

        return cluster_scores, mask_scores

    @staticmethod
    def _dice_loss(pred_logits, target, smooth=1e-6, class_weights=None):
        num_classes = pred_logits.shape[1]
        valid = target != IGNORE_LABEL
        if int(valid.sum()) == 0:
            return torch.zeros((), device=pred_logits.device, dtype=pred_logits.dtype)
        pred = F.softmax(pred_logits, dim=1)[valid]
        target_onehot = F.one_hot(target[valid], num_classes=num_classes).float()
        intersection = (pred * target_onehot).sum(dim=0)
        union = pred.sum(dim=0) + target_onehot.sum(dim=0)
        dice = (2.0 * intersection + smooth) / (union + smooth)
        if class_weights is not None:
            w = torch.as_tensor(list(class_weights), dtype=dice.dtype, device=dice.device)
            w = w / w.sum().clamp(min=1e-8)
            return 1 - (dice * w).sum()
        return 1 - dice.mean()

    @staticmethod
    def _lovasz_softmax_loss(pred_logits, target):
        num_classes = pred_logits.shape[1]
        valid = target != IGNORE_LABEL
        if int(valid.sum()) == 0:
            return torch.zeros((), device=pred_logits.device, dtype=pred_logits.dtype)

        probs = F.softmax(pred_logits[valid], dim=1)
        tgt = target[valid]
        losses = []
        for c in range(num_classes):
            fg = (tgt == c).to(probs.dtype)
            if float(fg.sum()) == 0.0:
                continue
            p_c = probs[:, c]
            perm = torch.argsort(p_c, descending=True)
            fg_s = fg[perm]
            gts = fg_s.sum()
            inter = gts - fg_s.cumsum(0)
            union = gts + (1.0 - fg_s).cumsum(0)
            jac = 1.0 - inter / union.clamp(min=1e-6)
            if jac.numel() > 1:
                jac[1:] = jac[1:] - jac[:-1]
            losses.append((jac * (1.0 - p_c[perm])).sum())

        if not losses:
            return torch.zeros((), device=pred_logits.device, dtype=pred_logits.dtype)
        return torch.stack(losses).mean()

    def _smooth_offset_knn(self, offset, pos, k=8):
        from torch_geometric.nn import knn_graph
        N = pos.shape[0]
        batch = pos.new_zeros(N, dtype=torch.long)
        edge_index = knn_graph(pos[:, :3], k=k, batch=batch, loop=True)
        src, dst = edge_index
        smoothed = scatter(offset[dst], src, dim=0, reduce="mean")
        return smoothed

    def _offset_losses_for(self, pred_offsets, gt_offsets, mask):
        if self.offset_absolute_loss and not self.normalize_offset:
            inst_labels = None
            inst_scale = None
            if hasattr(self.input, 'instance_labels') and self.input.instance_labels is not None:
                inst_labels = self.input.instance_labels[mask]
                b_m = getattr(self.input, 'batch', None)
                if b_m is not None:
                    inst_labels = self._globalize_instance_labels(inst_labels, b_m[mask])
            if hasattr(self.input, 'instance_scale') and self.input.instance_scale is not None:
                inst_scale = self.input.instance_scale[mask]
            return offset_loss_absolute(
                pred_offsets, gt_offsets,
                instance_labels=inst_labels,
                instance_scale=inst_scale,
                dir_min_norm=self.opt.get("offset_dir_min_norm", 1.0),
                scale_weight_mode=self.opt.get("offset_scale_weight_mode", "inverse_scale"),
                instance_balanced=self.opt.get("offset_instance_balanced", True),
                instance_rarity_boost=self.opt.get("offset_instance_rarity_boost", 0.0),
            )
        offset_kwargs = dict(
            dir_min_norm=self.opt.get("offset_dir_min_norm", 0.1),
            norm_mode=self.opt.get("offset_norm_mode", "l1"),
            smooth_beta=self.opt.get("offset_smooth_beta", 0.15),
        )
        return offset_loss(pred_offsets, gt_offsets, torch.sum(mask), **offset_kwargs)

    def _globalize_instance_labels(self, inst, batch_idx):
        if inst is None or batch_idx is None:
            return inst
        if batch_idx.numel() != inst.numel() or inst.numel() == 0:
            return inst
        max_inst = int(inst.max().item()) + 1
        if max_inst <= 1:
            return inst
        return inst + (inst > 0).long() * batch_idx.to(inst.device).long() * max_inst

    def _instance_rarity_point_weight(self, target, beta):
        if beta is None or float(beta) <= 0.0:
            return None
        inst = getattr(self.input, "instance_labels", None)
        if inst is None or inst.numel() != target.numel():
            return None
        inst = inst.to(target.device).long()
        b = getattr(self.input, "batch", None)
        if b is not None:
            inst = self._globalize_instance_labels(inst, b.to(inst.device))
        valid = (inst > 0) & (target != IGNORE_LABEL)
        if not bool(valid.any()):
            return None

        n_k = torch.zeros(int(inst.max().item()) + 1, device=inst.device,
                          dtype=torch.float32)
        n_k.scatter_add_(0, inst[valid],
                         torch.ones(int(valid.sum().item()), device=inst.device))
        ids = torch.unique(inst[valid])
        n_ref = n_k[ids].median().clamp(min=1.0)
        w_k = (n_ref / n_k.clamp(min=1.0)).pow(float(beta)).clamp(0.5, 4.0)
        pt_w = torch.ones_like(target, dtype=torch.float32)
        inst_w = w_k[inst[valid]]
        pt_w[valid] = inst_w / inst_w.mean().clamp(min=1e-6)
        return pt_w

    def _compute_loss(self, epoch):
        log.debug("[DEBUG] _compute_loss 开始, epoch=%d", epoch)
        self.loss = 0
        self.wood_leaf_loss = torch.zeros(1, device=self.device)
        semantic_target = (self.labels.y).to(torch.int64)
        weights = None
        if hasattr(self.opt, 'semantic_weight') and self.opt.semantic_weight is not None:
            weights = torch.tensor(self.opt.semantic_weight, device=self.device, dtype=torch.float32)

        inst_pt_w = self._instance_rarity_point_weight(
            semantic_target, self.opt.get("small_inst_sem_weight", 0.0))

        loss_type = self.opt.loss_weights.get('semantic_loss_type', 'focal_dice')
        if loss_type == 'ce_lovasz':
            if inst_pt_w is None:
                ce_loss_val = F.cross_entropy(
                    self.output.semantic_logits_raw, semantic_target,
                    weight=weights, ignore_index=IGNORE_LABEL,
                )
            else:
                ce_pt = F.cross_entropy(
                    self.output.semantic_logits_raw, semantic_target,
                    weight=weights, ignore_index=IGNORE_LABEL, reduction='none',
                )
                valid_ce = semantic_target != IGNORE_LABEL
                w_ce = inst_pt_w[valid_ce]
                ce_loss_val = (ce_pt[valid_ce] * w_ce).sum() / w_ce.sum().clamp(min=1e-6)
            lovasz_loss_val = self._lovasz_softmax_loss(
                self.output.semantic_logits_raw, semantic_target,
            )
            self.semantic_loss = 0.5 * ce_loss_val + 0.5 * lovasz_loss_val
            self.semantic_ce_loss = ce_loss_val.detach()
            self.semantic_lovasz_loss = lovasz_loss_val.detach()
        else:
            if weights is not None:
                focal_loss_fn = FocalLoss(gamma=2.0, alphas=weights, size_average=True, normalized=False)
            else:
                focal_loss_fn = FocalLoss(gamma=2.0, size_average=True, normalized=False)
            focal_loss_val = focal_loss_fn(self.output.semantic_logits_raw, semantic_target)
            dice_loss_val = self._dice_loss(
                self.output.semantic_logits_raw, semantic_target,
                class_weights=self.opt.loss_weights.get('dice_class_weights', None),
            )
            self.semantic_loss = 0.5 * focal_loss_val + 0.5 * dice_loss_val
        if torch.isnan(self.semantic_loss):
            log.warning("[DEBUG] semantic_loss 为 NaN，替换为 0，epoch=%d", epoch)
            self.semantic_loss = torch.zeros_like(self.semantic_loss)
        self.loss = self.opt.loss_weights.semantic * self.semantic_loss
        log.debug("[DEBUG] 语义损失计算完成, epoch=%d", epoch)

        tree_mask = (self.labels.y == 1) | (self.labels.y == 2)
        tree_mask = tree_mask.to(self.device)

        self.input.instance_mask = self.input.instance_mask.to(self.device)
        self.input.vote_label = self.input.vote_label.to(self.device)
        self.input.instance_labels = self.input.instance_labels.to(self.device)
        self.input.batch = self.input.batch.to(self.device)

        _wl_logits = getattr(self.output, 'wood_leaf_logits', None)
        if self.use_wood_leaf and _wl_logits is not None and tree_mask.sum() > 0:
            wood_leaf_labels = (self.labels.y[tree_mask] - 1).long()
            self.wood_leaf_loss = torch.nn.functional.nll_loss(
                _wl_logits[tree_mask],
                wood_leaf_labels,
                ignore_index=IGNORE_LABEL
            )
            if torch.isnan(self.wood_leaf_loss):
                log.warning("[DEBUG] wood_leaf_loss 为 NaN，替换为 0，epoch=%d", epoch)
                self.wood_leaf_loss = torch.zeros_like(self.wood_leaf_loss)
            self.loss += self.opt.loss_weights.get('wood_leaf_loss', 1.0) * self.wood_leaf_loss
            log.debug("[DEBUG] WoodLeaf损失计算完成, wood_leaf_loss=%.6f, epoch=%d",
                      self.wood_leaf_loss.item() if torch.is_tensor(self.wood_leaf_loss) else self.wood_leaf_loss, epoch)

        tree_instance_mask = tree_mask & self.input.instance_mask
        if tree_instance_mask.sum() > 0:
            offset_for_loss = self.output.offset_logits[tree_instance_mask]

            stage = getattr(self, '_stage', 'TRAIN')
            log.debug("[OFFSET_%s] epoch=%d, 树实例点数=%d",
                     stage, epoch, tree_instance_mask.sum().item())

            offset_losses = self._offset_losses_for(
                offset_for_loss,
                self.input.vote_label[tree_instance_mask],
                tree_instance_mask,
            )
            for loss_name, loss in offset_losses.items():
                setattr(self, loss_name, loss)
                loss_weight = self.opt.loss_weights.get(loss_name, 0.0)
                self.loss += loss_weight * loss
                log.debug("[OFFSET_%s] %s=%.4f (w=%.2f)", stage, loss_name, loss.item(), loss_weight)
            log.debug("[DEBUG] 偏移损失计算完成, epoch=%d", epoch)

            wood_offset_weight = self.opt.get("wood_offset_weight", 1.0)
            if wood_offset_weight > 1.0:
                wood_point_mask = (self.labels.y == 1) & tree_instance_mask
                if wood_point_mask.sum() > 0:
                    wood_offset_for_loss = self.output.offset_logits[wood_point_mask]

                    wood_losses = self._offset_losses_for(
                        wood_offset_for_loss,
                        self.input.vote_label[wood_point_mask],
                        wood_point_mask,
                    )
                    extra_weight = wood_offset_weight - 1.0
                    for loss_name in ['offset_norm_loss', 'offset_dir_loss']:
                        if loss_name in wood_losses:
                            extra_loss = extra_weight * self.opt.loss_weights[loss_name] * wood_losses[loss_name]
                            self.loss += extra_loss
                            log.debug("[WOOD_OFFSET] %s 额外损失=%.4f (权重x%.1f)", loss_name, extra_loss.item(), wood_offset_weight)

            self.wood_offset_norm_loss = torch.zeros(1, device=self.device)
            self.wood_offset_dir_loss = torch.zeros(1, device=self.device)
            self.leaf_offset_norm_loss = torch.zeros(1, device=self.device)
            self.leaf_offset_dir_loss = torch.zeros(1, device=self.device)
            if self.opt.get("monitor_dual_offset_loss", True):
                wood_mask = (self.labels.y == 1) & tree_instance_mask
                leaf_mask = (self.labels.y == 2) & tree_instance_mask

                if wood_mask.sum() > 0:
                    wood_losses = self._offset_losses_for(
                        self.output.offset_logits[wood_mask],
                        self.input.vote_label[wood_mask],
                        wood_mask,
                    )
                    self.wood_offset_norm_loss = wood_losses['offset_norm_loss']
                    self.wood_offset_dir_loss = wood_losses['offset_dir_loss']

                if leaf_mask.sum() > 0:
                    leaf_losses = self._offset_losses_for(
                        self.output.offset_logits[leaf_mask],
                        self.input.vote_label[leaf_mask],
                        leaf_mask,
                    )
                    self.leaf_offset_norm_loss = leaf_losses['offset_norm_loss']
                    self.leaf_offset_dir_loss = leaf_losses['offset_dir_loss']
        else:
            self.offset_norm_loss = torch.zeros(1, device=self.device)
            self.offset_dir_loss = torch.zeros(1, device=self.device)
            self.offset_len_loss = torch.zeros(1, device=self.device)
            self.offset_magnitude_loss = torch.zeros(1, device=self.device)
            self.wood_offset_norm_loss = torch.zeros(1, device=self.device)
            self.wood_offset_dir_loss = torch.zeros(1, device=self.device)
            self.leaf_offset_norm_loss = torch.zeros(1, device=self.device)
            self.leaf_offset_dir_loss = torch.zeros(1, device=self.device)

        self.scale_loss = torch.zeros(1, device=self.device)
        if self.normalize_offset and hasattr(self.output, 'scale_logits') and self.output.scale_logits is not None:
            if tree_instance_mask.sum() > 0 and hasattr(self.input, 'instance_scale'):
                gt_scale = self.input.instance_scale[tree_instance_mask].to(self.device)
                pred_log_scale = self.output.scale_logits[tree_instance_mask]

                gt_log_scale = torch.log(gt_scale + 1e-6)

                scale_loss = torch.abs(pred_log_scale - gt_log_scale).mean()

                scale_center_reg = torch.abs(pred_log_scale).mean()

                scale_reg_weight = self.opt.loss_weights.get('scale_reg_weight', 0.05)
                scale_loss = scale_loss + scale_reg_weight * scale_center_reg

                if torch.isnan(scale_loss):
                    scale_loss = torch.zeros(1, device=self.device)[0]

                self.scale_loss = scale_loss
                self.loss += self.opt.loss_weights.get('scale_loss', 0.1) * self.scale_loss

        if tree_instance_mask.sum() > 0:
            embed_for_loss = self.output.embed_logits[tree_instance_mask]

            if self.opt.get("normalize_embedding", False):
                embed_for_loss = torch.nn.functional.normalize(embed_for_loss, p=2, dim=1)

            embed_for_loss_norm = torch.nn.functional.normalize(embed_for_loss, p=2, dim=1)
            embed_dim = embed_for_loss.shape[1] if len(embed_for_loss.shape) > 1 else 32
            discriminative_losses = discriminative_loss(
                embed_for_loss_norm,
                self.input.instance_labels[tree_instance_mask],
                self.input.batch[tree_instance_mask],
                feature_dim=embed_dim,
                delta_v=self.opt.get("discriminative_delta_v", 0.3),
                delta_d=self.opt.get("discriminative_delta_d", 1.5),
                param_var=self.opt.get("discriminative_param_var", 1.0),
                param_dist=self.opt.get("discriminative_param_dist", 2.0),
                param_reg=self.opt.get("discriminative_param_reg", 0.001),
            )
            discriminative_losses["emb_pos_sim"] = torch.zeros(1, device=embed_for_loss.device)
            discriminative_losses["emb_neg_sim"] = torch.zeros(1, device=embed_for_loss.device)
            discriminative_losses["emb_n"] = torch.zeros(1, device=embed_for_loss.device)
            for loss_name, loss in discriminative_losses.items():
                setattr(self, loss_name, loss)
            self.loss = self.loss + self.opt.loss_weights.embedding_loss * self.ins_loss
            log.debug("[DEBUG] 嵌入损失计算完成, ins_loss=%.6f, epoch=%d",
                      self.ins_loss.item() if torch.is_tensor(self.ins_loss) else self.ins_loss, epoch)
        else:
            self.ins_loss = torch.zeros(1, device=self.device)
            self.ins_var_loss = torch.zeros(1, device=self.device)
            self.ins_dist_loss = torch.zeros(1, device=self.device)
            self.ins_reg_loss = torch.zeros(1, device=self.device)

        if tree_instance_mask.sum() > 0:
            self.connectivity_loss = connectivity_loss(
                self.output.embed_logits[tree_instance_mask],
                self.input.instance_labels[tree_instance_mask],
                self.input.batch[tree_instance_mask],
                self.input.pos[tree_instance_mask],
                k=16,
                lambda_conn=0.05
            )
            self.loss = self.loss + self.opt.loss_weights.get("connectivity_loss", 0.05) * self.connectivity_loss
            log.debug("[DEBUG] 连通性损失计算完成, connectivity_loss=%.6f, epoch=%d",
                      self.connectivity_loss.item() if torch.is_tensor(self.connectivity_loss) else self.connectivity_loss, epoch)
        else:
            self.connectivity_loss = torch.zeros(1, device=self.device)

        use_wood_sep = self.opt.get("use_wood_separation_loss", False)
        if use_wood_sep and tree_instance_mask.sum() > 0:
            wood_point_mask = (self.labels.y == 1)
            wood_tree_mask = wood_point_mask & tree_instance_mask

            if wood_tree_mask.sum() > 0:
                self.wood_separation_loss = wood_separation_loss(
                    self.output.embed_logits[wood_tree_mask],
                    self.input.pos[wood_tree_mask],
                    self.input.instance_labels[wood_tree_mask],
                    self.input.batch[wood_tree_mask],
                    torch.ones(wood_tree_mask.sum(), device=self.device, dtype=torch.bool),
                    separation_threshold=self.opt.get("wood_separation_threshold", 0.5),
                    embed_margin=self.opt.get("wood_separation_margin", 1.0)
                )
                self.loss = self.loss + self.opt.get("wood_separation_weight", 0.1) * self.wood_separation_loss
                log.debug("[DEBUG] Wood分离损失计算完成, wood_separation_loss=%.6f, epoch=%d",
                         self.wood_separation_loss.item() if torch.is_tensor(self.wood_separation_loss) else self.wood_separation_loss, epoch)
            else:
                self.wood_separation_loss = torch.zeros(1, device=self.device)
        else:
            self.wood_separation_loss = torch.zeros(1, device=self.device)

        self.seed_mask_loss = torch.zeros(1, device=self.device)
        self.seed_iou_loss = torch.zeros(1, device=self.device)
        if self.seed_mask_enabled and self._seed_mask_out is not None and epoch > self.seed_mask_head.feature_start_epoch:
            mask_warmup_epochs = 5
            mask_progress = (epoch - self.seed_mask_head.feature_start_epoch) / mask_warmup_epochs
            mask_warmup_scale = min(1.0, mask_progress)

            sm_total, sm_bce, sm_iou, sm_acc = seed_mask_loss(
                self._seed_mask_out['mask_logits'],
                self._seed_mask_out['iou_scores'],
                self._seed_mask_out['seed_gt_ids'],
                self._seed_mask_out['target_gt_ids'],
                mask_weight=self.seed_mask_head.mask_weight,
                iou_weight=self.seed_mask_head.iou_weight,
                pos_weight=self.opt.get("seed_mask_head", {}).get("pos_weight", 3.0),
            )
            self.seed_mask_loss = sm_total * mask_warmup_scale
            self.seed_iou_loss = sm_iou
            self.loss = self.loss + self.seed_mask_loss
            log.debug("[SeedMask] epoch=%d warmup=%.2f loss=%.4f, bce=%.4f, iou=%.4f, acc=%.3f",
                      epoch, mask_warmup_scale,
                      sm_total.item(), sm_bce.item(), sm_iou.item(), sm_acc.item())

        if self.output.mask_scores is not None:
            mask_scores_sigmoid = torch.sigmoid(self.output.mask_scores).squeeze()
        else:
            mask_scores_sigmoid = None

        ious = None
        if (self.prepare_epoch is not None and epoch > self.prepare_epoch) and self.use_score_net:
            log.debug("[DEBUG] 开始计算IoU, epoch=%d", epoch)
            cal_iou_epoch = self.cal_iou_based_on_mask_start_epoch
            if self.cal_iou_based_on_mask and (cal_iou_epoch is not None and epoch > cal_iou_epoch):
                ious = instance_ious(
                    self.output.clusters,
                    self.output.cluster_scores,
                    self.input.instance_labels,
                    self.input.batch,
                    mask_scores_sigmoid,
                    cal_iou_based_on_mask=True
                )
            else:
                ious = instance_ious(
                    self.output.clusters,
                    self.output.cluster_scores,
                    self.input.instance_labels,
                    self.input.batch,
                    mask_scores_sigmoid,
                    cal_iou_based_on_mask=False
                )
            log.debug("[DEBUG] IoU计算完成, epoch=%d", epoch)

        if self.output.cluster_scores is not None and self._scorer_type and ious is not None:
            self.score_loss = instance_iou_loss(
                ious,
                self.output.clusters,
                self.output.cluster_scores,
                self.input.instance_labels.to(self.device),
                self.input.batch.to(self.device),
                min_iou_threshold=self.opt.min_iou_threshold,
                max_iou_threshold=self.opt.max_iou_threshold,
            )
            self.loss += self.score_loss * self.opt.loss_weights["score_loss"]
            log.debug("[DEBUG] 评分损失计算完成, epoch=%d", epoch)

        if self.output.mask_scores is not None and self.mask_supervise and ious is not None:
            self.mask_loss = mask_loss(
                ious,
                self.output.clusters,
                mask_scores_sigmoid,
                self.input.instance_labels.to(self.device),
                self.input.batch.to(self.device),
            )
            self.loss += self.mask_loss * self.opt.loss_weights["mask_loss"]

        self.wood_vote_weight_val = self.wood_vote_weight.item()
        self.leaf_vote_weight_val = self.leaf_vote_weight.item()
        log.debug("[DEBUG] 可学习权重 - wood_vote_weight: %.4f, leaf_vote_weight: %.4f, epoch=%d",
                  self.wood_vote_weight_val, self.leaf_vote_weight_val, epoch)

    def backward(self, epoch):
        log.debug("[DEBUG] backward 开始, epoch=%d", epoch)
        self._compute_loss(epoch)
        log.debug("[DEBUG] _compute_loss 完成, 开始反向传播, epoch=%d", epoch)
        if self.is_mixed_precision():
            self._grad_scale.scale(self.loss).backward()
        else:
            self.loss.backward()
        log.debug("[DEBUG] backward 完成, epoch=%d", epoch)

    def get_output(self):
        return self.output

    def get_geo_gate_weights(self):
        if self.geo_gate is not None and hasattr(self.geo_gate, 'gate_weights'):
            weights = torch.sigmoid(self.geo_gate.gate_weights).detach().cpu().numpy()
            log.info(f"[GeoGate] f1~f4 权重: {weights}")
            return weights
        return None

    def get_labels(self):
        return self.labels

    def _dump_visuals(self, epoch, stage=None):
        if getattr(self, '_save_batch_ply', False):
            if not hasattr(self, '_batch_ply_count'):
                self._batch_ply_count = 0
            self._save_batch_ply_file(epoch, self._batch_ply_count)
            self._batch_ply_count += 1

        if getattr(self, '_save_offset_visuals', False):
            import numpy as np
            viz_dir = os.path.join(os.getcwd(), "viz_offset")
            os.makedirs(viz_dir, exist_ok=True)

            pos = self.raw_pos.cpu().numpy()
            y = self.labels.y.cpu().numpy() if hasattr(self, 'labels') and hasattr(self.labels, 'y') else None
            vote_label = self.input.vote_label.cpu().numpy() if hasattr(self.input, 'vote_label') and self.input.vote_label is not None else None
            offset_pred = self.output.offset_logits.cpu().numpy() if self.output.offset_logits is not None else None

            if vote_label is not None and offset_pred is not None:
                if not hasattr(self, '_offset_visual_count'):
                    self._offset_visual_count = 0
                save_path = os.path.join(viz_dir, f"offset_epoch{epoch}_batch{self._offset_visual_count}.npz")
                np.savez(save_path, pos=pos, y=y, vote_label=vote_label, offset_pred=offset_pred)
                log.info("[VIZ] 已保存: %s (%d 点)", save_path, pos.shape[0])
                self._offset_visual_count += 1

        if random.random() < self.opt.vizual_ratio:
            if not hasattr(self, "visual_count"):
                self.visual_count = 0

            data_visual = Data(
                pos=self.raw_pos, y=self.input.y, instance_labels=self.input.instance_labels, batch=self.input.batch
            )
            data_visual.semantic_pred = torch.max(self.output.semantic_logits, -1)[1]
            data_visual.vote = self.output.offset_logits

            nms_idx = self.output.get_instances()
            if self.output.clusters is not None:
                data_visual.clusters = [self.output.clusters[i].cpu() for i in nms_idx]
                data_visual.cluster_type = self.output.cluster_type[nms_idx]

            if not os.path.exists("viz"):
                os.mkdir("viz")
            torch.save(data_visual.to("cpu"), "viz/data_e%i_%i.pt" % (epoch, self.visual_count))
            self.visual_count += 1

    def _finalize_offset_visuals(self, epoch):
        if getattr(self, '_save_offset_visuals', False) and hasattr(self, '_offset_visual_count'):
            log.info("[VIZ] 偏移量可视化完成，共保存 %d 个文件", self._offset_visual_count)
            self._offset_visual_count = 0


class MemoryEnhancedScorer(torch.nn.Module):

    def __init__(self, feature_dim: int, memory_size: int = 128, temperature: float = 0.07, dropout: float = 0.1):
        super().__init__()
        self.temperature = temperature

        self.memory_keys = torch.nn.Parameter(torch.randn(memory_size, feature_dim))
        self.memory_values = torch.nn.Parameter(torch.randn(memory_size, feature_dim))
        torch.nn.init.xavier_normal_(self.memory_keys)
        torch.nn.init.xavier_normal_(self.memory_values)

        self.merge = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, feature_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(dropout),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.numel() == 0:
            return feats

        sim = torch.matmul(feats, self.memory_keys.t()) / math.sqrt(self.memory_keys.shape[-1])

        attn = torch.softmax(sim / max(self.temperature, 1e-6), dim=-1)

        context = torch.matmul(attn, self.memory_values)

        return feats + self.merge(context)
