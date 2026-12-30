import torch
import torch.nn as nn
import logging

log = logging.getLogger(__name__)


class PairwiseMLP(nn.Module):

    def __init__(self, feat_dim: int = 96, hidden_dim: int = 64):
        super().__init__()
        pairwise_in_dim = feat_dim * 3 + 4

        self.mlp = nn.Sequential(
            nn.Linear(pairwise_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
        )

        self.mask_head = nn.Linear(hidden_dim // 2, 1)

        self.iou_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, seed_feats, seed_pos, target_feats, target_pos):
        K, D = seed_feats.shape
        M = target_feats.shape[0]

        if M == 0 or K == 0:
            return None, None

        seed_feats_exp = seed_feats.unsqueeze(1)
        target_feats_exp = target_feats.unsqueeze(0)
        seed_pos_exp = seed_pos.unsqueeze(1)
        target_pos_exp = target_pos.unsqueeze(0)

        feat_diff = target_feats_exp - seed_feats_exp
        spatial_diff = target_pos_exp - seed_pos_exp
        spatial_dist = torch.norm(spatial_diff, dim=-1, keepdim=True)

        pairwise_input = torch.cat([
            seed_feats_exp.expand(-1, M, -1),
            target_feats_exp.expand(K, -1, -1),
            feat_diff,
            spatial_diff,
            spatial_dist,
        ], dim=-1)

        B = K * M
        pairwise_flat = pairwise_input.reshape(B, -1).contiguous()
        hidden = self.mlp(pairwise_flat)
        mask_logits_flat = self.mask_head(hidden)
        mask_logits = mask_logits_flat.view(K, M)

        hidden_3d = hidden.view(K, M, -1)
        seed_features = hidden_3d.mean(dim=1)
        iou_scores = self.iou_head(seed_features).squeeze(-1)

        return mask_logits, iou_scores


class SeedMaskHead(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        self.config_feat_dim = config.get("feat_dim", 96)
        self.hidden_dim = config.get("hidden_dim", 64)
        self.mask_weight = config.get("mask_weight", 1.0)
        self.iou_weight = config.get("iou_weight", 1.0)
        self.inference_seed_spacing = config.get("inference_seed_spacing", 0.5)
        self.mask_threshold = config.get("mask_threshold", 0.5)
        self.nms_iou_threshold = config.get("nms_iou_threshold", 0.3)
        self.min_cluster_size = config.get("min_cluster_size", 30)
        self.feature_start_epoch = config.get("feature_start_epoch", 80)
        self.max_inference_targets = config.get("max_inference_targets", 50000)

        self.pairwise_mlp = PairwiseMLP(self.config_feat_dim, self.hidden_dim)
        self._resized = False

        log.info(
            "[SeedMaskHead] initialized: config_feat_dim=%d, hidden_dim=%d, "
            "seed_spacing=%.2f, nms_iou=%.2f, mask_thresh=%.2f",
            self.config_feat_dim, self.hidden_dim,
            self.inference_seed_spacing, self.nms_iou_threshold, self.mask_threshold,
        )

    def forward(self, backbone_feats, offset_pos, seed_indices, target_mask=None):
        actual_feat_dim = backbone_feats.shape[-1]
        expected_pairwise_in = actual_feat_dim * 3 + 4
        if not self._resized and self.pairwise_mlp.mlp[0].in_features != expected_pairwise_in:
            device = next(self.pairwise_mlp.parameters()).device
            log.warning(
                "[SeedMaskHead] 调整dim: config=%d→actual=%d, pairwise_in=%d",
                self.config_feat_dim, actual_feat_dim, expected_pairwise_in,
            )
            hidden_dim = self.pairwise_mlp.mlp[0].out_features
            self.pairwise_mlp.mlp[0] = nn.Linear(expected_pairwise_in, hidden_dim).to(device)
            nn.init.xavier_uniform_(self.pairwise_mlp.mlp[0].weight, gain=0.1)
            nn.init.zeros_(self.pairwise_mlp.mlp[0].bias)
            self._resized = True

        if target_mask is not None:
            target_indices = torch.where(target_mask)[0]
        else:
            target_indices = torch.arange(
                backbone_feats.shape[0], device=backbone_feats.device
            )

        if seed_indices.shape[0] == 0 or target_indices.shape[0] == 0:
            return None, None, seed_indices, target_indices

        seed_feats = backbone_feats[seed_indices]
        seed_pos = offset_pos[seed_indices]
        target_feats = backbone_feats[target_indices]
        target_pos = offset_pos[target_indices]

        if torch.isnan(seed_feats).any() or torch.isnan(target_feats).any():
            log.warning("[SeedMaskHead] NaN detected in input features, skipping forward")
            return None, None, seed_indices, target_indices

        mask_logits, iou_scores = self.pairwise_mlp(
            seed_feats, seed_pos, target_feats, target_pos
        )

        return mask_logits, iou_scores, seed_indices, target_indices


def sample_seeds_for_training(
    instance_labels, wood_mask, samples_per_instance=2, max_seeds=64
):
    valid_mask = wood_mask & (instance_labels > 0)
    valid_indices = torch.where(valid_mask)[0]
    valid_instances = instance_labels[valid_indices]

    unique_instances = valid_instances.unique()
    seed_indices_list = []
    gt_ids_list = []

    for inst_id in unique_instances:
        inst_mask = valid_instances == inst_id
        inst_point_indices = valid_indices[inst_mask]
        if inst_point_indices.shape[0] < 5:
            continue

        n_sample = min(samples_per_instance, inst_point_indices.shape[0])
        sampled = inst_point_indices[torch.randperm(inst_point_indices.shape[0])[:n_sample]]
        seed_indices_list.append(sampled)
        gt_ids_list.append(torch.full((n_sample,), inst_id, device=inst_id.device))

    if not seed_indices_list:
        return torch.tensor([], dtype=torch.long, device=instance_labels.device), \
               torch.tensor([], dtype=torch.long, device=instance_labels.device)

    seed_indices = torch.cat(seed_indices_list)
    gt_ids = torch.cat(gt_ids_list)

    if seed_indices.shape[0] > max_seeds:
        perm = torch.randperm(seed_indices.shape[0], device=seed_indices.device)[:max_seeds]
        seed_indices = seed_indices[perm]
        gt_ids = gt_ids[perm]

    return seed_indices, gt_ids


def isa_sample(candidate_indices, embed, num_seeds=20):
    n = len(candidate_indices)
    if n == 0:
        return torch.tensor([], dtype=torch.long, device=embed.device)
    if n <= 2:
        return candidate_indices

    feat = embed[candidate_indices].float()

    center = feat.mean(0, keepdim=True)
    start_idx = torch.cdist(feat, center).squeeze(1).argmin().item()

    selected_local = [start_idx]
    remaining = set(range(n))
    remaining.remove(start_idx)

    max_iter = min(num_seeds, n)
    while remaining and len(selected_local) < max_iter:
        sel = feat[selected_local]
        rem_list = list(remaining)
        rem = feat[rem_list]
        min_dists = torch.cdist(rem, sel).min(dim=1).values
        far_local = rem_list[min_dists.argmax().item()]
        selected_local.append(far_local)
        remaining.remove(far_local)

    return candidate_indices[torch.tensor(selected_local, device=embed.device)]


def sample_inference_seeds(cluster_indices, pos, spacing=0.5, embed=None, max_seeds=None):
    n = len(cluster_indices)
    if n == 0:
        return torch.tensor([], dtype=torch.long, device=pos.device)
    if n <= 3:
        return cluster_indices

    if embed is not None:
        return isa_sample(cluster_indices, embed, num_seeds=max_seeds or n)

    feat = pos[cluster_indices].float()

    z_values = feat[:, 2]
    z_median = z_values.median()
    start_idx = torch.argsort((z_values - z_median).abs())[0].item()

    selected_local = {start_idx}
    selected_global = [cluster_indices[start_idx]]

    remaining = set(range(n))
    remaining.remove(start_idx)

    while remaining:
        selected_list = list(selected_local)
        sel_pos = feat[selected_list]
        rem_list = list(remaining)
        rem_pos = feat[rem_list]

        dists = torch.cdist(rem_pos, sel_pos)
        min_dists = dists.min(dim=1).values

        if min_dists.max() < spacing:
            break

        farthest_idx_rem = min_dists.argmax().item()
        farthest_global = cluster_indices[rem_list[farthest_idx_rem]]
        selected_local.add(rem_list[farthest_idx_rem])
        selected_global.append(farthest_global)
        remaining.remove(rem_list[farthest_idx_rem])

    return torch.stack(selected_global)


def seed_mask_loss(
    mask_logits, iou_scores, seed_gt_ids, target_gt_ids,
    mask_weight=1.0, iou_weight=1.0, pos_weight=3.0,
):
    gt_mask = (seed_gt_ids.unsqueeze(1) == target_gt_ids.unsqueeze(0)).float()

    pos_weight_tensor = torch.tensor([pos_weight], device=mask_logits.device)
    bce_loss = nn.functional.binary_cross_entropy_with_logits(
        mask_logits, gt_mask, pos_weight=pos_weight_tensor
    )

    with torch.no_grad():
        pred_probs = torch.sigmoid(mask_logits)
        pred_masks = (pred_probs > 0.5).float()
        intersection = (pred_masks * gt_mask).sum(dim=1)
        union = (pred_masks + gt_mask).clamp(max=1.0).sum(dim=1)
        actual_iou = intersection / (union + 1e-8)

    iou_loss = nn.functional.mse_loss(iou_scores, actual_iou)

    total_loss = mask_weight * bce_loss + iou_weight * iou_loss

    with torch.no_grad():
        mask_acc = ((pred_masks == gt_mask).sum() / gt_mask.numel())

    return total_loss, bce_loss.detach(), iou_loss.detach(), mask_acc.detach()


def iterative_nms_split(
    mask_logits, iou_scores, target_indices, cluster_indices,
    mask_threshold=0.5, nms_iou_threshold=0.3, min_cluster_size=30,
):
    K = mask_logits.shape[0]
    mask_probs = torch.sigmoid(mask_logits)
    scores = iou_scores.clone()

    target_set = set(target_indices.tolist())
    cluster_to_target = {idx.item(): pos for pos, idx in enumerate(cluster_indices)
                         if idx.item() in target_set}

    selected_masks = []
    assigned = torch.zeros(mask_probs.shape[1], dtype=torch.bool, device=mask_probs.device)

    remaining = list(range(K))
    scores_list = scores.tolist()

    while remaining:
        best_idx = max(remaining, key=lambda i: scores_list[i])
        best_score = scores_list[best_idx]

        mask = (mask_probs[best_idx] > mask_threshold) & ~assigned
        if mask.sum() < min_cluster_size:
            remaining.remove(best_idx)
            continue

        mask_indices = target_indices[mask]
        selected_masks.append((mask_indices, best_score))

        full_mask = mask_probs[best_idx] > mask_threshold
        assigned = assigned | full_mask
        remaining.remove(best_idx)

        to_remove = []
        for s in remaining:
            mask_s = mask_probs[s] > mask_threshold
            inter = (mask_s & full_mask).sum().float()
            union = (mask_s | full_mask).sum().float()
            iou = inter / (union + 1e-8)
            if iou > nms_iou_threshold:
                to_remove.append(s)
        for s in to_remove:
            remaining.remove(s)

    unassigned_mask = ~assigned
    if unassigned_mask.sum() >= min_cluster_size:
        if len(selected_masks) > 0:
            unassigned_idx = target_indices[unassigned_mask]
            selected_masks.append((unassigned_idx, 0.0))

    if len(selected_masks) == 0:
        return [cluster_indices]
    elif len(selected_masks) == 1:
        return [cluster_indices]

    return [m[0] for m in selected_masks]
