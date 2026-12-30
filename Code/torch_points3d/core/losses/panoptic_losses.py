import torch
from typing import List
from torch_points_kernels import instance_iou
from torch_scatter import scatter
import numba


def offset_loss(pred_offsets, gt_offsets, total_instance_points, dir_min_norm=0.1, norm_mode="l1", smooth_beta=0.5):
    import logging
    log = logging.getLogger(__name__)

    safe_total_points = torch.maximum(total_instance_points, torch.tensor(1, device=total_instance_points.device, dtype=total_instance_points.dtype))

    num_points = pred_offsets.shape[0]
    pred_norm = torch.norm(pred_offsets, p=2, dim=1)
    gt_norm = torch.norm(gt_offsets, p=2, dim=1)

    log.debug("[OFFSET_DEBUG] 点数=%d", num_points)
    log.debug("[OFFSET_DEBUG] pred_offset范数: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
              pred_norm.mean().item(), pred_norm.std().item(),
              pred_norm.min().item(), pred_norm.max().item())
    log.debug("[OFFSET_DEBUG] gt_offset范数:   mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
              gt_norm.mean().item(), gt_norm.std().item(),
              gt_norm.min().item(), gt_norm.max().item())

    pt_diff = pred_offsets - gt_offsets
    if norm_mode == "smooth_l1":
        abs_diff = torch.abs(pt_diff)
        pt_dist = torch.where(
            abs_diff < smooth_beta,
            0.5 * abs_diff * abs_diff / smooth_beta,
            abs_diff - 0.5 * smooth_beta,
        ).sum(-1)
    else:
        pt_dist = torch.sum(torch.abs(pt_diff), dim=-1)
    offset_norm_loss = torch.sum(pt_dist) / (safe_total_points + 1e-6)

    log.debug("[OFFSET_DEBUG] L1差异: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
              pt_dist.mean().item(), pt_dist.std().item(),
              pt_dist.min().item(), pt_dist.max().item())
    large_diff_mask = pt_dist > 5.0
    if large_diff_mask.sum() > 0:
        log.debug("[OFFSET_DEBUG] 大差异点数=%d/%d (%.1f%%), 最大差异=%.3f",
                  large_diff_mask.sum().item(), num_points,
                  100 * large_diff_mask.sum().item() / num_points,
                  pt_dist.max().item())

    gt_offsets_norm = torch.norm(gt_offsets, p=2, dim=1)
    gt_offsets_norm = torch.maximum(gt_offsets_norm, torch.tensor(1e-4, device=gt_offsets.device, dtype=gt_offsets.dtype))
    gt_offsets_ = gt_offsets / gt_offsets_norm.unsqueeze(-1)

    pred_offsets_norm = torch.norm(pred_offsets, p=2, dim=1)
    pred_offsets_norm = torch.maximum(pred_offsets_norm, torch.tensor(1e-4, device=pred_offsets.device, dtype=pred_offsets.dtype))
    pred_offsets_ = pred_offsets / pred_offsets_norm.unsqueeze(-1)

    cosine_sim = (gt_offsets_ * pred_offsets_).sum(-1)
    direction_diff = 1 - cosine_sim
    if dir_min_norm is not None and dir_min_norm > 0:
        dir_weights = torch.clamp(gt_norm / dir_min_norm, max=1.0)
        offset_dir_loss = torch.sum(direction_diff * dir_weights) / (torch.sum(dir_weights) + 1e-6)
    else:
        offset_dir_loss = torch.sum(direction_diff) / (safe_total_points + 1e-6)

    len_diff = torch.abs(pred_norm - gt_norm)
    offset_len_loss = torch.sum(len_diff) / (safe_total_points + 1e-6)


    gt_norm_sorted = torch.sort(gt_norm)[0]
    n = len(gt_norm_sorted)
    q1_idx = int(0.25 * n)
    q3_idx = int(0.75 * n)
    q1 = gt_norm_sorted[q1_idx]
    q3 = gt_norm_sorted[q3_idx]
    iqr = q3 - q1
    gt_threshold_upper = q3 + 1.5 * iqr
    gt_threshold_lower = q1 - 0.5 * iqr

    excess_over = torch.clamp(pred_norm - gt_threshold_upper, min=0)
    max_penalty = 2.0 * gt_threshold_upper
    excess_over = torch.clamp(excess_over, max=max_penalty)
    over_penalty = excess_over.mean()

    excess_under = torch.clamp(gt_threshold_lower - pred_norm, min=0)
    under_penalty = 0.3 * excess_under.mean()

    offset_magnitude_loss = over_penalty + under_penalty
    log.debug("[OFFSET_DEBUG] magnitude_loss=%.3f, pred_norm=%.3f, gt_q3=%.3f, threshold=%.3f, over=%.3f, under=%.3f",
             offset_magnitude_loss.item(), pred_norm.mean().item(), q3.item(),
             gt_threshold_upper.item(), over_penalty.item(), under_penalty.item())

    if torch.isnan(offset_norm_loss) or torch.isnan(offset_dir_loss) or torch.isnan(offset_len_loss) or torch.isnan(offset_magnitude_loss):
        offset_norm_loss = torch.zeros_like(offset_norm_loss)
        offset_dir_loss = torch.zeros_like(offset_dir_loss)
        offset_len_loss = torch.zeros_like(offset_len_loss)
        offset_magnitude_loss = torch.zeros_like(offset_magnitude_loss)

    return {"offset_norm_loss": offset_norm_loss, "offset_dir_loss": offset_dir_loss,
            "offset_len_loss": offset_len_loss, "offset_magnitude_loss": offset_magnitude_loss}


def instance_ious(
    predicted_clusters: List[torch.Tensor],
    cluster_scores: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    mask_scores_sigmoid: torch.Tensor,
    cal_iou_based_on_mask: bool
):

    if len(predicted_clusters) == 0:
        if batch is None:
            batch = torch.zeros_like(instance_labels)
        batch_size = batch[-1] + 1
        num_gt_instances = 0
        for s in range(batch_size):
            batch_mask = batch == s
            sample_gt_instances = instance_labels[batch_mask]
            num_gt_instances += int(torch.max(sample_gt_instances).item())
        ious = torch.zeros((0, max(num_gt_instances, 1)))
        if instance_labels.is_cuda:
            ious = ious.cuda()
        return ious

    if not cal_iou_based_on_mask:
        ious = instance_iou(predicted_clusters, instance_labels, batch)
    else:
        assert mask_scores_sigmoid is not None
        if batch is None:
            batch = torch.zeros_like(instance_labels)

        gt_instance_sizes = []
        num_gt_instances = []
        batch_size = batch[-1] + 1

        for s in range(batch_size):
            batch_mask = batch == s
            sample_gt_instances = instance_labels[batch_mask]
            sample_num_gt_instances = torch.max(sample_gt_instances).item()
            num_gt_instances.append(sample_num_gt_instances)

            for instance_id in range(1, sample_num_gt_instances + 1):
                gt_instance_sizes.append(torch.sum(sample_gt_instances == instance_id))

        if len(gt_instance_sizes) == 0:
            ious = torch.zeros((max(len(predicted_clusters), 1), 1))
            if instance_labels.is_cuda:
                ious = ious.cuda()
            return ious

        gt_instance_sizes = torch.stack(gt_instance_sizes)
        num_gt_instances = torch.tensor(num_gt_instances)

        instance_offsets = [0]
        cum_offset = 0
        for instance in predicted_clusters:
            cum_offset += instance.shape[0]
            instance_offsets.append(cum_offset)

        proposal_idx = torch.cat(predicted_clusters)

        num_proposed_instances = len(instance_offsets) - 1
        ious = torch.zeros((num_proposed_instances, num_gt_instances.sum()))
        offset_num_gt_instances = torch.cat([torch.tensor([0]), num_gt_instances.cumsum(0)])

        for proposed_instance in range(num_proposed_instances):
            instance = proposal_idx[instance_offsets[proposed_instance] : instance_offsets[proposed_instance + 1]]
            mask_score = mask_scores_sigmoid[instance_offsets[proposed_instance] : instance_offsets[proposed_instance + 1]]
            proposal_total = (mask_score > 0.5).sum()

            sample_idx = batch[instance[0]]
            gt_count_offset = offset_num_gt_instances[sample_idx]
            sample_instance_count = num_gt_instances[sample_idx]

            for instance_id in numba.prange(1, sample_instance_count + 1):
                intersection = torch.logical_and(mask_score > 0.5, instance_labels[instance] == instance_id).sum()
                ious[proposed_instance, gt_count_offset + instance_id - 1] = intersection / float(
                    proposal_total + gt_instance_sizes[gt_count_offset + instance_id - 1] - intersection + 1e-5
                )

        if instance_labels.is_cuda:
            ious = ious.cuda()

    return ious


def instance_iou_loss(
    ious: torch.Tensor,
    predicted_clusters: List[torch.Tensor],
    cluster_scores: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    min_iou_threshold=0.25,
    max_iou_threshold=0.75,
):
    assert len(predicted_clusters) == cluster_scores.shape[0]

    ious = ious.max(1)[0]

    lower_mask = ious < min_iou_threshold
    higher_mask = ious > max_iou_threshold
    middle_mask = torch.logical_and(torch.logical_not(lower_mask), torch.logical_not(higher_mask))

    assert torch.sum(lower_mask + higher_mask + middle_mask) == ious.shape[0]

    shat = torch.zeros_like(ious)
    iou_middle = ious[middle_mask]
    shat[higher_mask] = 1
    shat[middle_mask] = (iou_middle - min_iou_threshold) / (max_iou_threshold - min_iou_threshold)

    shat = shat.to(cluster_scores.dtype)
    return torch.nn.functional.binary_cross_entropy(cluster_scores, shat)


def instance_iou_loss2(
    ious: torch.Tensor,
    predicted_clusters: List[torch.Tensor],
    cluster_scores: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    min_iou_threshold=0.5,
):
    assert len(predicted_clusters) == cluster_scores.shape[0]

    ious = instance_iou(predicted_clusters, instance_labels, batch).max(1)[0]

    lower_mask = ious < min_iou_threshold
    higher_mask = ious >= min_iou_threshold
    assert torch.sum(lower_mask + higher_mask) == ious.shape[0]

    shat = ious[higher_mask]
    cluster_scores_count = cluster_scores[higher_mask]

    if not shat.size()[0]:
        return 0

    shat = shat.to(cluster_scores_count.dtype)
    return torch.nn.functional.mse_loss(cluster_scores_count, shat)


def instance_iou_loss_focal(
    ious: torch.Tensor,
    predicted_clusters: List[torch.Tensor],
    cluster_scores: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    min_iou_threshold=0.25,
    max_iou_threshold=0.75,
    gamma=2.0,
):
    assert len(predicted_clusters) == cluster_scores.shape[0]

    ious = ious.max(1)[0]

    ious = ious.to(cluster_scores.dtype)

    if ious.numel() == 0:
        return torch.tensor(0.0, device=cluster_scores.device, dtype=cluster_scores.dtype)

    bce_loss = torch.nn.functional.binary_cross_entropy(cluster_scores, ious, reduction='none')

    normalized_ious = (ious - min_iou_threshold) / (max_iou_threshold - min_iou_threshold + 1e-8)
    normalized_ious = torch.clamp(normalized_ious, 0, 1)

    focal_weight = (1 - normalized_ious) ** gamma

    focal_loss = focal_weight * bce_loss

    return focal_loss.mean()


def mask_loss(
    ious: torch.Tensor,
    predicted_clusters: List[torch.Tensor],
    mask_scores_sigmoid: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor
):
    max_ious, max_iou_idxes = ious.max(1)
    max_iou_idxes += 1

    gt_instance_sizes = []
    num_gt_instances = []
    batch_size = batch[-1] + 1

    for s in range(batch_size):
        batch_mask = batch == s
        sample_gt_instances = instance_labels[batch_mask]
        sample_num_gt_instances = torch.max(sample_gt_instances).item()
        num_gt_instances.append(sample_num_gt_instances)
    num_gt_instances = torch.tensor(num_gt_instances)

    offset_num_gt_instances = torch.cat([torch.tensor([0]), num_gt_instances.cumsum(0)])
    if instance_labels.is_cuda:
        offset_num_gt_instances = offset_num_gt_instances.cuda()

    mask_labels = []
    for i, pred_cluster in enumerate(predicted_clusters):
        mask_label = -torch.ones(pred_cluster.shape[0])

        if max_ious[i] > 0.5:
            max_iou_idx = max_iou_idxes[i] - offset_num_gt_instances[max_iou_idxes[i] > offset_num_gt_instances.cuda()][-1]
            positive_mask = instance_labels[pred_cluster] == max_iou_idx
            mask_label[positive_mask] = 1
            mask_label[~positive_mask] = 0
        mask_labels.append(mask_label)

    mask_labels = torch.cat(mask_labels)
    if instance_labels.is_cuda:
        mask_labels = mask_labels.cuda()

    mask_label_weight = (mask_labels != -1).float()
    mask_labels[mask_labels == -1.] = 0.5

    mask_labels = mask_labels.to(mask_scores_sigmoid.dtype)
    mask_label_weight = mask_label_weight.to(mask_scores_sigmoid.dtype)
    return torch.nn.functional.binary_cross_entropy(mask_scores_sigmoid, mask_labels, weight=mask_label_weight)


def supervised_contrastive_loss(
    embedding_logits: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    temperature=0.07,
):
    from torch_scatter import scatter

    embedding_logits = torch.nn.functional.normalize(embedding_logits, p=2, dim=1)

    all_loss = []
    batch_size = torch.unique(batch)

    for s in batch_size:
        batch_mask = batch == s
        emb = embedding_logits[batch_mask]
        labels = instance_labels[batch_mask]

        valid_mask = labels > 0
        emb = emb[valid_mask]
        labels = labels[valid_mask]

        n_valid = len(labels)
        if n_valid < 2:
            continue

        unique_labels, inv, counts = torch.unique(labels, return_inverse=True, return_counts=True)
        n_instances = len(unique_labels)

        if n_instances < 2:
            continue

        mu = scatter(emb, inv, dim=0, reduce="sum")
        mu = mu / (counts.unsqueeze(1) + 1e-8).float()
        mu = torch.nn.functional.normalize(mu, p=2, dim=1)

        sim = torch.mm(mu, mu.t()) / temperature


        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim_stable = sim - sim_max.detach()

        exp_sim = torch.exp(sim_stable)

        sum_exp = exp_sim.sum(dim=1)
        diag_exp = torch.diag(exp_sim)

        log_prob = torch.log(diag_exp / (sum_exp + 1e-8) + 1e-8)

        instance_loss = -log_prob
        all_loss.append(instance_loss.mean())

    if all_loss:
        total_loss = torch.stack(all_loss).mean()
    else:
        total_loss = torch.zeros(1, device=embedding_logits.device)

    return {
        "ins_loss": total_loss,
        "ins_var_loss": total_loss * 0.5,
        "ins_dist_loss": total_loss * 0.5,
        "ins_reg_loss": torch.zeros(1, device=embedding_logits.device),
    }


def discriminative_loss(
    embedding_logits: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    feature_dim,
    delta_v=0.3,
    delta_d=3.0,
    param_var=1.0,
    param_dist=2.0,
    param_reg=0.001,
):
    loss = []
    loss_var = []
    loss_dist = []
    loss_reg = []

    batch_size = torch.unique(batch)

    for s in batch_size:
        batch_mask = batch == s
        sample_gt_instances = instance_labels[batch_mask]
        sample_embed_logits = embedding_logits[batch_mask]
        sample_loss, sample_loss_var, sample_loss_dist, sample_loss_reg = discriminative_loss_single(
            sample_embed_logits, sample_gt_instances, feature_dim,
            delta_v=delta_v, delta_d=delta_d,
            param_var=param_var, param_dist=param_dist, param_reg=param_reg,
        )
        loss.append(sample_loss)
        loss_var.append(sample_loss_var)
        loss_dist.append(sample_loss_dist)
        loss_reg.append(sample_loss_reg)

    loss = torch.stack(loss)
    loss_var = torch.stack(loss_var)
    loss_dist = torch.stack(loss_dist)
    loss_reg = torch.stack(loss_reg)

    return {
        "ins_loss": torch.mean(loss),
        "ins_var_loss": torch.mean(loss_var),
        "ins_dist_loss": torch.mean(loss_dist),
        "ins_reg_loss": torch.mean(loss_reg)
    }


def discriminative_loss_single(
    prediction,
    correct_label,
    feature_dim,
    delta_v=0.3,
    delta_d=3.0,
    param_var=1.,
    param_dist=2.0,
    param_reg=0.001,
):
    reshaped_pred = torch.reshape(prediction, (-1, feature_dim))

    unique_labels, unique_id, counts = torch.unique(correct_label, return_inverse=True, return_counts=True)

    num_instances = unique_labels.size()

    if num_instances[0] == 0:
        device = reshaped_pred.device
        dtype = reshaped_pred.dtype
        zero_loss = torch.zeros((), device=device, dtype=dtype, requires_grad=True)
        return zero_loss, zero_loss, zero_loss, zero_loss

    segmented_sum = scatter(reshaped_pred, unique_id, dim=0, reduce="sum")

    mu = torch.div(segmented_sum, (torch.reshape(counts, (-1, 1)) + 1e-8))
    unique_id_t = unique_id.unsqueeze(1)

    unique_id_t = unique_id_t.expand(unique_id_t.size()[0], mu.size()[-1])
    mu_expand = torch.gather(mu, 0, unique_id_t)

    tmp_distance = reshaped_pred - mu_expand
    distance = torch.norm(tmp_distance, p=1, dim=1)
    distance = torch.subtract(distance, delta_v)
    distance = torch.clip(distance, min=0.)
    distance = torch.square(distance)

    l_var = scatter(distance, unique_id, dim=0, reduce="sum")
    l_var = torch.div(l_var, counts + 1e-8)
    l_var = torch.sum(l_var)
    l_var = torch.div(l_var, float(num_instances[0]))

    mu_interleaved_rep = mu.repeat(num_instances[0], 1)
    mu_band_rep = mu.repeat(1, num_instances[0])
    mu_band_rep = torch.reshape(mu_band_rep, (num_instances[0] * num_instances[0], feature_dim))

    mu_diff = torch.subtract(mu_band_rep, mu_interleaved_rep)

    eye = torch.eye(num_instances[0])
    diff_cluster_mask = torch.eq(eye, 0)
    diff_cluster_mask = torch.reshape(diff_cluster_mask, (-1,))
    mu_diff_bool = mu_diff[diff_cluster_mask]

    mu_norm = torch.norm(mu_diff_bool, p=1, dim=1)
    mu_norm = torch.subtract(torch.mul(delta_d, 2.0), mu_norm)
    mu_norm = torch.clip(mu_norm, min=0.)
    mu_norm = torch.square(mu_norm)

    l_dist = torch.mean(mu_norm)

    if num_instances[0] == 1:
        l_dist = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)

    l_reg = torch.mean(torch.norm(mu, p=1, dim=1))

    if num_instances[0] == 0:
        l_var = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)
        l_dist = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)
        l_reg = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)

    if torch.isnan(l_var):
        l_var = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)
    if torch.isnan(l_dist):
        l_dist = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)
    if torch.isnan(l_reg):
        l_reg = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)

    param_scale = 1.
    l_var = param_var * l_var
    l_dist = param_dist * l_dist
    l_reg = param_reg * l_reg

    loss = param_scale * (l_var + l_dist + l_reg)

    if torch.isnan(loss):
        loss = torch.zeros((), device=prediction.device, dtype=prediction.dtype, requires_grad=True)

    return loss, l_var, l_dist, l_reg


def connectivity_loss(
    embeddings: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    positions: torch.Tensor,
    k: int = 16,
    lambda_conn: float = 0.1,
):
    loss_conn = []
    batch_size = torch.unique(batch)

    for s in batch_size:
        batch_mask = batch == s
        sample_embed = embeddings[batch_mask]
        sample_instance = instance_labels[batch_mask]
        sample_pos = positions[batch_mask]

        if sample_embed.shape[0] < k + 1:
            loss_conn.append(torch.tensor(0.0, device=embeddings.device))
            continue

        try:
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=k + 1, radius=1.0)
            nn.fit(sample_pos.cpu().numpy())
            _, neighbors = nn.kneighbors(sample_pos.cpu().numpy())
            neighbors = torch.from_numpy(neighbors).long().to(embeddings.device)
        except Exception:
            loss_conn.append(torch.tensor(0.0, device=embeddings.device))
            continue

        neighbors = neighbors[:, 1:k+1]

        point_instance = sample_instance.unsqueeze(1).expand(-1, k)
        neighbor_instance = sample_instance[neighbors]

        same_instance = (point_instance == neighbor_instance).float()

        embed_expand = sample_embed.unsqueeze(1).expand(-1, k, -1)
        neighbor_embed = sample_embed[neighbors]
        embed_dist = torch.norm(embed_expand - neighbor_embed, p=2, dim=2)

        margin = 1.5
        same_loss = same_instance * embed_dist
        diff_loss = (1 - same_instance) * torch.clamp(margin - embed_dist, min=0)

        point_loss = same_loss + diff_loss

        valid_mask = neighbors >= 0
        point_loss = point_loss * valid_mask.float()
        count = valid_mask.sum(dim=1).float().clamp(min=1)

        loss_conn.append((point_loss.sum(dim=1) / count).mean())

    if len(loss_conn) == 0:
        return torch.tensor(0.0, device=embeddings.device)

    loss_conn = torch.stack(loss_conn)
    return lambda_conn * loss_conn.mean()


def wood_separation_loss(
    embeddings: torch.Tensor,
    positions: torch.Tensor,
    instance_labels: torch.Tensor,
    batch: torch.Tensor,
    wood_mask: torch.Tensor,
    separation_threshold: float = 0.5,
    embed_margin: float = 1.0,
    max_chunk_size: int = 500,
):
    device = embeddings.device
    positions = positions.to(device)
    instance_labels = instance_labels.to(device)
    batch = batch.to(device)
    wood_mask = wood_mask.to(device)

    if wood_mask.sum() < 2:
        return torch.tensor(0.0, device=device)

    loss = []
    unique_batches = torch.unique(batch)

    for s in unique_batches:
        batch_wood_mask = (batch == s) & wood_mask
        if batch_wood_mask.sum() < 2:
            continue

        sample_embed = embeddings[batch_wood_mask]
        sample_pos = positions[batch_wood_mask]
        sample_inst = instance_labels[batch_wood_mask]

        unique_instances = torch.unique(sample_inst)
        unique_instances = unique_instances[unique_instances > 0]
        if len(unique_instances) < 2:
            continue

        instance_centers = []
        instance_radii = []
        instance_sizes = []
        instance_point_indices = []

        for inst_id in unique_instances:
            inst_mask = sample_inst == inst_id
            inst_pos = sample_pos[inst_mask]
            inst_size = inst_mask.sum().item()
            center = inst_pos.mean(dim=0)
            radii = torch.norm(inst_pos - center.unsqueeze(0), p=2, dim=1)
            radius = radii.quantile(0.95).item() if len(radii) > 5 else radii.max().item()

            instance_centers.append(center)
            instance_radii.append(radius)
            instance_sizes.append(inst_size)
            instance_point_indices.append(torch.where(inst_mask)[0])

        instance_centers = torch.stack(instance_centers)
        instance_radii = torch.tensor(instance_radii, device=device)

        center_dist = torch.cdist(instance_centers, instance_centers)

        pair_check_threshold = separation_threshold + \
            instance_radii.unsqueeze(0) + instance_radii.unsqueeze(1)
        close_pairs = torch.where((center_dist < pair_check_threshold) & (center_dist >= 0))
        close_pairs = [(i.item(), j.item()) for i, j in zip(*close_pairs) if i < j]

        if not close_pairs:
            continue

        for inst_i, inst_j in close_pairs:
            idx_i = instance_point_indices[inst_i]
            idx_j = instance_point_indices[inst_j]
            n_i, n_j = len(idx_i), len(idx_j)

            embed_i = sample_embed[idx_i]
            embed_j = sample_embed[idx_j]

            chunk_losses = []
            for start in range(0, n_j, max_chunk_size):
                end = min(start + max_chunk_size, n_j)
                embed_j_chunk = embed_j[start:end]

                embed_i_sq = (embed_i ** 2).sum(dim=1, keepdim=True)
                embed_j_sq = (embed_j_chunk ** 2).sum(dim=1, keepdim=True)
                dist_sq = embed_i_sq + embed_j_sq.T - 2.0 * torch.mm(embed_i, embed_j_chunk.T)
                dist_sq = torch.clamp(dist_sq, min=0)
                chunk_dist = torch.sqrt(dist_sq + 1e-8)

                chunk_penalty = torch.relu(embed_margin - chunk_dist)
                chunk_losses.append(chunk_penalty)

            if chunk_losses:
                pair_loss_matrix = torch.cat(chunk_losses, dim=1)
                loss.append(pair_loss_matrix.mean())

    if len(loss) == 0:
        return torch.tensor(0.0, device=embeddings.device)

    return torch.stack(loss).mean()


def offset_loss_absolute(pred_offsets, gt_offsets, instance_labels=None, instance_scale=None,
                         dir_min_norm=1.0, loglen_eps=1e-6,
                         scale_weight_mode="inverse_scale", instance_balanced=True,
                         instance_rarity_boost=0.0, eps=1e-6):
    pred_norm = torch.norm(pred_offsets, p=2, dim=1)
    gt_norm = torch.norm(gt_offsets, p=2, dim=1)

    cos = torch.nn.functional.cosine_similarity(pred_offsets, gt_offsets, dim=1, eps=eps)
    if dir_min_norm is not None and dir_min_norm > 0:
        w_dir = torch.clamp(gt_norm.detach() / float(dir_min_norm), max=1.0)
    else:
        w_dir = torch.ones_like(gt_norm)
    dir_pt = (1.0 - cos) * w_dir

    loglen_pt = torch.abs(torch.log(pred_norm + loglen_eps)
                          - torch.log(gt_norm.detach() + loglen_eps))

    if scale_weight_mode == "inverse_scale" and instance_scale is not None:
        w = 1.0 / (instance_scale.detach().to(pred_norm.device) + eps)
        w = w / w.mean().clamp(min=eps)
    else:
        w = torch.ones_like(pred_norm)

    def _aggregate(pt_loss):
        if instance_balanced and instance_labels is not None:
            lbl = instance_labels.to(pt_loss.device).long()
            num = scatter(pt_loss * w, lbl, dim=0, reduce="sum")
            den = scatter(w, lbl, dim=0, reduce="sum")
            per_instance = num / den.clamp(min=eps)
            valid = den > eps
            if valid.any():
                per_instance = per_instance[valid]
            else:
                return (pt_loss * w).sum() / w.sum().clamp(min=eps)

            if instance_rarity_boost and instance_rarity_boost > 0:
                n_k = scatter(torch.ones_like(pt_loss.detach()), lbl, dim=0,
                              reduce="sum")[valid]
                w_k = (n_k.median() / n_k.clamp(min=1.0)).pow(float(instance_rarity_boost))
                w_k = w_k / w_k.mean().clamp(min=eps)
                return (per_instance * w_k).sum() / w_k.sum().clamp(min=eps)
            return per_instance.mean()
        return (pt_loss * w).sum() / w.sum().clamp(min=eps)

    l1_pt = torch.abs(pred_norm - gt_norm.detach())
    return {
        'offset_dir_loss': _aggregate(dir_pt),
        'offset_len_loss': _aggregate(loglen_pt),
        'offset_norm_loss': _aggregate(l1_pt),
        'offset_magnitude_loss': l1_pt.mean(),
    }
