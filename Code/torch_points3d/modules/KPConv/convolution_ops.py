import torch
from torch_points3d.core.common_modules.gathering import gather


def radius_gaussian(sq_r, sig, eps=1e-9):
    return torch.exp(-sq_r / (2 * sig ** 2 + eps))


def KPConv_ops(
    query_points,
    support_points,
    neighbors_indices,
    features,
    K_points,
    K_values,
    KP_extent,
    KP_influence,
    aggregation_mode,
):

    int(K_points.shape[0])

    shadow_point = torch.ones_like(support_points[:1, :]) * 1e6
    support_points = torch.cat([support_points, shadow_point], dim=0)

    neighbors = gather(support_points, neighbors_indices)

    neighbors = neighbors - query_points.unsqueeze(1)

    neighbors.unsqueeze_(2)
    differences = neighbors - K_points

    sq_distances = torch.sum(differences ** 2, dim=3)

    if KP_influence == "constant":
        all_weights = torch.ones_like(sq_distances)
        all_weights = all_weights.transpose(2, 1)

    elif KP_influence == "linear":
        all_weights = torch.clamp(1 - torch.sqrt(sq_distances) / KP_extent, min=0.0)
        all_weights = all_weights.transpose(2, 1)

    elif KP_influence == "gaussian":
        sigma = KP_extent * 0.3
        all_weights = radius_gaussian(sq_distances, sigma)
        all_weights = all_weights.transpose(2, 1)
    else:
        raise ValueError("Unknown influence function type (config.KP_influence)")

    if aggregation_mode == "closest":
        neighbors_1nn = torch.argmin(sq_distances, dim=-1)
        all_weights *= torch.transpose(torch.nn.functional.one_hot(neighbors_1nn, K_points.shape[0]), 1, 2)

    elif aggregation_mode != "sum":
        raise ValueError("Unknown convolution mode. Should be 'closest' or 'sum'")

    features = torch.cat([features, torch.zeros_like(features[:1, :])], dim=0)

    neighborhood_features = gather(features, neighbors_indices)

    weighted_features = torch.matmul(all_weights, neighborhood_features)

    weighted_features = weighted_features.permute(1, 0, 2)
    kernel_outputs = torch.matmul(weighted_features, K_values)

    output_features = torch.sum(kernel_outputs, dim=0)

    return output_features


def KPConv_deform_ops(
    query_points,
    support_points,
    neighbors_indices,
    features,
    K_points,
    offsets,
    modulations,
    K_values,
    KP_extent,
    KP_influence,
    aggregation_mode,
):

    n_kp = int(K_points.shape[0])
    shadow_ind = support_points.shape[0]

    shadow_point = torch.ones_like(support_points[:1, :]) * 1e6
    support_points = torch.cat([support_points, shadow_point], axis=0)

    neighbors = support_points[neighbors_indices]

    neighbors = neighbors - query_points.unsqueeze(1)

    deformed_K_points = torch.add(offsets, K_points)

    neighbors = neighbors.unsqueeze(2)
    neighbors = neighbors.repeat([1, 1, n_kp, 1])
    differences = neighbors - deformed_K_points.unsqueeze(1)

    sq_distances = torch.sum(differences ** 2, axis=3)

    in_range = (sq_distances < KP_extent ** 2).any(2).to(torch.long)

    new_max_neighb = torch.max(torch.sum(in_range, axis=1))

    new_neighb_bool, new_neighb_inds = torch.topk(in_range, k=new_max_neighb)

    new_neighbors_indices = neighbors_indices.gather(1, new_neighb_inds)

    new_neighb_inds_sq = new_neighb_inds.unsqueeze(-1)
    new_sq_distances = sq_distances.gather(1, new_neighb_inds_sq.repeat((1, 1, sq_distances.shape[-1])))

    new_neighbors_indices *= new_neighb_bool
    new_neighbors_indices += (1 - new_neighb_bool) * shadow_ind

    if KP_influence == "constant":
        all_weights = (new_sq_distances < KP_extent ** 2).to(torch.float32)
        all_weights = all_weights.permute(0, 2, 1)

    elif KP_influence == "linear":
        all_weights = torch.relu(1 - torch.sqrt(new_sq_distances) / KP_extent)
        all_weights = all_weights.permute(0, 2, 1)

    elif KP_influence == "gaussian":
        sigma = KP_extent * 0.3
        all_weights = radius_gaussian(new_sq_distances, sigma)
        all_weights = all_weights.permute(0, 2, 1)
    else:
        raise ValueError("Unknown influence function type (config.KP_influence)")

    if aggregation_mode == "closest":
        neighbors_1nn = torch.argmin(new_sq_distances, axis=2, output_type=torch.long)
        all_weights *= torch.zeros_like(all_weights, dtype=torch.float32).scatter_(1, neighbors_1nn, 1)

    elif aggregation_mode != "sum":
        raise ValueError("Unknown convolution mode. Should be 'closest' or 'sum'")

    features = torch.cat([features, torch.zeros_like(features[:1, :])], axis=0)

    neighborhood_features = features[new_neighbors_indices]

    weighted_features = torch.matmul(all_weights, neighborhood_features)

    if modulations is not None:
        weighted_features *= modulations.unsqueeze(2)

    weighted_features = weighted_features.permute(1, 0, 2)
    kernel_outputs = torch.matmul(weighted_features, K_values)

    output_features = torch.sum(kernel_outputs, axis=0)

    return output_features, sq_distances, deformed_K_points
