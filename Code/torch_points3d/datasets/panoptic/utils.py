import numpy as np
import torch


def set_extra_labels(data, instance_classes, num_max_objects):
    num_points = data.pos.shape[0]
    semantic_labels = data.y

    instances = np.unique(data.instance_labels)
    centers = []
    point_votes = torch.zeros([num_points, 3])
    instance_labels = torch.zeros(num_points, dtype=torch.long)
    instance_idx = 1

    for i_instance in instances:
        ind = np.where(data.instance_labels == i_instance)[0]

        instance_class = semantic_labels[ind[0]].item()

        if instance_class in instance_classes:
            pos = data.pos[ind, :3]
            max_pox = pos.max(0)[0]
            min_pos = pos.min(0)[0]

            center = 0.5 * (min_pos + max_pox)

            point_votes[ind, :] = center - pos

            centers.append(center.clone().detach())
            instance_labels[ind] = instance_idx
            instance_idx += 1

    num_instances = len(centers)
    if num_instances > num_max_objects:
        raise ValueError(
            "We have more objects than expected. Please increase the NUM_MAX_OBJECTS variable.")

    data.center_label = torch.zeros((num_max_objects, 3))
    if num_instances:
        data.center_label[:num_instances, :] = torch.stack(centers)

    data.vote_label = point_votes.float()
    data.instance_labels = instance_labels
    data.instance_mask = instance_labels != 0
    data.num_instances = torch.tensor([num_instances])

    return data
