from collections import namedtuple
import torch


class PanopticLabels:

    def __init__(self, y, instance_labels=None, center_label=None, batch=None):
        self.y = y
        self.instance_labels = instance_labels
        self.center_label = center_label
        self.batch = batch

    @property
    def num_instances(self):
        if self.instance_labels is None:
            return torch.tensor([0], device=self.y.device)

        batch = getattr(self, 'batch', None)
        if batch is None:
            inst_labels = self.instance_labels[self.instance_labels > 0]
            num_inst = inst_labels.unique().numel() if inst_labels.numel() > 0 else 0
            return torch.tensor([num_inst], device=self.y.device)

        num_batches = batch.max().item() + 1
        num_inst_per_sample = torch.zeros(num_batches, dtype=torch.long, device=self.y.device)
        for b in range(num_batches):
            mask = batch == b
            inst_labels = self.instance_labels[mask]
            inst_labels_nonzero = inst_labels[inst_labels > 0]
            if inst_labels_nonzero.numel() > 0:
                num_inst_per_sample[b] = inst_labels_nonzero.unique().numel()
        return num_inst_per_sample


class PanopticResults:

    def __init__(
        self,
        semantic_logits,
        offset_logits=None,
        embed_logits=None,
        clusters=None,
        cluster_scores=None,
        mask_scores=None,
        cluster_type=None,
        wood_leaf_logits=None,
        weighted_offset=None,
        scale_logits=None,
        vote_label=None,
    ):
        self.semantic_logits = semantic_logits
        self.offset_logits = offset_logits
        self.embed_logits = embed_logits
        self.clusters = clusters
        self.cluster_scores = cluster_scores
        self.mask_scores = mask_scores
        self.cluster_type = cluster_type
        self.wood_leaf_logits = wood_leaf_logits
        self.weighted_offset = weighted_offset
        self.scale_logits = scale_logits
        self.vote_label = vote_label

    def get_instances(self, min_cluster_points=10):
        if self.clusters is None:
            return [], []

        valid_clusters = []
        valid_cluster_idx = []

        for i, cluster in enumerate(self.clusters):
            if len(cluster) >= min_cluster_points:
                valid_clusters.append(cluster)
                valid_cluster_idx.append(i)

        return torch.tensor(valid_cluster_idx, device=self.semantic_logits.device) if valid_cluster_idx else torch.tensor([], device=self.semantic_logits.device), valid_clusters
