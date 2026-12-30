import torch


def nn_distance(pc1, pc2, l1smooth=False, delta=1.0, l1=False):
    N = pc1.shape[1]
    M = pc2.shape[1]

    pc1_expand_tile = pc1.unsqueeze(2).repeat(1, 1, M, 1)
    pc2_expand_tile = pc2.unsqueeze(1).repeat(1, N, 1, 1)

    pc_diff = pc1_expand_tile - pc2_expand_tile

    if l1smooth:
        pc_dist = torch.sum(huber_loss(pc_diff, delta), dim=-1)
    elif l1:
        pc_dist = torch.sum(torch.abs(pc_diff), dim=-1)
    else:
        pc_dist = torch.sum(pc_diff ** 2, dim=-1)

    dist1, idx1 = torch.min(pc_dist, dim=2)
    dist2, idx2 = torch.min(pc_dist, dim=1)

    return dist1, idx1, dist2, idx2


def huber_loss(error, delta=1.0):
    abs_error = torch.abs(error)

    quadratic = torch.clamp(abs_error, max=delta)

    linear = abs_error - quadratic

    loss = 0.5 * quadratic ** 2 + delta * linear

    return loss


class HuberLoss(torch.nn.Module):

    def __init__(self, delta=0.1):
        super().__init__()
        self._delta = delta

    def forward(self, error):
        return huber_loss(error, self._delta)
