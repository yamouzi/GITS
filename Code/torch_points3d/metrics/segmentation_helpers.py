import numpy as np
import torch
from torch_points3d.core.data_transform import SaveOriginalPosId
from torch_geometric.nn.unpool import knn_interpolate


class SegmentationVoter:

    def __init__(self, raw_data, num_classes, conv_type, class_seg_map=None, k: int = 1):
        assert k > 0
        self._raw_data = raw_data
        self._num_pos = raw_data.pos.shape[0]
        self._votes = torch.zeros((self._num_pos, num_classes), dtype=torch.float)
        self._vote_counts = torch.zeros(self._num_pos, dtype=torch.float)
        self._full_res_preds = None
        self._conv_type = conv_type
        self._class_seg_map = class_seg_map
        self._k = k
        self._num_votes = 0

    @property
    def k(self):
        return self._k

    @k.setter
    def k(self, k):
        if isinstance(k, int):
            if k > 0:
                self._k = k
            else:
                raise Exception("k should be >= 1")
        else:
            raise Exception("k used for knn_interpolate should be an int")

    @property
    def num_votes(self):
        return self._num_votes

    @property
    def coverage(self):
        num = np.sum((self._vote_counts > 0).numpy())
        return float(num) / self._num_pos

    @property
    def full_res_labels(self):
        return self._raw_data.y

    @property
    def full_res_preds(self):
        self._predict_full_res()
        if self._class_seg_map:
            return self._full_res_preds[:, self._class_seg_map].argmax(1) + self._class_seg_map[0]
        else:
            return self._full_res_preds.argmax(-1)

    def add_vote(self, data, output, batch_mask):
        idx = data[SaveOriginalPosId.KEY][batch_mask]
        self._votes[idx] += output
        self._vote_counts[idx] += 1
        self._num_votes += 1

    def _predict_full_res(self):
        has_prediction = self._vote_counts > 0
        votes = self._votes[has_prediction].div(self._vote_counts[has_prediction].unsqueeze(-1))

        full_pred = knn_interpolate(votes, self._raw_data.pos[has_prediction], self._raw_data.pos, k=self._k)
        self._full_res_preds = full_pred

    def __repr__(self):
        return "{}(num_pos={})".format(self.__class__.__name__, self._num_pos)
