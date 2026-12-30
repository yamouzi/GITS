import torch

import torch.nn.functional as F
from torch_geometric.data import Data
import logging
import copy

from torch_points3d.modules.pointnet2 import *
from torch_points3d.core.base_conv.dense import DenseFPModule
from torch_points3d.models.base_architectures import UnetBasedModel
from torch_points3d.core.common_modules.dense_modules import Conv1D
from torch_points3d.core.common_modules.base_modules import Seq
from .base import Segmentation_MP
from torch_points3d.datasets.segmentation import IGNORE_LABEL

log = logging.getLogger(__name__)


class PointNet2_D(UnetBasedModel):

    def __init__(self, option, model_type, dataset, modules):
        UnetBasedModel.__init__(self, option, model_type, dataset, modules)

        self._num_classes = dataset.num_classes
        self._weight_classes = dataset.weight_classes
        self._use_category = getattr(option, "use_category", False)

        if self._use_category:
            if not dataset.class_to_segments:
                raise ValueError(
                    "使用类别信息进行分割时，数据集需要指定class_to_segments属性"
                )
            self._num_categories = len(dataset.class_to_segments.keys())
            log.info("使用类别信息进行预测，共 %i 个类别", self._num_categories)
        else:
            self._num_categories = 0

        last_mlp_opt = copy.deepcopy(option.mlp_cls)

        self.FC_layer = Seq()
        last_mlp_opt.nn[0] += self._num_categories

        for i in range(1, len(last_mlp_opt.nn)):
            self.FC_layer.append(Conv1D(last_mlp_opt.nn[i - 1], last_mlp_opt.nn[i], bn=True, bias=False))

        if last_mlp_opt.dropout:
            self.FC_layer.append(torch.nn.Dropout(p=last_mlp_opt.dropout))

        self.FC_layer.append(Conv1D(last_mlp_opt.nn[-1], self._num_classes, activation=None, bias=True, bn=False))

        self.loss_names = ["loss_seg"]
        self.visual_names = ["data_visual"]

    def set_input(self, data, device):
        assert len(data.pos.shape) == 3

        data = data.to(device)

        if data.x is not None:
            x = data.x.transpose(1, 2).contiguous()
        else:
            x = None

        self.input = Data(x=x, pos=data.pos)

        if data.y is not None:
            self.labels = torch.flatten(data.y).long()
        else:
            self.labels = None

        self.batch_idx = torch.arange(0, data.pos.shape[0]).view(-1, 1).repeat(1, data.pos.shape[1]).view(-1)

        if self._use_category:
            self.category = data.category

    def forward(self, *args, **kwargs):
        data = self.model(self.input)
        last_feature = data.x

        if self._use_category:
            cat_one_hot = F.one_hot(self.category, self._num_categories).float().transpose(1, 2)
            last_feature = torch.cat((last_feature, cat_one_hot), dim=1)

        self.output = self.FC_layer(last_feature).transpose(1, 2).contiguous().view((-1, self._num_classes))

        if self._weight_classes is not None:
            self._weight_classes = self._weight_classes.to(self.output.device)

        if self.labels is not None:
            self.loss_seg = F.cross_entropy(
                self.output, self.labels, weight=self._weight_classes, ignore_index=IGNORE_LABEL
            )

        self.data_visual = self.input
        self.data_visual.y = torch.reshape(self.labels, data.pos.shape[0:2])
        self.data_visual.pred = torch.max(self.output, -1)[1].reshape(data.pos.shape[0:2])

        return self.output

    def backward(self):
        self.loss_seg.backward()


class PointNet2_MP(Segmentation_MP):
    pass
