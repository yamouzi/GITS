from typing import Dict, Any
import torch
import numpy as np
import logging

from torch_points3d.metrics.confusion_matrix import ConfusionMatrix
from torch_points3d.metrics.base_tracker import BaseTracker, meter_value
from torch_points3d.metrics.meters import APMeter
from torch_points3d.datasets.segmentation import IGNORE_LABEL
from torch_points3d.models import model_interface

log = logging.getLogger(__name__)


class SegmentationTracker(BaseTracker):

    def __init__(
        self, dataset, stage="train", wandb_log=False, use_tensorboard: bool = False, ignore_label: int = IGNORE_LABEL
    ):
        super(SegmentationTracker, self).__init__(stage, wandb_log, use_tensorboard)
        self._num_classes = dataset.num_classes
        self._ignore_label = ignore_label
        self._dataset = dataset
        self.reset(stage)
        self._metric_func = {
            "miou": max,
            "macc": max,
            "acc": max,
            "loss": min,
            "map": max,
            "wood_acc": max,
            "wood_recall": max,
            "wood_precision": max,
            "wood_f1": max,
        }

    def reset(self, stage="train"):
        super().reset(stage=stage)
        self._confusion_matrix = ConfusionMatrix(self._num_classes)
        self._acc = 0
        self._macc = 0
        self._miou = 0
        self._iou_per_class = {}
        self._wood_acc = 0
        self._wood_recall = 0
        self._wood_precision = 0
        self._wood_f1 = 0

    @staticmethod
    def detach_tensor(tensor):
        if torch.torch.is_tensor(tensor):
            tensor = tensor.detach()
        return tensor

    @property
    def confusion_matrix(self):
        return self._confusion_matrix.confusion_matrix

    def track(self, model: model_interface.TrackerInterface, **kwargs):
        if not self._dataset.has_labels(self._stage):
            return

        super().track(model)

        outputs = model.get_output()
        targets = model.get_labels()
        self._compute_metrics(outputs, targets)

    def _compute_metrics(self, outputs, labels):
        mask = labels != self._ignore_label
        outputs = outputs[mask]
        labels = labels[mask]

        outputs = self._convert(outputs)
        labels = self._convert(labels)

        if len(labels) == 0:
            return

        assert outputs.shape[0] == len(labels)
        self._confusion_matrix.count_predicted_batch(labels, np.argmax(outputs, 1))

        self._acc = 100 * self._confusion_matrix.get_overall_accuracy()
        self._macc = 100 * self._confusion_matrix.get_mean_class_accuracy()
        self._miou = 100 * self._confusion_matrix.get_average_intersection_union()
        self._iou_per_class = {
            i: "{:.2f}".format(100 * v)
            for i, v in enumerate(self._confusion_matrix.get_intersection_union_per_class()[0])
        }
        cm = self._confusion_matrix.get_confusion_matrix()
        if cm is not None and len(cm) > 1:
            TP_wood = cm[1][1] if len(cm) > 1 and len(cm[1]) > 1 else 0
            FN_wood = sum(cm[1]) - TP_wood
            FP_wood = sum(row[1] for row in cm) - TP_wood
            total_wood_gt = sum(cm[1])
            total_wood_pred = sum(row[1] for row in cm)

            self._wood_recall = 100 * TP_wood / (TP_wood + FN_wood) if (TP_wood + FN_wood) > 0 else 0
            self._wood_precision = 100 * TP_wood / (TP_wood + FP_wood) if (TP_wood + FP_wood) > 0 else 0
            _total = cm.sum()
            _total_wood_pred = sum(row[1] for row in cm)
            TN_wood = _total - total_wood_gt - _total_wood_pred + TP_wood
            self._wood_acc = 100 * (TP_wood + TN_wood) / _total if _total > 0 else 0
            self._wood_f1 = 2 * self._wood_precision * self._wood_recall / (self._wood_precision + self._wood_recall) if (self._wood_precision + self._wood_recall) > 0 else 0

    def get_metrics(self, verbose=False) -> Dict[str, Any]:
        metrics = super().get_metrics(verbose)

        metrics["{}_acc".format(self._stage)] = self._acc
        metrics["{}_macc".format(self._stage)] = self._macc
        metrics["{}_miou".format(self._stage)] = self._miou

        metrics["{}_wood_acc".format(self._stage)] = self._wood_acc
        metrics["{}_wood_recall".format(self._stage)] = self._wood_recall
        metrics["{}_wood_precision".format(self._stage)] = self._wood_precision
        metrics["{}_wood_f1".format(self._stage)] = self._wood_f1

        if verbose:
            metrics["{}_iou_per_class".format(self._stage)] = self._iou_per_class

        return metrics

    @property
    def metric_func(self):
        return self._metric_func

    def print_summary(self):
        log.info("".join(["=" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 分割指标摘要")
        log.info("".join(["-" for i in range(60)]))

        log.info(f"  总体准确率 (Acc):     {self._acc:.2f}%")
        log.info(f"  平均类别准确率 (mAcc): {self._macc:.2f}%")
        log.info(f"  平均交并比 (mIoU):    {self._miou:.2f}%")

        log.info("".join(["-" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] Wood类指标 (类别1)")
        log.info("".join(["-" for i in range(60)]))

        log.info(f"  Wood准确率:   {self._wood_acc:.2f}%")
        log.info(f"  Wood召回率:   {self._wood_recall:.2f}%")
        log.info(f"  Wood精确率:   {self._wood_precision:.2f}%")
        log.info(f"  Wood F1分数:  {self._wood_f1:.2f}%")

        log.info("".join(["-" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 各类别IoU")
        log.info("".join(["-" for i in range(60)]))

        class_names = ['non_tree', 'wood', 'leaf']
        for i, iou_str in self._iou_per_class.items():
            class_name = class_names[i] if i < len(class_names) else f'class_{i}'
            log.info(f"  {class_name}: {iou_str}%")

        log.info("".join(["=" for i in range(60)]))
