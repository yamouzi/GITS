import os
import torchnet as tnt
import torch
from typing import Dict, Any
import wandb
from torch.utils.tensorboard import SummaryWriter
import logging

from torch_points3d.metrics.confusion_matrix import ConfusionMatrix
from torch_points3d.models import model_interface

log = logging.getLogger(__name__)


def meter_value(meter, dim=0):
    return float(meter.value()[dim]) if meter.n > 0 else 0.0


class BaseTracker:

    def __init__(self, stage: str, wandb_log: bool, use_tensorboard: bool):
        self._wandb = wandb_log
        self._use_tensorboard = use_tensorboard
        self._tensorboard_dir = os.path.join(os.getcwd(), "tensorboard")
        self._n_iter = 0
        self._finalised = False
        self._conv_type = None

        if self._use_tensorboard:
            log.info(
                "Access tensorboard with the following command <tensorboard --logdir={}>".format(self._tensorboard_dir)
            )
            self._writer = SummaryWriter(log_dir=self._tensorboard_dir)

    def reset(self, stage="train"):
        self._stage = stage
        self._loss_meters = {}
        self._finalised = False

    def get_metrics(self, verbose=False) -> Dict[str, Any]:
        metrics = {}
        for key, loss_meter in self._loss_meters.items():
            value = meter_value(loss_meter, dim=0)
            metrics[key] = value
        return metrics

    @property
    def metric_func(self):
        self._metric_func = {"loss": min}
        return self._metric_func

    def track(self, model: model_interface.TrackerInterface, **kwargs):
        if self._finalised:
            raise RuntimeError("Cannot track new values with a finalised tracker, you need to reset it first")
        losses = self._convert(model.get_current_losses())
        self._append_losses(losses)

    def finalise(self, *args, **kwargs):
        self._finalised = True

    def _append_losses(self, losses):
        for key, loss in losses.items():
            if loss is None:
                continue
            loss_key = "%s_%s" % (self._stage, key)
            if loss_key not in self._loss_meters:
                self._loss_meters[loss_key] = tnt.meter.AverageValueMeter()
            self._loss_meters[loss_key].add(loss)

    @staticmethod
    def _convert(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        else:
            return x

    def publish_to_tensorboard(self, metrics, step):
        for metric_name, metric_value in metrics.items():
            metric_name = "{}/{}".format(metric_name.replace(self._stage + "_", ""), self._stage)
            self._writer.add_scalar(metric_name, metric_value, step)

    @staticmethod
    def _remove_stage_from_metric_keys(stage, metrics):
        new_metrics = {}
        for metric_name, metric_value in metrics.items():
            new_metrics[metric_name.replace(stage + "_", "")] = metric_value
        return new_metrics

    def publish(self, step):
        metrics = self.get_metrics()

        if self._wandb:
            wandb.log(metrics, step=step)

        if self._use_tensorboard:
            self.publish_to_tensorboard(metrics, step)

        return {
            "stage": self._stage,
            "epoch": step,
            "current_metrics": self._remove_stage_from_metric_keys(self._stage, metrics),
        }

    def print_summary(self):
        metrics = self.get_metrics(verbose=True)

        log.info("".join(["=" for i in range(70)]))
        log.info(f"[{self._stage.upper()}] 训练指标完整报告")
        log.info("".join(["=" for i in range(70)]))

        log.info("".join(["-" for i in range(70)]))
        log.info(f"[{self._stage.upper()}] 损失函数")
        log.info("".join(["-" for i in range(70)]))
        loss_keys = ['loss', 'offset_norm_loss', 'offset_dir_loss', 'offset_magnitude_loss', 'ins_loss',
                    'ins_var_loss', 'ins_dist_loss', 'ins_reg_loss', 'semantic_loss',
                    'score_loss', 'mask_loss', 'connectivity_loss', 'wood_leaf_loss',
                    'scale_loss', 'contrastive_loss']
        for key in loss_keys:
            if f"{self._stage}_{key}" in metrics:
                value = metrics[f"{self._stage}_{key}"]
                if value is not None:
                    log.info(f"  {key:30s}: {value:.6f}")
            elif key in metrics:
                value = metrics[key]
                if value is not None:
                    log.info(f"  {key:30s}: {value:.6f}")

        log.info("".join(["-" for i in range(70)]))
        log.info(f"[{self._stage.upper()}] 语义分割指标")
        log.info("".join(["-" for i in range(70)]))
        seg_keys = ['acc', 'macc', 'miou']
        for key in seg_keys:
            if f"{self._stage}_{key}" in metrics:
                log.info(f"  {key:30s}: {metrics[f'{self._stage}_{key}']:.2f}%")

        wood_keys = ['wood_acc', 'wood_recall', 'wood_precision', 'wood_f1']
        has_wood = any(f"{self._stage}_{key}" in metrics for key in wood_keys)
        if has_wood:
            log.info("".join(["-" for i in range(70)]))
            log.info(f"[{self._stage.upper()}] Wood类指标 (类别1)")
            log.info("".join(["-" for i in range(70)]))
            for key in wood_keys:
                if f"{self._stage}_{key}" in metrics:
                    log.info(f"  {key:30s}: {metrics[f'{self._stage}_{key}']:.2f}%")

        if f"{self._stage}_iou_per_class" in metrics:
            iou_per_class = metrics[f"{self._stage}_iou_per_class"]
            class_names = ['non_tree', 'wood', 'leaf']
            log.info(f"  {'iou_per_class':30s}: {iou_per_class}")

        instance_keys = ['pos', 'neg', 'Iacc', 'cov', 'wcov', 'mIPre', 'mIRec', 'F1', 'map']
        has_instance = any(f"{self._stage}_{key}" in metrics for key in instance_keys)

        if has_instance:
            log.info("".join(["-" for i in range(70)]))
            log.info(f"[{self._stage.upper()}] 实例分割指标")
            log.info("".join(["-" for i in range(70)]))
            for key in instance_keys:
                if f"{self._stage}_{key}" in metrics:
                    value = metrics[f"{self._stage}_{key}"]
                    if isinstance(value, float):
                        log.info(f"  {key:30s}: {value:.4f}")
                    else:
                        log.info(f"  {key:30s}: {value}")

            if f"{self._stage}_class_rec" in metrics:
                log.info(f"  {'class_rec':30s}: {metrics[f'{self._stage}_class_rec']}")
            if f"{self._stage}_class_ap" in metrics:
                log.info(f"  {'class_ap':30s}: {metrics[f'{self._stage}_class_ap']}")

        log.info("".join(["=" for i in range(70)]))

    @staticmethod
    def _dict_to_str(dictionnary):
        string = "{"
        for key, value in dictionnary.items():
            string += "%s: %.2f," % (str(key), value)
        string += "}"
        return string
