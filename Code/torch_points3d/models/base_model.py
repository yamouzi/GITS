from collections import OrderedDict
from abc import abstractmethod
from typing import Optional, Dict, Any, List
import os
import time
import torch
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import logging
from collections import defaultdict
from torch_points3d.core.schedulers.lr_schedulers import instantiate_scheduler
from torch_points3d.core.schedulers.bn_schedulers import instantiate_bn_scheduler
from torch_points3d.utils.enums import SchedulerUpdateOn

from torch_points3d.core.regularizer import *
from torch_points3d.core.losses import instantiate_loss_or_miner
from torch_points3d.utils.config import is_dict
from torch_points3d.utils.colors import colored_print, COLORS
from .model_interface import TrackerInterface, DatasetInterface, CheckpointInterface

log = logging.getLogger(__name__)


class BaseModel(torch.nn.Module, TrackerInterface, DatasetInterface, CheckpointInterface):

    __REQUIRED_DATA__: List[str] = []
    __REQUIRED_LABELS__: List[str] = []

    def __init__(self, opt):
        super(BaseModel, self).__init__()
        self.opt = opt
        self.loss_names = []
        self.visual_names = []
        self.output = None
        self._conv_type = opt.conv_type if hasattr(opt, 'conv_type') else None
        self._optimizer: Optional[Optimizer] = None
        self._lr_scheduler: Optimizer[_LRScheduler] = None
        self._bn_scheduler = None
        self._spatial_ops_dict: Dict = {}
        self._num_epochs = 0
        self._num_batches = 0
        self._num_samples = -1
        self._schedulers = {}
        self._accumulated_gradient_step = None
        self._grad_clip = -1
        self._grad_scale = torch.cuda.amp.GradScaler(enabled=False)
        self._supports_mixed = False
        self._enable_mixed = False
        self._update_lr_scheduler_on = "on_epoch"
        self._update_bn_scheduler_on = "on_epoch"

    @property
    def schedulers(self):
        return self._schedulers

    @schedulers.setter
    def schedulers(self, schedulers):
        if schedulers:
            self._schedulers = schedulers
            for scheduler_name, scheduler in schedulers.items():
                setattr(self, "_{}".format(scheduler_name), scheduler)

    def _add_scheduler(self, scheduler_name, scheduler):
        setattr(self, "_{}".format(scheduler_name), scheduler)
        self._schedulers[scheduler_name] = scheduler

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    @property
    def num_epochs(self):
        return self._num_epochs

    @num_epochs.setter
    def num_epochs(self, num_epochs):
        self._num_epochs = num_epochs

    @property
    def num_batches(self):
        return self._num_batches

    @num_batches.setter
    def num_batches(self, num_batches):
        self._num_batches = num_batches

    @property
    def num_samples(self):
        return self._num_samples

    @num_samples.setter
    def num_samples(self, num_samples):
        self._num_samples = num_samples

    @property
    def learning_rate(self):
        for param_group in self.optimizer.param_groups:
            return param_group["lr"]

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def conv_type(self):
        return self._conv_type

    @conv_type.setter
    def conv_type(self, conv_type):
        self._conv_type = conv_type

    def is_mixed_precision(self):
        return self._supports_mixed and self._enable_mixed

    def set_input(self, input, device):
        raise NotImplementedError

    def load_state_dict_with_same_shape(self, weights, strict=False):
        model_state = self.state_dict()
        filtered_weights = {k: v for k, v in weights.items() if k in model_state and v.size() == model_state[k].size()}
        log.info("加载权重:" + ", ".join(filtered_weights.keys()))
        self.load_state_dict(filtered_weights, strict=strict)

    def set_pretrained_weights(self):
        path_pretrained = getattr(self.opt, "path_pretrained", None)
        weight_name = getattr(self.opt, "weight_name", "latest")

        if path_pretrained is not None:
            if not os.path.exists(path_pretrained):
                log.warning("路径不存在，将不会加载任何模型")
            else:
                log.info("从 {} 加载预训练权重".format(path_pretrained))
                m = torch.load(path_pretrained, map_location="cpu")["models"][weight_name]
                self.load_state_dict_with_same_shape(m, strict=False)

    def get_labels(self):
        return getattr(self, "labels", None)

    def get_batch(self):
        return getattr(self, "batch_idx", None)

    def get_output(self):
        return self.output

    def get_input(self):
        return getattr(self, "input")

    def forward(self, *args, **kwargs) -> Any:
        raise NotImplementedError("必须实现自己的 forward 方法")

    def _manage_optimizer_zero_grad(self):
        if not self._accumulated_gradient_step:
            self._optimizer.zero_grad()
            return True
        else:
            if self._accumulated_gradient_count == self._accumulated_gradient_step - 1:
                self._accumulated_gradient_count = 0
                return True

            if self._accumulated_gradient_count == 0:
                self._optimizer.zero_grad()
            self._accumulated_gradient_count += 1
            return False

    def _do_scheduler_update(self, update_scheduler_on, scheduler, epoch, batch_size):
        if hasattr(self, update_scheduler_on):
            update_scheduler_on = getattr(self, update_scheduler_on)
            if update_scheduler_on is None:
                raise Exception("看起来没有调用 instantiate_optimizers 函数")

            num_steps = 0
            if update_scheduler_on == SchedulerUpdateOn.ON_EPOCH.value:
                num_steps = epoch - self._num_epochs
            elif update_scheduler_on == SchedulerUpdateOn.ON_NUM_BATCH.value:
                num_steps = 1
            elif update_scheduler_on == SchedulerUpdateOn.ON_NUM_SAMPLE.value:
                num_steps = batch_size

            for _ in range(num_steps):
                scheduler.step()
        else:
            raise Exception("属性 {} 应该在 self 中定义".format(update_scheduler_on))

    def _do_scale_loss(self):
        orig_losses = {}
        if self.is_mixed_precision():
            for loss_name in self.loss_names:
                if hasattr(self, loss_name):
                    loss = getattr(self, loss_name)
                    orig_losses[loss_name] = loss.detach()
                    setattr(self, loss_name, self._grad_scale.scale(loss))
        return orig_losses

    def _do_unscale_loss(self, orig_losses):
        if self.is_mixed_precision():
            for loss_name, loss in orig_losses.items():
                setattr(self, loss_name, loss)
            self._grad_scale.unscale_(self._optimizer)

    def optimize_parameters(self, epoch, batch_size):
        with torch.cuda.amp.autocast(enabled=self.is_mixed_precision()):
            self.forward(epoch=epoch)

        orig_losses = self._do_scale_loss()
        make_optimizer_step = self._manage_optimizer_zero_grad()
        self.backward()
        self._do_unscale_loss(orig_losses)

        if self._grad_clip > 0:
            torch.nn.utils.clip_grad_value_(self.parameters(), self._grad_clip)

        if make_optimizer_step:
            self._grad_scale.step(self._optimizer)

        if self._lr_scheduler:
            self._do_scheduler_update("_update_lr_scheduler_on", self._lr_scheduler, epoch, batch_size)

        if self._bn_scheduler:
            self._do_scheduler_update("_update_bn_scheduler_on", self._bn_scheduler, epoch, batch_size)

        self._grad_scale.update()
        self._num_epochs = epoch
        self._num_batches += 1
        self._num_samples += batch_size

    def optimize_parameters2(self, epoch, step, batch_size):
        STEP_TIMEOUT = 120
        last_step_time = time.time()
        step_start_time = last_step_time

        def log_step_duration(step_name, threshold=STEP_TIMEOUT):
            nonlocal last_step_time
            current_time = time.time()
            duration = current_time - last_step_time
            if duration > threshold:
                log.warning(f"[STEPDB] epoch={epoch}, step={step}, {step_name} 耗时 {duration:.1f}s (超过阈值 {threshold}s)")
            last_step_time = current_time

        t0 = time.time()
        with torch.cuda.amp.autocast(enabled=self.is_mixed_precision()):
            self.forward(epoch=epoch, step=step, is_training=True)
        log_step_duration("forward")

        t1 = time.time()
        make_optimizer_step = self._manage_optimizer_zero_grad()
        log_step_duration("_manage_optimizer_zero_grad")

        t2 = time.time()
        self.backward(epoch)
        log_step_duration("backward")

        t5 = time.time()
        if self._grad_clip > 0:
            torch.nn.utils.clip_grad_value_(self.parameters(), self._grad_clip)
        log_step_duration("gradient_clipping")

        if make_optimizer_step:
            t6 = time.time()
            self._grad_scale.step(self._optimizer)
            log_step_duration("optimizer_step")

        t7 = time.time()
        if self._lr_scheduler:
            self._do_scheduler_update("_update_lr_scheduler_on", self._lr_scheduler, epoch, batch_size)
        if self._bn_scheduler:
            self._do_scheduler_update("_update_bn_scheduler_on", self._bn_scheduler, epoch, batch_size)
        log_step_duration("scheduler_update")

        self._grad_scale.update()
        self._num_epochs = epoch
        self._num_batches += 1
        self._num_samples += batch_size

        total_step_time = time.time() - step_start_time
        if total_step_time > STEP_TIMEOUT:
            log.warning(f"[STEPDB] epoch={epoch}, step={step}, 总耗时 {total_step_time:.1f}s (超过阈值 {STEP_TIMEOUT}s)")

    def get_current_losses(self):
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                if hasattr(self, name):
                    try:
                        errors_ret[name] = float(getattr(self, name))
                    except:
                        errors_ret[name] = None
        return errors_ret

    def instantiate_optimizers(self, config, cuda_enabled=False):
        optimizer_opt = self.get_from_opt(
            config,
            ["training", "optim", "optimizer"],
            msg_err="优化器需要在训练配置中定义",
        )
        optmizer_cls_name = optimizer_opt.get("class")
        optimizer_cls = getattr(torch.optim, optmizer_cls_name)
        optimizer_params = {}
        if hasattr(optimizer_opt, "params"):
            optimizer_params = optimizer_opt.params
        geo_gate_param_ids = set()
        use_geo = getattr(self, 'use_geo_features', True)
        if use_geo and hasattr(self, 'geo_gate') and self.geo_gate is not None:
            geo_gate_params = list(self.geo_gate.parameters())
            geo_gate_param_ids = set(id(p) for p in geo_gate_params)
            if geo_gate_params:
                base_lr = optimizer_params.get('lr', 0.001)
                geo_gate_lr = base_lr * 10
                other_params = [p for p in self.parameters() if id(p) not in geo_gate_param_ids]
                self._optimizer = optimizer_cls(other_params, **optimizer_params)
                self._optimizer.add_param_group({
                    'params': geo_gate_params,
                    'lr': geo_gate_lr
                })
                log.info(f"[GeoGate] 学习率设置为 base_lr × 10 = {geo_gate_lr}")
        else:
            self._optimizer = optimizer_cls(self.parameters(), **optimizer_params)

        scheduler_opt = self.get_from_opt(config, ["training", "optim", "lr_scheduler"])
        if scheduler_opt:
            update_lr_scheduler_on = config.get('update_lr_scheduler_on')
            if update_lr_scheduler_on:
                self._update_lr_scheduler_on = update_lr_scheduler_on
            scheduler_opt.update_scheduler_on = self._update_lr_scheduler_on
            lr_scheduler = instantiate_scheduler(self._optimizer, scheduler_opt)
            self._add_scheduler("lr_scheduler", lr_scheduler)

        bn_scheduler_opt = self.get_from_opt(config, ["training", "optim", "bn_scheduler"])
        if bn_scheduler_opt:
            update_bn_scheduler_on = config.get('update_bn_scheduler_on')
            if update_bn_scheduler_on:
                self._update_bn_scheduler_on = update_bn_scheduler_on
            bn_scheduler_opt.update_scheduler_on = self._update_bn_scheduler_on
            bn_scheduler = instantiate_bn_scheduler(self, bn_scheduler_opt)
            self._add_scheduler("bn_scheduler", bn_scheduler)

        self._accumulated_gradient_step = self.get_from_opt(config, ["training", "optim", "accumulated_gradient"])
        if self._accumulated_gradient_step:
            if self._accumulated_gradient_step > 1:
                self._accumulated_gradient_count = 0
            else:
                raise Exception("设置时，accumulated_gradient 选项应该是大于 1 的整数")

        self._grad_clip = self.get_from_opt(config, ["training", "optim", "grad_clip"], default_value=-1)

        self._enable_mixed = self.get_from_opt(config, ["training", "enable_mixed"], default_value=False)
        self._enable_mixed = bool(self._enable_mixed)
        if self.is_mixed_precision() and not cuda_enabled:
            log.warning("此设备不支持混合精度，使用默认精度...")
            self._enable_mixed = False
        elif self._enable_mixed and not self._supports_mixed:
            log.warning("此模型不支持混合精度，使用默认精度...")
        elif self.is_mixed_precision():
            log.info("模型将使用混合精度")

        self._grad_scale = torch.cuda.amp.GradScaler(enabled=self.is_mixed_precision())

    def get_regularization_loss(self, regularizer_type="L2", **kwargs):
        loss = 0
        regularizer_cls = RegularizerTypes[regularizer_type.upper()].value
        regularizer = regularizer_cls(self, **kwargs)
        return regularizer.regularized_all_param(loss)

    def get_named_internal_losses(self):
        losses_global = defaultdict(list)

        def search_from_key(modules, losses_global):
            for _, module in modules.items():
                if isinstance(module, BaseInternalLossModule):
                    losses = module.get_internal_losses()
                    for loss_name, loss_value in losses.items():
                        if torch.is_tensor(loss_value):
                            assert loss_value.dim() == 0
                            losses_global[loss_name].append(loss_value)
                        elif isinstance(loss_value, float):
                            losses_global[loss_name].append(torch.tensor(loss_value).to(self.device))
                        else:
                            raise ValueError("不支持的损失值类型: {}".format(loss_value))
                search_from_key(module._modules, losses_global)

        search_from_key(self._modules, losses_global)
        return losses_global

    def collect_internal_losses(self, lambda_weight=1, aggr_func=torch.sum):
        loss_out = 0
        losses = self.get_named_internal_losses()
        for loss_name, loss_values in losses.items():
            if loss_name not in self.loss_names:
                self.loss_names.append(loss_name)
            item_loss = lambda_weight * aggr_func(torch.stack(loss_values))
            loss_out += item_loss
            setattr(self, loss_name, item_loss.item())
        return loss_out

    def get_internal_loss(self):
        loss = 0
        c = 0
        losses = self.get_named_internal_losses()
        for loss_name, loss_values in losses.items():
            loss += torch.mean(torch.stack(loss_values))
            c += 1
        if c == 0:
            return loss
        else:
            return loss / c

    @staticmethod
    def get_metric_loss_and_miner(opt_loss, opt_miner):
        loss = None
        miner = None
        if opt_loss is not None:
            loss = instantiate_loss_or_miner(opt_loss, mode="metric_loss")
        if opt_miner is not None:
            miner = instantiate_loss_or_miner(opt_miner, mode="miner")

        return loss, miner

    def get_spatial_ops(self):
        return self._spatial_ops_dict

    def enable_dropout_in_eval(self):
        def search_from_key(modules):
            for _, m in modules.items():
                if m.__class__.__name__.startswith("Dropout"):
                    m.train()
                search_from_key(m._modules)

        search_from_key(self._modules)

    def get_from_opt(self, opt, keys=[], default_value=None, msg_err=None, silent=True):
        if len(keys) == 0:
            raise Exception("键不应为空")
        value_out = default_value

        def search_with_keys(args, keys, value_out):
            if len(keys) == 0:
                value_out = args
                return value_out
            value = args[keys[0]]
            return search_with_keys(value, keys[1:], value_out)

        try:
            value_out = search_with_keys(opt, keys, value_out)
        except Exception as e:
            if msg_err:
                raise Exception(str(msg_err))
            else:
                if not silent:
                    log.exception(e)
            value_out = default_value
        return value_out

    def get_current_visuals(self):
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def log_optimizers(self):
        colored_print(COLORS.Green, "优化器: {}".format(self._optimizer))
        colored_print(COLORS.Green, "学习率调度器: {}".format(self._lr_scheduler))
        colored_print(COLORS.Green, "批归一化调度器: {}".format(self._bn_scheduler))
        colored_print(COLORS.Green, "累积梯度: {}".format(self._accumulated_gradient_step))

    def to(self, *args, **kwargs):
        super().to(*args, *kwargs)
        if self.optimizer:
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(*args, **kwargs)
        return self

    def verify_data(self, data, forward_only=False):
        missing_keys = []
        required_attributes = self.__REQUIRED_DATA__
        if not forward_only:
            required_attributes += self.__REQUIRED_LABELS__
        for attr in required_attributes:
            if not hasattr(data, attr) or data[attr] is None:
                missing_keys.append(attr)
        if len(missing_keys):
            raise KeyError(
                "数据对象中缺少属性: {}。模型将无法进行前向传播。".format(missing_keys)
            )

    def print_transforms(self):
        message = ""
        for attr in self.__dict__:
            if "transform" in attr:
                message += "{}{} {}= {}\n".format(COLORS.IPurple, attr, COLORS.END_NO_TOKEN, getattr(self, attr))
        print(message)


class BaseInternalLossModule(torch.nn.Module):

    @abstractmethod
    def get_internal_losses(self) -> Dict[str, Any]:
        pass
