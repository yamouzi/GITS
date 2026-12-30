from typing import Any, Dict, List, Optional, Tuple, Union
import os
import torch
import logging
import copy
import glob
import shutil
from omegaconf import OmegaConf
from omegaconf import DictConfig

from torch_points3d.models import model_interface
from torch_points3d.utils.colors import COLORS, colored_print
from torch_points3d.core.schedulers.lr_schedulers import instantiate_scheduler
from torch_points3d.core.schedulers.bn_schedulers import instantiate_bn_scheduler
from torch_points3d.models.model_factory import instantiate_model

log = logging.getLogger(__name__)


class Checkpoint:
    _LATEST = "latest"

    def __init__(self, checkpoint_file: str, save_every_iter: bool = True):
        self._check_path = checkpoint_file
        self._filled = False
        self.run_config: Optional[Dict] = None
        self.models: Dict[str, Any] = {}
        self.stats: Dict[str, List[Any]] = {"train": [], "test": [], "val": []}
        self.optimizer: Optional[Tuple[str, Any]] = None
        self.schedulers: Dict[str, Any] = {}
        self.dataset_properties: Dict = {}

    def save_objects(self, models_to_save: Dict[str, Any], stage, current_stat, optimizer, schedulers, **kwargs):
        self.models = models_to_save
        self.optimizer = (optimizer.__class__.__name__, optimizer.state_dict())
        self.schedulers = {
            scheduler_name: [scheduler.scheduler_opt, scheduler.state_dict()]
            for scheduler_name, scheduler in schedulers.items()
        }
        to_save = kwargs
        for key, value in self.__dict__.items():
            if not key.startswith("_"):

                to_save[key] = value
        torch.save(to_save, self.path)

    @property
    def path(self):
        return self._check_path

    @staticmethod
    def load(checkpoint_dir: str, checkpoint_name: str, run_config: Any, strict=False, resume=True):
        checkpoint_file = os.path.join(checkpoint_dir, checkpoint_name) + ".pt"
        if not os.path.exists(checkpoint_file):
            ckp = Checkpoint(checkpoint_file)
            if strict or resume:
                available_checkpoints = glob.glob(os.path.join(checkpoint_dir, "*.pt"))
                message = "The provided path {} didn't contain the checkpoint_file {}".format(
                    checkpoint_dir, checkpoint_name + ".pt"
                )
                if available_checkpoints:
                    message += "\nDid you mean {}?".format(os.path.basename(available_checkpoints[0]))
                raise ValueError(message)
            ckp.run_config = run_config
            return ckp
        else:
            chkp_name = os.path.basename(checkpoint_file)
            if resume:
                shutil.copyfile(
                    checkpoint_file, chkp_name
                )
            ckp = Checkpoint(chkp_name)
            log.info("Loading checkpoint from {}".format(checkpoint_file))
            objects = torch.load(checkpoint_file, map_location="cpu")
            for key, value in objects.items():
                setattr(ckp, key, value)

            ckp._filled = True
        return ckp

    @property
    def is_empty(self):
        return not self._filled

    def load_optim_sched(self, model, load_state=True):
        if not self.is_empty:
            optimizer_config = self.optimizer
            optimizer_cls = getattr(torch.optim, optimizer_config[0])
            optimizer_params = OmegaConf.create(self.run_config).training.optim.optimizer.params
            model.optimizer = optimizer_cls(model.parameters(), **optimizer_params)

            schedulers_out = {}
            schedulers_config = self.schedulers
            for scheduler_type, (scheduler_opt, scheduler_state) in schedulers_config.items():
                if scheduler_type == "lr_scheduler":
                    optimizer = model.optimizer
                    scheduler = instantiate_scheduler(optimizer, OmegaConf.create(scheduler_opt))
                    if load_state:
                        scheduler.load_state_dict(scheduler_state)
                    schedulers_out["lr_scheduler"] = scheduler

                elif scheduler_type == "bn_scheduler":
                    scheduler = instantiate_bn_scheduler(model, OmegaConf.create(scheduler_opt))
                    if load_state:
                        scheduler.load_state_dict(scheduler_state)
                    schedulers_out["bn_scheduler"] = scheduler

            model.schedulers = schedulers_out
            if load_state:
                try:
                    model.optimizer.load_state_dict(optimizer_config[1])
                except (ValueError, KeyError, RuntimeError) as e:
                    log.warning(f"优化器状态不匹配（模型参数组已改变）: {e}")
                    log.warning("将使用重新初始化的优化器继续训练")

            run_config = OmegaConf.create(self.run_config)
            enable_mixed = False
            if hasattr(run_config, 'training') and hasattr(run_config.training, 'enable_mixed'):
                enable_mixed = bool(run_config.training.enable_mixed)
            if hasattr(model, '_supports_mixed') and model._supports_mixed and enable_mixed:
                model._enable_mixed = True
                model._grad_scale = torch.cuda.amp.GradScaler(enabled=True)
                log.info("从检查点恢复：模型将使用混合精度训练")
            else:
                model._enable_mixed = False
                model._grad_scale = torch.cuda.amp.GradScaler(enabled=False)

    def get_state_dict(self, weight_name):
        if not self.is_empty:
            try:
                models = self.models
                keys = [key.replace("best_", "") for key in models.keys()]
                log.info("Available weights : {}".format(keys))
                try:
                    key_name = "best_{}".format(weight_name)
                    model = models[key_name]
                    log.info("Model loaded from {}:{}.".format(self._check_path, key_name))
                    return model
                except:
                    key_name = Checkpoint._LATEST
                    model = models[Checkpoint._LATEST]
                    log.info("Model loaded from {}:{}".format(self._check_path, key_name))
                    return model
            except:
                raise Exception("This weight name isn't within the checkpoint ")


class ModelCheckpoint(object):

    def __init__(
        self,
        load_dir: str,
        check_name: str,
        selection_stage: str,
        run_config: DictConfig = DictConfig({}),
        resume=False,
        strict=False,
    ):
        rc = OmegaConf.to_container(copy.deepcopy(run_config))
        self._checkpoint = Checkpoint.load(load_dir, check_name, run_config=rc, strict=strict, resume=resume)
        self._checkpoint.run_config['data']['fold'] = run_config.data.fold
        self._resume = resume
        self._selection_stage = selection_stage

    def create_model(self, dataset, weight_name=Checkpoint._LATEST):
        if not self.is_empty:
            run_config = copy.deepcopy(self._checkpoint.run_config)
            current_cfg = getattr(self, '_current_override_config', None)
            log.info(f"[Checkpoint Override] current_cfg={current_cfg is not None}")
            if current_cfg is not None:
                _model_name = getattr(current_cfg, 'model_name', None)
                log.info(f"[Checkpoint Override] model_name={_model_name}")
                _model_cfg = None
                if hasattr(current_cfg, 'models'):
                    if _model_name and hasattr(current_cfg.models, _model_name):
                        _model_cfg = getattr(current_cfg.models, _model_name)
                        log.info(f"[Checkpoint Override] found models.{_model_name}, feature_start_epoch={getattr(_model_cfg, 'feature_start_epoch', 'NOT FOUND')}")
                    elif hasattr(current_cfg.models, 'Backbone'):
                        _model_cfg = current_cfg.models.Backbone
                        log.info(f"[Checkpoint Override] found models.Backbone, feature_start_epoch={getattr(_model_cfg, 'feature_start_epoch', 'NOT FOUND')}")
                if _model_cfg is not None:
                    _models_rc = run_config.get('models')
                    _target_model = _model_name if _model_name else 'Backbone'
                    if _models_rc is not None and _target_model in _models_rc:
                        _target_rc = _models_rc[_target_model]
                        for key in ['feature_start_epoch', 'prepare_epoch', 'branch_connect_start_epoch',
                                    'use_mask_filter_score_feature_start_epoch', 'cal_iou_based_on_mask_start_epoch']:
                            if hasattr(_model_cfg, key):
                                new_val = getattr(_model_cfg, key)
                                _target_rc[key] = new_val
                                log.info(f"[Checkpoint Override] models.{_target_model}.{key}: overriding with {new_val}")
                    else:
                        log.warning(f"[Checkpoint Override] run_config中未找到models.{_target_model}，跳过覆盖")
            model = instantiate_model(OmegaConf.create(run_config), dataset)
            if hasattr(self._checkpoint, "model_props"):
                for k, v in self._checkpoint.model_props.items():
                    setattr(model, k, v)
                delattr(self._checkpoint, "model_props")
            self._initialize_model(model, weight_name)
            return model
        else:
            raise ValueError("Checkpoint is empty")

    @property
    def start_epoch(self):
        if self._resume:
            return self.get_starting_epoch()
        else:
            return 1

    @property
    def run_config(self):
        return OmegaConf.create(self._checkpoint.run_config)

    @property
    def data_config(self):
        return OmegaConf.create(self._checkpoint.run_config).data

    @property
    def selection_stage(self):
        return self._selection_stage

    @selection_stage.setter
    def selection_stage(self, value):
        self._selection_stage = value

    @property
    def is_empty(self):
        return self._checkpoint.is_empty

    @property
    def checkpoint_path(self):
        return self._checkpoint.path

    @property
    def dataset_properties(self) -> Dict:
        return self._checkpoint.dataset_properties

    @dataset_properties.setter
    def dataset_properties(self, dataset_properties: Union[Dict[str, Any], Dict]):
        self._checkpoint.dataset_properties = dataset_properties

    def get_starting_epoch(self):
        return len(self._checkpoint.stats["train"]) + 1

    def _initialize_model(self, model: model_interface.CheckpointInterface, weight_name):
        if not self._checkpoint.is_empty:
            state_dict = self._checkpoint.get_state_dict(weight_name)
            model.load_state_dict(state_dict, strict=False)
            self._checkpoint.load_optim_sched(model, load_state=self._resume)

    def find_func_from_metric_name(self, metric_name, default_metrics_func):
        for token_name, func in default_metrics_func.items():
            if token_name in metric_name:
                return func
        raise Exception(
            'The metric name {} doesn t have a func to measure which one is best in {}. Example: For best_train_iou, {{"iou":max}}'.format(
                metric_name, default_metrics_func
            )
        )

    def save_best_models_under_current_metrics(
        self, model: model_interface.CheckpointInterface, metrics_holder: dict, metric_func_dict: dict, **kwargs
    ):
        metrics = metrics_holder["current_metrics"]
        stage = metrics_holder["stage"]
        epoch = metrics_holder["epoch"]

        stats = self._checkpoint.stats
        state_dict = copy.deepcopy(model.state_dict())

        current_stat = {}
        current_stat["epoch"] = epoch

        models_to_save = self._checkpoint.models
        if stage not in stats:
            stats[stage] = []

        if stage == "train":
            models_to_save[Checkpoint._LATEST] = state_dict
        else:
            if len(stats[stage]) > 0:
                latest_stats = stats[stage][-1]

                msg = ""
                improved_metric = 0

                for metric_name, current_metric_value in metrics.items():
                    current_stat[metric_name] = current_metric_value

                    metric_func = self.find_func_from_metric_name(metric_name, metric_func_dict)
                    best_metric_from_stats = latest_stats.get("best_{}".format(metric_name), current_metric_value)
                    best_value = metric_func(best_metric_from_stats, current_metric_value)
                    current_stat["best_{}".format(metric_name)] = best_value

                    if (self._selection_stage == stage) and (
                        current_metric_value == best_value
                    ):
                        models_to_save["best_{}".format(metric_name)] = state_dict

                        msg += "{}: {} -> {}, ".format(metric_name, best_metric_from_stats, best_value)
                        improved_metric += 1

                if improved_metric > 0:
                    colored_print(COLORS.VAL_COLOR, msg[:-2])
            else:
                for metric_name, metric_value in metrics.items():
                    current_stat[metric_name] = metric_value
                    current_stat["best_{}".format(metric_name)] = metric_value
                    models_to_save["best_{}".format(metric_name)] = state_dict

        kwargs["model_props"] = {
            "num_epochs": model.num_epochs,
            "num_batches": model.num_batches,
            "num_samples": model.num_samples,
        }

        self._checkpoint.stats[stage].append(current_stat)
        self._checkpoint.save_objects(models_to_save, stage, current_stat, model.optimizer, model.schedulers, **kwargs)

    def validate(self, dataset_config):
        if dataset_config is not None:
            for k, v in dataset_config.items():
                self.data_config[k] = v
        try:
            instantiate_model(OmegaConf.create(self.run_config), self.data_config)
        except:
            return False

        return True
