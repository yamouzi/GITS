import os
import copy
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import hydra
import time
import logging

from tqdm.auto import tqdm
import wandb
import numpy as np
import random

from torch_points3d.datasets.dataset_factory import instantiate_dataset
from torch_points3d.models.model_factory import instantiate_model

from torch_points3d.models.base_model import BaseModel
from torch_points3d.datasets.base_dataset import BaseDataset

from torch_points3d.metrics.base_tracker import BaseTracker
from torch_points3d.metrics.colored_tqdm import Coloredtqdm as Ctq
from torch_points3d.metrics.model_checkpoint import ModelCheckpoint

from torch_points3d.utils.colors import COLORS
from torch_points3d.utils.wandb_utils import Wandb
from torch_points3d.visualization import Visualizer

log = logging.getLogger(__name__)


class DDPTrainer:

    def __init__(self, cfg, local_rank, rank, world_size):
        self._local_rank = local_rank
        self._rank = rank
        self._world_size = world_size
        self._is_main_process = (rank == 0)
        self.set_seed(2022)
        self._cfg = cfg
        self._initialize_trainer()

    def _initialize_trainer(self):
        torch.backends.cudnn.enabled = self.enable_cudnn

        if not self.has_training:
            self._cfg.training = self._cfg
            resume = bool(self._cfg.checkpoint_dir)
        else:
            resume = bool(self._cfg.training.checkpoint_dir)

        if self._cfg.training.cuda > -1 and torch.cuda.is_available():
            device = "cuda"
            torch.cuda.set_device(self._local_rank)
        else:
            device = "cpu"
        self._device = torch.device(device)

        if self._is_main_process:
            log.info("DEVICE : {}".format(self._device))
            log.info("Distributed Training: world_size={}, rank={}, local_rank={}".format(
                self._world_size, self._rank, self._local_rank))

        if self.profiling:
            self._cfg.training.num_workers = 0

        if self.wandb_log and self._is_main_process:
            Wandb.launch(self._cfg, self._cfg.training.wandb.public and self.wandb_log)

        self._checkpoint: ModelCheckpoint = ModelCheckpoint(
            self._cfg.training.checkpoint_dir,
            self._cfg.model_name,
            self._cfg.training.weight_name,
            run_config=self._cfg,
            resume=resume,
        )

        if not self._checkpoint.is_empty:
            self._dataset: BaseDataset = instantiate_dataset(self._checkpoint.data_config)
            self._checkpoint._current_override_config = self._cfg
            self._model: BaseModel = self._checkpoint.create_model(
                self._dataset, weight_name=self._cfg.training.weight_name
            )
        else:
            self._dataset: BaseDataset = instantiate_dataset(self._cfg.data)
            self._model: BaseModel = instantiate_model(copy.deepcopy(self._cfg), self._dataset)
            self._model.instantiate_optimizers(self._cfg, "cuda" in device)
            self._model.set_pretrained_weights()

        self._checkpoint.dataset_properties = self._dataset.used_properties

        if self._is_main_process:
            log.info(self._model)

        self._model.log_optimizers()
        if self._is_main_process:
            log.info("Model size = %i", sum(param.numel() for param in self._model.parameters() if param.requires_grad))

        batch_size = getattr(self._cfg, 'batch_size', None)
        if batch_size is None:
            batch_size = self._cfg.training.batch_size
        self._dataset.create_dataloaders(
            self._model,
            batch_size,
            self._cfg.training.shuffle,
            self._cfg.training.num_workers,
            self.precompute_multi_scale,
            distributed=True,
            world_size=self._world_size,
            rank=self._rank,
        )

        if self._is_main_process:
            log.info(self._dataset)

        if self._is_main_process and self.debug:
            self._log_debug_info()

        if self._dataset.train_dataset:
            self._model.verify_data(self._dataset.train_dataset[0])
        else:
            self._model.verify_data(self._dataset.test_dataset[0][0])

        selection_stage = getattr(self._cfg, "selection_stage", "")
        self._checkpoint.selection_stage = self._dataset.resolve_saving_stage(selection_stage)
        self._tracker: BaseTracker = self._dataset.get_tracker(self.wandb_log, self.tensorboard_log)

        if self.wandb_log and self._is_main_process:
            Wandb.launch(self._cfg, not self._cfg.training.wandb.public and self.wandb_log)

        self._model = self._model.to(self._device)

        if self._world_size > 1:
            self._model = DDP(
                self._model,
                device_ids=[self._local_rank],
                output_device=self._local_rank,
                find_unused_parameters=getattr(self._cfg.training, "find_unused_parameters", False)
            )
            if self._is_main_process:
                log.info("Model wrapped with DistributedDataParallel")

        if self.has_visualization:
            self._visualizer = Visualizer(
                self._cfg.visualization, self._dataset.num_batches, self._dataset.batch_size, os.getcwd()
            )

        self._best_f1 = -float('inf')
        self._best_f1_epoch = -1
        self._best_offset_loss = float('inf')
        self._best_offset_loss_epoch = -1
        self._best_test_loss = float('inf')
        self._best_test_loss_epoch = -1

    def train(self):
        self._is_training = True

        for epoch in range(self._checkpoint.start_epoch, self._cfg.training.epochs):
            if self._is_main_process:
                log.info("EPOCH %i / %i", epoch, self._cfg.training.epochs)

            if hasattr(self._dataset.train_dataloader, 'sampler') and \
               isinstance(self._dataset.train_dataloader.sampler, DistributedSampler):
                self._dataset.train_dataloader.sampler.set_epoch(epoch)

            try:
                self._train_epoch(epoch)
            except Exception as e:
                log.error(f"[Rank {self._rank}] 训练 epoch {epoch} 发生错误: {e}")
                if dist.is_initialized():
                    dist.destroy_process_group()
                raise

            try:
                import MinkowskiEngine as ME
                ME.clear_global_coordinate_manager()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self.profiling:
                return 0

            if epoch % self.eval_frequency != 0:
                continue

            if self._dataset.has_val_loader:
                try:
                    self._test_epoch(epoch, "val")
                except Exception as e:
                    log.error(f"[Rank {self._rank}] 验证 epoch {epoch} 发生错误: {e}")
                    if dist.is_initialized():
                        dist.destroy_process_group()
                    raise

            if self._dataset.has_test_loaders:
                try:
                    self._test_epoch(epoch, "test")
                except Exception as e:
                    log.error(f"[Rank {self._rank}] 测试 epoch {epoch} 发生错误: {e}")
                    if dist.is_initialized():
                        dist.destroy_process_group()
                    raise

        if self._checkpoint.start_epoch > self._cfg.training.epochs:
            if self._dataset.has_test_loaders:
                self._test_epoch(epoch, "test")

    def eval(self, stage_name=""):
        self._is_training = False

        epoch = self._checkpoint.start_epoch
        if self._dataset.has_val_loader:
            if not stage_name or stage_name == "val":
                self._test_epoch(epoch, "val")

        if self._dataset.has_test_loaders:
            if not stage_name or stage_name == "test":
                self._test_epoch(epoch, "test")

    def _finalize_epoch(self, epoch):
        self._tracker.finalise(**self.tracker_options)
        if self._is_training:
            metrics = self._tracker.publish(epoch)
            if self._is_main_process:
                model_to_save = self._model.module if hasattr(self._model, 'module') else self._model

                synced_metrics = self._tracker.get_metrics(verbose=True)
                stage_prefix = f"{self._tracker._stage}_"
                synced_loss = synced_metrics.get(f"{stage_prefix}loss", synced_metrics.get("loss", None))
                synced_offset_norm = synced_metrics.get(f"{stage_prefix}offset_norm_loss",
                                                       synced_metrics.get("offset_norm_loss", None))
                synced_offset_dir = synced_metrics.get(f"{stage_prefix}offset_dir_loss",
                                                      synced_metrics.get("offset_dir_loss", None))
                combined_offset = None
                if synced_offset_norm is not None and synced_offset_dir is not None:
                    combined_offset = synced_offset_norm + synced_offset_dir

                loss_improved = synced_loss is not None and synced_loss < self._best_test_loss
                offset_improved = (combined_offset is not None
                                   and combined_offset < self._best_offset_loss)

                if loss_improved:
                    log.info("[TEST] 测试loss改进: %.6f -> %.6f @ epoch %d，保存best_test_loss模型",
                             self._best_test_loss, synced_loss, epoch)
                    self._best_test_loss = synced_loss

                if offset_improved and self._tracker._stage == "test":
                    log.info("[TEST] Offset损失改进: %.6f -> %.6f (norm=%.6f, dir=%.6f) @ epoch %d，保存best_offset_combined模型",
                             self._best_offset_loss, combined_offset, synced_offset_norm, synced_offset_dir, epoch)
                    self._best_offset_loss = combined_offset

                if loss_improved or offset_improved:
                    self._checkpoint.save_best_models_under_current_metrics(
                        model_to_save, metrics, self._tracker.metric_func
                    )

                f1_key = f"{self._tracker._stage}_F1"
                current_f1 = synced_metrics.get(f1_key, None)
                if current_f1 is not None and self.has_visualization and current_f1 > self._best_f1:
                    self._best_f1 = current_f1
                    self._best_f1_epoch = epoch
                    viz_path = os.path.join(os.getcwd(), "viz")
                    best_viz_path = os.path.join(viz_path, "best_f1")
                    if os.path.islink(best_viz_path) or os.path.exists(best_viz_path):
                        os.remove(best_viz_path)
                    epoch_viz_path = os.path.join(viz_path, str(epoch))
                    if os.path.exists(epoch_viz_path):
                        os.symlink(epoch_viz_path, best_viz_path)
                        log.info("New best F1: %.4f @ epoch %d, updated best_f1 symlink", current_f1, epoch)

                if self.wandb_log and self._cfg.training.wandb.public:
                    Wandb.add_file(self._checkpoint.checkpoint_path)
            if self._tracker._stage == "train":
                if self._is_main_process:
                    log.info("Learning rate = %f" % self._get_learning_rate())

    def _get_learning_rate(self):
        model = self._model.module if hasattr(self._model, 'module') else self._model
        for param_group in model.optimizer.param_groups:
            return param_group["lr"]
        return 0.0

    def _train_epoch(self, epoch: int):
        self._model.train()
        self._tracker.reset("train")
        self._visualizer.reset(epoch, "train")
        train_loader = self._dataset.train_dataloader

        iter_data_time = time.time()
        with Ctq(train_loader) as tq_train_loader:
            for i, data in enumerate(tq_train_loader):
                t_data = time.time() - iter_data_time
                iter_start_time = time.time()
                self._model.module.set_input(data, self._device) if hasattr(self._model, 'module') else \
                    self._model.set_input(data, self._device)

                self._optimize_parameters(epoch, i, self._dataset.batch_size)

                with torch.no_grad():
                    self._tracker.track(
                        self._model.module if hasattr(self._model, 'module') else self._model,
                        data=data, **self.tracker_options
                    )

                if self._is_main_process:
                    metrics = self._tracker.get_metrics()
                    tq_train_loader.set_postfix(
                        data_loading=float(t_data),
                        iteration=float(time.time() - iter_start_time),
                        **metrics
                    )
                    if i % 50 == 0:
                        log.info(
                            "[TRAIN] epoch=%d, iter=%d, data_loading=%.3f, iteration=%.3f, %s",
                            epoch,
                            i,
                            float(t_data),
                            float(time.time() - iter_start_time),
                            ", ".join(["%s=%.6f" % (k, v) for k, v in metrics.items()])
                        )

                if self._visualizer.is_active:
                    self._visualizer.save_visuals(
                        (self._model.module if hasattr(self._model, 'module') else self._model).get_current_visuals()
                    )
                    model = self._model.module if hasattr(self._model, 'module') else self._model
                    if hasattr(model, '_dump_visuals') and self._is_main_process:
                        model._dump_visuals(epoch, stage="train")

                iter_data_time = time.time()

                if self.early_break:
                    break

                if self.profiling:
                    if i > self.num_batches:
                        return 0

        self._finalize_epoch(epoch)

    def _optimize_parameters(self, epoch, step, batch_size):
        model = self._model.module if hasattr(self._model, 'module') else self._model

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
        with torch.cuda.amp.autocast(enabled=model.is_mixed_precision()):
            model.forward(epoch=epoch, step=step, is_training=True)
        log_step_duration("forward")

        t1 = time.time()
        make_optimizer_step = model._manage_optimizer_zero_grad()
        log_step_duration("_manage_optimizer_zero_grad")

        t2 = time.time()
        model.backward(epoch)
        log_step_duration("backward")

        t5 = time.time()
        if model._grad_clip > 0:
            torch.nn.utils.clip_grad_value_(model.parameters(), model._grad_clip)
        log_step_duration("gradient_clipping")

        if make_optimizer_step:
            t6 = time.time()
            model._grad_scale.step(model._optimizer)
            model._grad_scale.update()
            log_step_duration("optimizer_step")
            t7 = time.time()
            if model._lr_scheduler:
                model._do_scheduler_update("_update_lr_scheduler_on", model._lr_scheduler, epoch, batch_size)
            if model._bn_scheduler:
                model._do_scheduler_update("_update_bn_scheduler_on", model._bn_scheduler, epoch, batch_size)
            log_step_duration("scheduler_update")

        model._num_epochs = epoch
        model._num_batches += 1
        model._num_samples += batch_size

        total_step_time = time.time() - step_start_time
        if total_step_time > STEP_TIMEOUT:
            log.warning(f"[STEPDB] epoch={epoch}, step={step}, 总耗时 {total_step_time:.1f}s (超过阈值 {STEP_TIMEOUT}s)")

    def _test_epoch(self, epoch, stage_name: str):
        voting_runs = self._cfg.get("voting_runs", 1)
        if stage_name == "test":
            loaders = self._dataset.test_dataloaders
        else:
            loaders = [self._dataset.val_dataloader]

        self._model.eval()
        model = self._model.module if hasattr(self._model, 'module') else self._model

        if self.enable_dropout:
            model.enable_dropout_in_eval()

        for loader in loaders:
            stage_name = loader.dataset.name
            self._tracker.reset(stage_name)
            if self.has_visualization:
                self._visualizer.reset(epoch, stage_name)

            if not self._dataset.has_labels(stage_name) and not self.tracker_options.get(
                "make_submission", False
            ):
                if self._is_main_process:
                    log.warning("No forward will be run on dataset %s." % stage_name)
                continue

            for i in range(voting_runs):
                with Ctq(loader) as tq_loader:
                    for data in tq_loader:
                        with torch.no_grad():
                            model.set_input(data, self._device)
                            with torch.cuda.amp.autocast(enabled=model.is_mixed_precision()):
                                model.forward(epoch=epoch, is_training=False)
                            model._compute_loss(epoch)
                        self._tracker.track(model, data=data, **self.tracker_options)

                        if self._is_main_process:
                            tq_loader.set_postfix(**self._tracker.get_metrics(), color=COLORS.TEST_COLOR)

                        if self.has_visualization and self._visualizer.is_active:
                            self._visualizer.save_visuals(model.get_current_visuals())
                            if hasattr(model, '_dump_visuals') and self._is_main_process:
                                model._dump_visuals(epoch, stage=stage_name)

                        if self.early_break:
                            break

                        if self.profiling:
                            if i > self.num_batches:
                                return 0

            self._finalize_epoch(epoch)
            if self._is_main_process:
                self._tracker.print_summary()
                if hasattr(model, 'get_geo_gate_weights'):
                    model.get_geo_gate_weights()

    def set_seed(self, seed):
        torch.manual_seed(seed + self._rank)
        np.random.seed(seed + self._rank)
        random.seed(seed + self._rank)

    @property
    def early_break(self):
        return getattr(self._cfg.debugging, "early_break", False) and self._is_training

    @property
    def profiling(self):
        return getattr(self._cfg.debugging, "profiling", False)

    @property
    def num_batches(self):
        return getattr(self._cfg.debugging, "num_batches", 50)

    @property
    def enable_cudnn(self):
        return getattr(self._cfg.training, "enable_cudnn", True)

    @property
    def enable_dropout(self):
        return getattr(self._cfg, "enable_dropout", True)

    @property
    def has_visualization(self):
        return getattr(self._cfg, "visualization", False)

    @property
    def has_tensorboard(self):
        return getattr(self._cfg.training, "tensorboard", False)

    @property
    def has_training(self):
        return getattr(self._cfg, "training", None)

    @property
    def precompute_multi_scale(self):
        model = self._model.module if hasattr(self._model, 'module') else self._model
        return model.conv_type == "PARTIAL_DENSE" and getattr(self._cfg.training, "precompute_multi_scale", False)

    @property
    def wandb_log(self):
        if getattr(self._cfg.training, "wandb", False):
            return getattr(self._cfg.training.wandb, "log", False)
        else:
            return False

    @property
    def tensorboard_log(self):
        if self.has_tensorboard:
            return getattr(self._cfg.training.tensorboard, "log", False)
        else:
            return False

    @property
    def tracker_options(self):
        return self._cfg.get("tracker_options", {})

    @property
    def eval_frequency(self):
        return self._cfg.get("eval_frequency", 1)

    @property
    def debug(self):
        return getattr(self._cfg, "debug", False)

    def _log_debug_info(self):
        log.info("=" * 60)
        log.info("实例分割调试信息")
        log.info("=" * 60)

        log.info("[数据集信息]")
        log.info("  数据集路径: %s", getattr(self._cfg.data, 'dataroot', 'N/A'))
        log.info("  数据集类: %s", getattr(self._cfg.data, 'class', 'N/A'))
        log.info("  训练集大小: %s", len(self._dataset.train_dataset) if self._dataset.train_dataset else 0)
        log.info("  测试集大小: %s", len(self._dataset.test_dataset) if self._dataset.test_dataset else 0)
        log.info("  验证集大小: %s", len(self._dataset.val_dataset) if self._dataset.val_dataset else 0)

        log.info("[模型配置]")
        model = self._model.module if hasattr(self._model, 'module') else self._model
        if hasattr(model, 'opt'):
            opt = model.opt
            log.info("  cluster_type: %s", getattr(opt, 'cluster_type', 'N/A'))
            log.info("  embed_dim: %s", getattr(opt, 'embed_dim', 'N/A'))
            log.info("  bandwidth: %s", getattr(opt, 'bandwidth', 'N/A'))
            log.info("  prepare_epoch: %s", getattr(opt, 'prepare_epoch', 'N/A'))
            log.info("  use_score_net: %s", getattr(opt, 'use_score_net', 'N/A'))
            log.info("  min_iou_threshold: %s", getattr(opt, 'min_iou_threshold', 'N/A'))
            log.info("  max_iou_threshold: %s", getattr(opt, 'max_iou_threshold', 'N/A'))

        log.info("[模块状态]")
        log.info("  module2 (GlobalFeatureLearning): %s", "启用" if model.module2 else "禁用")
        log.info("  module1 (PositionalFeatureEnhancing): %s", "启用" if model.module1 else "禁用")

        if hasattr(model, 'opt') and hasattr(model.opt, 'loss_weights'):
            log.info("[损失权重]")
            for key, val in model.opt.loss_weights.items():
                log.info("  %s: %s", key, val)

        log.info("=" * 60)
