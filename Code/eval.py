import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, DictConfig
from torch_points3d.trainer import Trainer
import logging
import os
import sys
import torch

log = logging.getLogger(__name__)


def check_and_process_ply(ply_path, cfg):
    grid_size = cfg.data.get('first_subsampling', 0.2)
    filename = os.path.splitext(os.path.basename(ply_path))[0]

    processed_dir = os.path.join(
        cfg.data.dataroot,
        'treeinstanceloaderfused',
        f'processed_{grid_size}_test'
    )
    processed_pt = os.path.join(processed_dir, f'processed_{filename}.pt')
    test_pt = os.path.join(processed_dir, 'test.pt')

    if os.path.exists(processed_pt) and os.path.exists(test_pt):
        log.info(f"已存在处理好的数据: {processed_pt}")
        try:
            data = torch.load(processed_pt, map_location='cpu')
            if isinstance(data, list):
                data = data[0]
            if hasattr(data, 'geo_feats') and data.geo_feats is not None:
                log.info(f"数据验证通过，geo_feats shape: {data.geo_feats.shape}")
                return False
        except Exception as e:
            log.warning(f"数据验证失败: {e}，将重新处理")

    log.info(f"\n=== 处理 PLY 文件 ===")
    log.info(f"输入: {ply_path}")
    log.info(f"输出目录: {processed_dir}")

    from preprocess_tree_data import process_single_ply

    train_geo_stats_dir = os.path.join(
        cfg.data.dataroot,
        'treeinstanceloaderfused',
        f'processed_{grid_size}'
    )

    process_single_ply(
        ply_path=ply_path,
        output_dir=processed_dir,
        grid_size=grid_size,
        k_neighbors=16,
        train_geo_stats_dir=train_geo_stats_dir,
        use_gpu=True
    )

    log.info(f"处理完成！")
    return True


@hydra.main(config_path="conf", config_name="eval")
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)

    if cfg.pretty_print:
        print(OmegaConf.to_yaml(cfg))

    log.info("=== 运行评估模式 ===")

    if cfg.data.fold and isinstance(cfg.data.fold[0], str) and cfg.data.fold[0].endswith('.ply'):
        ply_path = cfg.data.fold[0]
        log.info(f"检测到 PLY 文件: {ply_path}")

        check_and_process_ply(ply_path, cfg)


    trainer = Trainer(cfg)

    if cfg.data.fold and isinstance(cfg.data.fold[0], str) and cfg.data.fold[0].endswith('.ply'):
        ply_filename = os.path.splitext(os.path.basename(cfg.data.fold[0]))[0]
        from pathlib import Path
        original_output_dir = Path(os.getcwd())
        new_output_dir = original_output_dir.parent / f"{original_output_dir.name}_{ply_filename}"
        if original_output_dir.exists() and original_output_dir != new_output_dir:
            original_output_dir.rename(new_output_dir)
            os.chdir(new_output_dir)
            log.info(f"输出目录已重命名: {new_output_dir.name}")

    if hasattr(trainer._model, 'enable_offset_visualization'):
        trainer._model.enable_offset_visualization(False)

    if hasattr(trainer._model, 'force_clustering'):
        trainer._model.force_clustering(True)
        log.info("已强制启用聚类")

    disable_scorer = cfg.models.get('disable_scorer', False) if hasattr(cfg, 'models') else False
    if disable_scorer and hasattr(trainer._model, '_scorer_type'):
        original_scorer = trainer._model._scorer_type
        trainer._model._scorer_type = None
        log.info(f"已禁用评分网络 ScorerUnet: _scorer_type {original_scorer} → None（改用语义确定性评分）")

    min_cluster_size_override = cfg.models.get('min_cluster_size', None) if hasattr(cfg, 'models') else None
    if min_cluster_size_override is not None and hasattr(trainer._model, 'opt'):
        original_value = trainer._model.opt.get('min_cluster_size', 'NOT SET')
        trainer._model.opt['min_cluster_size'] = min_cluster_size_override
        log.info(f"覆盖 min_cluster_size: {original_value} → {min_cluster_size_override}")

    block_merge_th_override = cfg.models.get('block_merge_th', None) if hasattr(cfg, 'models') else None
    if block_merge_th_override is not None and hasattr(trainer._model, 'opt'):
        original_value = trainer._model.opt.get('block_merge_th', 'NOT SET')
        trainer._model.opt['block_merge_th'] = block_merge_th_override
        log.info(f"覆盖 block_merge_th: {original_value} → {block_merge_th_override}")

    final_merge_threshold_override = cfg.models.get('final_merge_threshold', None) if hasattr(cfg, 'models') else None
    if final_merge_threshold_override is not None and hasattr(trainer._model, 'opt'):
        original_value = trainer._model.opt.get('final_merge_threshold', 'NOT SET')
        trainer._model.opt['final_merge_threshold'] = final_merge_threshold_override
        log.info(f"覆盖 final_merge_threshold: {original_value} → {final_merge_threshold_override}")

    cluster7_params = [

        'cluster7_offset_split_eps',
        'cluster7_offset_min_samples',
        'embed_gate_enabled',
        'embed_gate_block',
        'embed_gate_threshold',
    ]
    if hasattr(cfg, 'models') and hasattr(trainer._model, 'opt'):
        for param_name in cluster7_params:
            param_value = cfg.models.get(param_name, None)
            if param_value is not None:
                original_value = trainer._model.opt.get(param_name, 'NOT SET')
                trainer._model.opt[param_name] = param_value
                log.info(f"覆盖 {param_name}: {original_value} → {param_value}")

        seed_mask_override = cfg.models.get('seed_mask_head', None)
        if seed_mask_override is not None:
            if isinstance(trainer._model.opt.get('seed_mask_head'), DictConfig):
                trainer._model.opt['seed_mask_head'] = OmegaConf.to_container(
                    trainer._model.opt['seed_mask_head'], resolve=True
                )
            elif not isinstance(trainer._model.opt.get('seed_mask_head'), dict):
                trainer._model.opt['seed_mask_head'] = {}
            for k, v in seed_mask_override.items():
                if v is not None:
                    original = trainer._model.opt['seed_mask_head'].get(k, 'NOT SET')
                    trainer._model.opt['seed_mask_head'][k] = v
                    log.info(f"覆盖 seed_mask_head.{k}: {original} → {v}")

    if hasattr(trainer._model, 'force_branch_connecting'):
        trainer._model.force_branch_connecting(True)
        log.info("已强制启用分支连接")

    if hasattr(trainer._model, 'enable_batch_ply_save'):
        trainer._model.enable_batch_ply_save(True)
        log.info("已启用评测 PLY 保存")

    if hasattr(trainer._tracker, 'enable_debug_files'):
        trainer._tracker.enable_debug_files(False)
        log.info("已禁用tracker调试文件保存")

    trainer.eval(stage_name="test")

    GlobalHydra.get_state().clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())
