import argparse
import os
import sys
import torch
import numpy as np
import logging
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch_points3d.models.instance_seg.backbone import Backbone
from torch_points3d.models.instance_seg.ply import read_ply, write_ply
from torch_points3d.core.data_transform import (
    GridSampling3D, XYZRelaFeature, XYZFeature, AddFeatsByKeys,
    ComputeGeoFeatures, NormalizeGeoFeatures,
    SaveOriginalPosId
)
from torch_geometric.transforms import Center
from torch_geometric.data import Data
from omegaconf import OmegaConf
import torch_points3d.core.data_transform as cT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

COLORS = np.array([
    [179, 116, 81],
    [139, 69, 19],
    [34, 139, 34],
], dtype=np.uint8)


def load_checkpoint_config(checkpoint_dir, weight_name='latest'):
    config_path = os.path.join(checkpoint_dir, '.hydra', 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    cfg = OmegaConf.load(config_path)

    checkpoint_name = cfg.get('model_name', 'Backbone-PAPER')
    checkpoint_path = os.path.join(checkpoint_dir, f"{checkpoint_name}.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint不存在: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    log.info(f"加载checkpoint: {checkpoint_path}")
    log.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

    model_cfg = cfg.models.get(checkpoint_name)
    if model_cfg is None:
        raise ValueError(f"配置中未找到模型: {checkpoint_name}")

    geo_stats = load_geo_normalization_stats(cfg)

    class FakeDataset:
        def __init__(self, feature_dim, num_classes):
            self.feature_dimension = feature_dim
            self.num_classes = num_classes
            self.stuff_classes = [0]

    feature_dim = 4
    num_classes = 3

    fake_dataset = FakeDataset(feature_dim, num_classes)

    model = Backbone(model_cfg, fake_dataset, None)

    weight_key = f"best_{weight_name}" if weight_name != 'latest' else 'latest'
    if weight_key not in checkpoint['models']:
        weight_key = 'latest'

    model.load_state_dict(checkpoint['models'][weight_key], strict=False)
    model.eval()
    log.info(f"模型权重: {weight_key}")

    return model, cfg, geo_stats


def load_geo_normalization_stats(cfg):
    dataroot = cfg.data.get('dataroot', '')
    grid_size = cfg.data.get('first_subsampling', 0.2)

    train_data_path = os.path.join(
        dataroot,
        'treeinstanceloaderfused',
        f'processed_{grid_size}',
        'train.pt'
    )

    if os.path.exists(train_data_path):
        try:
            train_data = torch.load(train_data_path, map_location='cpu')
            if isinstance(train_data, list) and len(train_data) > 0:
                sample = train_data[0]
                if hasattr(sample, 'geo_mean') and hasattr(sample, 'geo_std'):
                    log.info(f"加载训练集几何特征归一化参数:")
                    log.info(f"  geo_mean: {sample.geo_mean}")
                    log.info(f"  geo_std: {sample.geo_std}")
                    return (sample.geo_mean.clone(), sample.geo_std.clone())
        except Exception as e:
            log.warning(f"加载训练数据失败: {e}")

    test_data_path = os.path.join(
        dataroot,
        'treeinstanceloaderfused',
        f'processed_{grid_size}',
        'test.pt'
    )

    if os.path.exists(test_data_path):
        try:
            test_data = torch.load(test_data_path, map_location='cpu')
            if isinstance(test_data, list) and len(test_data) > 0:
                sample = test_data[0]
                if hasattr(sample, 'geo_mean') and hasattr(sample, 'geo_std'):
                    log.info(f"从测试数据加载归一化参数:")
                    log.info(f"  geo_mean: {sample.geo_mean}")
                    log.info(f"  geo_std: {sample.geo_std}")
                    return (sample.geo_mean.clone(), sample.geo_std.clone())
        except Exception as e:
            log.warning(f"加载测试数据失败: {e}")

    log.warning("未找到预计算的几何特征归一化参数，将使用样本自身统计量")
    return None


def load_ply_file(ply_path):
    data = read_ply(ply_path)

    pos = np.vstack([data['x'], data['y'], data['z']]).T.astype(np.float32)

    result = {'pos': torch.from_numpy(pos)}

    if 'semantic_seg' in data.dtype.names:
        y = data['semantic_seg'].astype(np.int64) - 1
        result['y'] = torch.from_numpy(y)

    if 'treeID' in data.dtype.names:
        instance_labels = data['treeID'].astype(np.int64)
        result['instance_labels'] = torch.from_numpy(instance_labels)

    log.info(f"加载点云: {ply_path}")
    log.info(f"点数: {pos.shape[0]}")

    return result


def preprocess_single_data(data_dict, cfg, geo_stats=None):
    grid_size = cfg.data.get('first_subsampling', 0.2)

    data = Data(pos=data_dict['pos'])

    if 'y' in data_dict:
        data.y = data_dict['y']
    else:
        data.y = torch.zeros(data.pos.shape[0], dtype=torch.long)

    if 'instance_labels' in data_dict:
        data.instance_labels = data_dict['instance_labels']
        data.instance_mask = data_dict['instance_labels'] != 0
    else:
        data.instance_labels = torch.zeros(data.pos.shape[0], dtype=torch.long)
        data.instance_mask = torch.zeros(data.pos.shape[0], dtype=torch.bool)

    data.num_raw_points = data.pos.shape[0]
    data.raw_pos = data.pos.clone()

    transform = SaveOriginalPosId()
    data = transform(data)

    sampler = GridSampling3D(size=grid_size, mode='last')
    data = sampler(data)

    log.info(f"网格采样后点数: {data.pos.shape[0]}")

    xyz_rela = XYZRelaFeature(add_x=True, add_y=True, add_z=True)
    data = xyz_rela(data)

    xyz_feat = XYZFeature(add_x=False, add_y=False, add_z=True)
    data = xyz_feat(data)

    add_feats = AddFeatsByKeys(
        list_add_to_x=[True, True, True, True],
        feat_names=['pos_x_rela', 'pos_y_rela', 'pos_z_rela', 'pos_z'],
        delete_feats=[True, True, True, True]
    )
    data = add_feats(data)

    geo_compute = ComputeGeoFeatures(k=16, enabled=True, num_feats=3)
    data = geo_compute(data)

    if geo_stats is not None:
        data.geo_mean, data.geo_std = geo_stats
    norm_geo = NormalizeGeoFeatures(mode='global', enabled=True)
    data = norm_geo(data)

    center = Center()
    data = center(data)

    sampler_final = GridSampling3D(size=grid_size, quantize_coords=True, mode='last')
    data = sampler_final(data)

    data.coords = data.pos.clone()
    data.center_label = torch.zeros(3)
    data.vote_label = torch.zeros(data.pos.shape[0], 3)
    data.instance_scale = torch.ones(1)

    return data


def segment_into_cylinders(data, cfg):
    radius = cfg.data.get('radius', 8)
    grid_size = cfg.data.get('first_subsampling', 0.2)

    grid_sampler = GridSampling3D(size=grid_size, mode='last')
    low_res_data = grid_sampler(data.clone())

    centers = low_res_data.pos
    log.info(f"场景分割中心点数: {centers.shape[0]}")

    cylinder_sampler = cT.GridCylinderSampling(radius, radius, center=False)

    data_list = [data.clone()]
    spheres = cylinder_sampler(data_list)

    log.info(f"分割为 {len(spheres)} 个圆柱区域")

    return spheres


def run_inference_on_sphere(model, sphere, device):
    sphere = sphere.to(device)

    with torch.no_grad():
        model.set_input(sphere, device)

        model.forward(epoch=100, is_training=False)

        output = model.output

        semantic_pred = output.semantic_logits.argmax(dim=1)

        instance_pred = torch.zeros(sphere.pos.shape[0], dtype=torch.long, device=device)
        if hasattr(output, 'clusters') and output.clusters:
            for inst_id, cluster in enumerate(output.clusters):
                instance_pred[cluster] = inst_id + 1

    return semantic_pred.cpu(), instance_pred.cpu(), sphere.origin_id.cpu()


def merge_predictions(all_preds, num_points):
    semantic_votes = torch.zeros((num_points, 3), dtype=torch.float)
    semantic_counts = torch.zeros(num_points, dtype=torch.long)

    instance_preds = {}

    for semantic_pred, instance_pred, origin_id in all_preds:
        for c in range(3):
            mask = semantic_pred == c
            semantic_votes[origin_id[mask], c] += 1
        semantic_counts[origin_id] += 1

    merged_semantic = semantic_votes.argmax(dim=1)

    merged_instance = torch.zeros(num_points, dtype=torch.long)
    max_inst = 0
    for semantic_pred, instance_pred, origin_id in all_preds:
        valid_mask = instance_pred > 0
        merged_instance[origin_id[valid_mask]] = instance_pred[valid_mask] + max_inst
        if instance_pred.max() > 0:
            max_inst += instance_pred.max()

    log.info(f"合并预测完成，检测到实例数: {merged_instance.max().item()}")

    return merged_semantic, merged_instance


def save_results(output_dir, input_filename, raw_pos, semantic_pred, instance_pred):
    os.makedirs(output_dir, exist_ok=True)

    semantic_colors = COLORS[semantic_pred.numpy()]

    semantic_ply = np.empty(raw_pos.shape[0], dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('semantic_label', 'i4')
    ])
    semantic_ply['x'] = raw_pos[:, 0].numpy()
    semantic_ply['y'] = raw_pos[:, 1].numpy()
    semantic_ply['z'] = raw_pos[:, 2].numpy()
    semantic_ply['red'] = semantic_colors[:, 0]
    semantic_ply['green'] = semantic_colors[:, 1]
    semantic_ply['blue'] = semantic_colors[:, 2]
    semantic_ply['semantic_label'] = semantic_pred.numpy()

    semantic_path = os.path.join(output_dir, f"{input_filename}_semantic.ply")
    write_ply(semantic_path, [semantic_ply])
    log.info(f"语义预测已保存: {semantic_path}")

    num_instances = instance_pred.max().item()
    np.random.seed(42)
    instance_colors = np.random.randint(50, 255, size=(num_instances + 1, 3), dtype=np.uint8)
    instance_colors[0] = [179, 116, 81]

    instance_ply = np.empty(raw_pos.shape[0], dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('instance_id', 'i4')
    ])
    instance_ply['x'] = raw_pos[:, 0].numpy()
    instance_ply['y'] = raw_pos[:, 1].numpy()
    instance_ply['z'] = raw_pos[:, 2].numpy()
    instance_ply['red'] = instance_colors[instance_pred.numpy(), 0]
    instance_ply['green'] = instance_colors[instance_pred.numpy(), 1]
    instance_ply['blue'] = instance_colors[instance_pred.numpy(), 2]
    instance_ply['instance_id'] = instance_pred.numpy()

    instance_path = os.path.join(output_dir, f"{input_filename}_instance.ply")
    write_ply(instance_path, [instance_ply])
    log.info(f"实例预测已保存: {instance_path}")

    log.info("\n=== 预测统计 ===")
    total_points = raw_pos.shape[0]
    for i, name in enumerate(['non-tree', 'wood', 'leaf']):
        count = (semantic_pred == i).sum().item()
        log.info(f"  {name}: {count} 点 ({100*count/total_points:.2f}%)")
    log.info(f"\n检测到树木实例数: {num_instances}")


def main():
    parser = argparse.ArgumentParser(description='树木实例分割推理')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint目录路径')
    parser.add_argument('--input', type=str, required=True,
                        help='输入PLY文件路径')
    parser.add_argument('--output', type=str, default='./inference_results',
                        help='输出目录')
    parser.add_argument('--weight', type=str, default='latest',
                        help='权重名称: latest, best_miou, best_F1等')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='运行设备')

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        log.error(f"Checkpoint目录不存在: {args.checkpoint}")
        return 1
    if not os.path.exists(args.input):
        log.error(f"输入文件不存在: {args.input}")
        return 1

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log.info(f"使用设备: {device}")

    log.info("\n=== 加载模型 ===")
    model, cfg, geo_stats = load_checkpoint_config(args.checkpoint, args.weight)
    model = model.to(device)

    log.info("\n=== 加载点云 ===")
    data_dict = load_ply_file(args.input)

    log.info("\n=== 预处理 ===")
    data = preprocess_single_data(data_dict, cfg, geo_stats)

    num_points = data.pos.shape[0]
    radius = cfg.data.get('radius', 8)

    scene_size = (data.pos.max(dim=0)[0] - data.pos.min(dim=0)[0]).max().item()
    log.info(f"场景大小: {scene_size:.2f}m")

    if scene_size > radius * 2 and num_points > 100000:
        log.info("\n=== 场景分割 ===")
        spheres = segment_into_cylinders(data, cfg)

        all_preds = []
        for sphere in tqdm(spheres, desc="推理中"):
            pred = run_inference_on_sphere(model, sphere, device)
            all_preds.append(pred)

        log.info("\n=== 合并预测 ===")
        semantic_pred, instance_pred = merge_predictions(all_preds, data.num_raw_points)
    else:
        log.info("\n=== 运行推理 ===")
        data = data.to(device)
        semantic_pred, instance_pred, origin_id = run_inference_on_sphere(model, data, device)
        semantic_pred = semantic_pred[data.origin_id] if data.origin_id is not None else semantic_pred
        instance_pred = instance_pred[data.origin_id] if data.origin_id is not None else instance_pred

    log.info("\n=== 保存结果 ===")
    input_filename = os.path.splitext(os.path.basename(args.input))[0]
    save_results(args.output, input_filename, data_dict['pos'], semantic_pred, instance_pred)

    log.info("\n推理完成！")
    return 0


if __name__ == '__main__':
    sys.exit(main())
