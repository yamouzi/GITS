import torch
import numpy as np
from plyfile import PlyElement, PlyData

print("加载checkpoint...")
CHECKPOINT_PATH = 'outputs/Gao1/Gao1-Backbone-PAPER-20260427_094532/Backbone-PAPER.pt'
ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu')

from omegaconf import OmegaConf
cfg = OmegaConf.create(ckpt['run_config'])
OmegaConf.resolve(cfg)
model_cfg = cfg.models['Backbone-PAPER']

dataset_props = ckpt.get('dataset_properties', {})
class FakeDataset:
    def __init__(self):
        self.feature_dimension = dataset_props.get('feature_dimension', 4)
        self.num_classes = 2
        self.stuff_classes = [0]

print("创建模型...")
from torch_points3d.models.instance_seg.backbone import Backbone
model = Backbone(model_cfg, 'Backbone', FakeDataset(), None)
model.load_state_dict(ckpt['models']['latest'])
model.eval()

if hasattr(model, 'module1') and model.module1 is not None:
    print("  禁用 module1...")
    model.module1 = None
if hasattr(model, 'module2') and model.module2 is not None:
    print("  禁用 module2...")
    model.module2 = None

from torch_geometric.data import Data

INPUT_PLY = '/path/to/data/AerialTrees/GAO/treeinstanceloaderfused/raw/gaofeng_plot_1_test.ply'
print(f"加载点云: {INPUT_PLY}")

from torch_points3d.models.instance_seg.ply import read_ply
ply = read_ply(INPUT_PLY)
pos = np.vstack([ply['x'], ply['y'], ply['z']]).T

features = np.vstack([ply['x'], ply['y'], ply['z'], ply['intensity']]).T

data = Data()
data.pos = torch.from_numpy(pos).float()
data.x = torch.from_numpy(features).float()
data.y = torch.zeros(len(pos), dtype=torch.long)
data.batch = torch.zeros(len(pos), dtype=torch.long)

from torch_points3d.core.data_transform import GridSampling3D, ShiftVoxels

data = GridSampling3D(size=0.2, mode='last', quantize_coords=True)(data)
data = ShiftVoxels()(data)
data.coords = data.pos.clone()

print(f"  采样后点数: {len(data.pos)}, 特征维度: {data.x.shape[1]}")

print("运行推理...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
with torch.no_grad():
    model.set_input(data, device)
    model.forward(epoch=10)

output = model.output

print("保存语义分割结果...")
out_coords = model.backbone_pos.cpu().numpy()
semantic_pred = torch.max(output.semantic_logits, -1)[1].cpu().numpy()
colors = np.array([[179, 116, 81], [77, 174, 84]], dtype=np.uint8)

ply_arr = np.empty(out_coords.shape[0], dtype=[
    ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
    ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ('pred', 'u1')
])
ply_arr['x'] = out_coords[:, 0]
ply_arr['y'] = out_coords[:, 1]
ply_arr['z'] = out_coords[:, 2]
ply_arr['red'] = colors[semantic_pred, 0]
ply_arr['green'] = colors[semantic_pred, 1]
ply_arr['blue'] = colors[semantic_pred, 2]
ply_arr['pred'] = semantic_pred
PlyData([PlyElement.describe(ply_arr, 'vertex')]).write('output_semantic.ply')
print(f"  完成: output_semantic.ply")

print("保存实例分割结果...")
if output.clusters is not None and len(output.clusters) > 0:
    nms_idx, clusters = output.get_instances()

    instance_labels_out = np.zeros(len(out_coords), dtype=np.int32)
    for inst_id, cluster in enumerate(clusters):
        instance_labels_out[cluster] = inst_id + 1

    num_instances = len(clusters)
    np.random.seed(42)
    instance_colors = np.random.randint(50, 255, size=(num_instances + 1, 3), dtype=np.uint8)
    instance_colors[0] = [179, 116, 81]

    inst_colors = instance_colors[instance_labels_out]

    ply_arr_inst = np.empty(out_coords.shape[0], dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('instance', 'u2'), ('score', 'f4')
    ])
    ply_arr_inst['x'] = out_coords[:, 0]
    ply_arr_inst['y'] = out_coords[:, 1]
    ply_arr_inst['z'] = out_coords[:, 2]
    ply_arr_inst['red'] = inst_colors[:, 0]
    ply_arr_inst['green'] = inst_colors[:, 1]
    ply_arr_inst['blue'] = inst_colors[:, 2]
    ply_arr_inst['instance'] = instance_labels_out
    ply_arr_inst['score'] = 0

    PlyData([PlyElement.describe(ply_arr_inst, 'vertex')]).write('output_instance.ply')
    print(f"  完成: output_instance.ply, 检测到 {num_instances} 个实例")
else:
    print("  没有检测到实例")

print("\n完成！")
