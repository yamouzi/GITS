#!/usr/bin/env python

import os, sys, glob, torch, numpy as np, argparse
import random
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.transforms import Compose
from torch_geometric.nn import knn_graph
from torch_points3d.modules.KPConv.plyutils import read_ply
import torch_points3d.core.data_transform as cT
from sklearn.neighbors import NearestNeighbors
import open3d as o3d


DEFAULT_DATA_ROOT = "/path/to/data/RMIT/treeinstanceloaderfused"
GRID_SIZE = 0.2
K_NEIGHBORS = 16
KEEP_INSTANCE = True
BATCH_SIZE = 10000

SEMANTIC_FIELD_ALIASES = ['semantic_seg', 'scalar_Classification', 'Classification', 'class', 'label']
INSTANCE_FIELD_ALIASES = ['treeID', 'scalar_treeID', 'instanceID', 'instance_id', 'TreeID', 'InstanceID']

def auto_detect_field(data, aliases):
    field_names = data.dtype.names if hasattr(data.dtype, 'names') else []
    for alias in aliases:
        if alias in field_names:
            return alias
    return None

def compute_geometry_features_gpu(pos, k=16, device='cuda', verbose=False):
    if isinstance(pos, np.ndarray):
        pos_tensor = torch.from_numpy(pos).float().to(device)
        pos_np = pos
    else:
        pos_tensor = pos.float().to(device) if pos.device.type != device else pos.float()
        pos_np = pos_tensor.cpu().numpy()

    N = pos_tensor.shape[0]
    k = min(k, N - 1)
    if verbose:
        print(f"  GPU计算几何特征... (点数: {N}, k: {k})")

    edge_index = knn_graph(pos_tensor, k=k, flow='source_to_target')
    src, dst = edge_index[0], edge_index[1]
    dists = torch.norm(pos_tensor[src] - pos_tensor[dst], dim=1)

    avg_knn_dist = torch.zeros(N, device=device)
    avg_knn_dist.scatter_add_(0, dst, dists)
    counts = torch.zeros(N, device=device).scatter_add_(0, dst, torch.ones_like(dists, dtype=torch.float))
    avg_knn_dist = avg_knn_dist / counts.clamp(min=1)
    density = 1.0 / (avg_knn_dist + 1e-6)

    if verbose:
        print("  计算法向量...")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pos_np)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=k))
    normals_np = np.asarray(pcd.normals)
    normal_h = np.sqrt(normals_np[:, 0]**2 + normals_np[:, 1]**2)

    src_np = src.cpu().numpy().astype(np.int64)
    dst_np = dst.cpu().numpy().astype(np.int64)

    if verbose:
        print("  计算局部曲率和Z变化...")
    sort_idx = np.argsort(dst_np)
    dst_sorted = dst_np[sort_idx]
    src_sorted = src_np[sort_idx]

    _, start_idx = np.unique(dst_sorted, return_index=True)
    start_idx = np.append(start_idx, len(dst_sorted))

    local_curv = np.zeros(N)
    local_z = np.zeros(N)

    for i in range(N):
        s, e = start_idx[i], start_idx[i+1]
        if s < e:
            nei = src_sorted[s:e]
            local_curv[i] = np.linalg.norm(normals_np[nei] - normals_np[i], axis=1).mean()
            local_z[i] = np.std(pos_np[nei, 2])

    k2 = min(32, N - 1)
    if verbose:
        print(f"  计算 z_std(k={k2})...")
    edge2 = knn_graph(pos_tensor, k=k2, flow='source_to_target')
    src2, dst2 = edge2[0], edge2[1]
    z = pos_tensor[:, 2]
    cnt2 = torch.zeros(N, device=device).scatter_add_(0, dst2, torch.ones_like(z[src2]))
    sum_z = torch.zeros(N, device=device).scatter_add_(0, dst2, z[src2])
    sum_z2 = torch.zeros(N, device=device).scatter_add_(0, dst2, z[src2] ** 2)
    mean_z = sum_z / cnt2.clamp(min=1)
    var_z = (sum_z2 / cnt2.clamp(min=1) - mean_z ** 2).clamp(min=0)
    zstd32 = torch.sqrt(var_z).cpu().numpy()

    eps = 1e-6
    density_np = density.cpu().numpy() if isinstance(density, torch.Tensor) else density
    f1 = density_np / (local_z + eps)
    f2 = zstd32
    f3 = normal_h * local_z / (local_curv + eps)

    return {
        'f1': f1.astype(np.float32),
        'f2': f2.astype(np.float32),
        'f3': f3.astype(np.float32),
    }

def compute_geometry_features(pos, k=16, verbose=False, use_gpu=True, batch_size=None):
    N = len(pos)

    if use_gpu and torch.cuda.is_available():
        try:
            return compute_geometry_features_gpu(pos, k=k, device='cuda', verbose=verbose)
        except Exception as e:
            if verbose:
                print(f"  GPU计算失败，回退CPU: {e}")
            torch.cuda.empty_cache()

    return compute_geometry_features_cpu(pos, k=k, verbose=verbose)


def compute_geometry_features_cpu(pos, k=16, verbose=False):
    N = len(pos)
    k = min(k, N - 1)
    if verbose:
        print(f"  CPU计算几何特征... (点数: {N}, k: {k})")

    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(pos)
    distances, indices = nbrs.kneighbors(pos)
    density = 1.0 / (distances[:, 1:].mean(axis=1) + 1e-6)

    if verbose:
        print("  计算法向量...")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pos)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=k))
    normals = np.asarray(pcd.normals)
    normal_h = np.sqrt(normals[:, 0]**2 + normals[:, 1]**2)

    if verbose:
        print("  计算局部曲率和Z变化...")
    local_curv = np.zeros(N)
    local_z = np.zeros(N)
    for i in range(N):
        nei = indices[i, 1:]
        if len(nei) > 0:
            local_curv[i] = np.linalg.norm(normals[nei] - normals[i], axis=1).mean()
            local_z[i] = np.std(pos[nei, 2])

    k2 = min(32, N - 1)
    if verbose:
        print(f"  计算 z_std(k={k2})...")
    nbrs32 = NearestNeighbors(n_neighbors=k2 + 1, algorithm='ball_tree').fit(pos)
    _, indices32 = nbrs32.kneighbors(pos)
    zstd32 = pos[indices32[:, 1:], 2].std(axis=1).astype(np.float32)

    eps = 1e-6
    return {
        'f1': (density / (local_z + eps)).astype(np.float32),
        'f2': zstd32,
        'f3': (normal_h * local_z / (local_curv + eps)).astype(np.float32),
    }


def read_ply_file(file_path, label_out=True, verbose=False):
    data = read_ply(file_path)
    xyz = np.vstack((data['x'], data['y'], data['z'])).astype(np.float32).T
    if not label_out:
        return torch.from_numpy(xyz)
    sem_field = auto_detect_field(data, SEMANTIC_FIELD_ALIASES)
    inst_field = auto_detect_field(data, INSTANCE_FIELD_ALIASES)
    semantic_labels = data[sem_field].astype(np.int64) - 1
    instance_labels = data[inst_field].astype(np.int64)
    return (
        torch.from_numpy(xyz),
        torch.from_numpy(semantic_labels),
        torch.from_numpy(instance_labels),
    )

def process_single_ply(ply_path, output_dir=None, grid_size=GRID_SIZE, k_neighbors=K_NEIGHBORS,
                        train_geo_stats_dir=None, use_gpu=True):
    import shutil


    print(f"\n=== 处理单个PLY文件 ===")
    print(f"输入: {ply_path}")

    if output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(ply_path))
        output_dir = os.path.join(base_dir, f"processed_{grid_size}_test")

    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    geo_mean, geo_std = None, None
    if train_geo_stats_dir:
        train_pt = os.path.join(train_geo_stats_dir, "train.pt")
        if os.path.exists(train_pt):
            train_data = torch.load(train_pt, map_location='cpu')
            if isinstance(train_data, list) and len(train_data) > 0:
                sample = train_data[0]
                if hasattr(sample, 'geo_mean') and hasattr(sample, 'geo_std'):
                    geo_mean = sample.geo_mean.clone()
                    geo_std = sample.geo_std.clone()
                    print(f"使用训练数据的归一化参数:")
                    print(f"  geo_mean: {geo_mean}")
                    print(f"  geo_std: {geo_std}")

    if use_gpu and torch.cuda.is_available():
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("使用 CPU")
        use_gpu = False

    xyz, sem_lbl, inst_lbl = read_ply_file(ply_path, label_out=True)
    filename = os.path.splitext(os.path.basename(ply_path))[0]
    print(f"点数: {xyz.shape[0]}")

    data = Data(pos=xyz, y=sem_lbl)
    data.test_set = True
    data.validation_set = False

    if KEEP_INSTANCE:
        data.instance_labels = inst_lbl
        data.instance_mask = (sem_lbl == 1) | (sem_lbl == 2)

    print("\n[阶段1] 保存原始区域数据...")
    raw_data = data.clone()
    raw_data.test_set = True
    raw_data.validation_set = False
    raw_path = os.path.join(output_dir, f"raw_area_{filename}.pt")
    torch.save(raw_data, raw_path)
    print(f"  保存: {raw_path}, 点数: {raw_data.pos.shape[0]}")

    data_list = [data]

    print("\n[阶段2] 网格采样...")
    transform = Compose([
        cT.SaveOriginalPosId(),
        cT.SaveOriginalPos(),
        cT.GridSampling3D(size=grid_size, mode="last")
    ])
    test_list = transform(data_list)[0]
    print(f"  采样后点数: {test_list.pos.shape[0]}")

    print("\n[阶段3] 计算vote_label...")
    vote = torch.zeros_like(test_list.pos)
    for tid in torch.unique(test_list.instance_labels):
        if tid == 0: continue
        mask = test_list.instance_labels == tid
        if mask.sum() == 0: continue
        center = 0.5 * (test_list.pos[mask].max(dim=0).values + test_list.pos[mask].min(dim=0).values)
        vote[mask] = center - test_list.pos[mask]
    test_list.vote_label = vote

    print("\n[阶段4] 计算几何特征...")
    features = compute_geometry_features(test_list.pos.numpy(), k=k_neighbors, use_gpu=use_gpu)
    f1 = torch.from_numpy(features['f1']).unsqueeze(1)
    f2 = torch.from_numpy(features['f2']).unsqueeze(1)
    f3 = torch.from_numpy(features['f3']).unsqueeze(1)
    test_list.geo_feats = torch.cat([f1, f2, f3], dim=1)

    if geo_mean is not None and geo_std is not None:
        test_list.geo_mean = geo_mean
        test_list.geo_std = geo_std
    else:
        test_list.geo_mean = test_list.geo_feats.mean(dim=0)
        test_list.geo_std = test_list.geo_feats.std(dim=0) + 1e-6
        print(f"  使用自身统计量: mean={test_list.geo_mean}, std={test_list.geo_std}")


    if hasattr(test_list, 'test_set'):
        delattr(test_list, 'test_set')
    if hasattr(test_list, 'validation_set'):
        delattr(test_list, 'validation_set')

    if hasattr(raw_data, 'instance_labels') and hasattr(test_list, 'original_pos'):
        if raw_data.instance_labels.shape[0] == test_list.original_pos.shape[0]:
            test_list.full_res_ins_labels = raw_data.instance_labels.clone()
            print(f"  保存全分辨率GT: {test_list.full_res_ins_labels.shape[0]}点")
        else:
            print(f"  [警告] 全分辨率GT点数({raw_data.instance_labels.shape[0]})与original_pos({test_list.original_pos.shape[0]})不一致，跳过")

    print("\n[阶段5] 保存.pt文件...")

    single_path = os.path.join(output_dir, f"processed_{filename}.pt")
    torch.save(test_list, single_path)
    print(f"  保存: {single_path}")

    test_path = os.path.join(output_dir, "test.pt")
    torch.save([test_list], test_path)
    print(f"  保存: {test_path}")

    print(f"\n✅ 处理完成！")
    print(f"输出目录: {output_dir}")
    print(f"数据属性: {list(test_list.keys)}")

    return output_dir


def process_data(data_root=None, grid_size=GRID_SIZE, k_neighbors=K_NEIGHBORS,
                 skip_geometry=False, use_gpu=True):
    if data_root is None:
        data_root = DEFAULT_DATA_ROOT
    raw_dir = os.path.join(data_root, "raw")
    processed_dir = os.path.join(data_root, f"processed_{grid_size}")
    os.makedirs(processed_dir, exist_ok=True)

    if use_gpu and torch.cuda.is_available():
        print(f"使用 GPU 加速: {torch.cuda.get_device_name(0)}")
    else:
        print("使用 CPU")
        use_gpu = False

    ply_files = sorted(glob.glob(os.path.join(raw_dir, "*.ply")))
    if not ply_files:
        print(f"错误: 在 {raw_dir} 中没有找到PLY文件")
        return

    print(f"找到 {len(ply_files)} 个PLY文件, grid_size={grid_size}, k={k_neighbors}")

    data_list = [[] for _ in range(len(ply_files))]
    test_areas = []

    print("\n[阶段1] 读取PLY文件...")
    for area_num, file_path in enumerate(tqdm(ply_files, desc="读取PLY")):
        area_name = os.path.split(file_path)[-1]
        try:
            xyz, sem_lbl, inst_lbl = read_ply_file(file_path, label_out=True, verbose=(area_num==0))
        except Exception as e:
            print(f"读取失败: {file_path}, 错误: {e}")
            continue

        data = Data(pos=xyz, y=sem_lbl)
        data.validation_set = False
        data.test_set = False
        if area_name[-7:-4] == "val":
            data.validation_set = True
        elif area_name[-8:-4] == "test":
            data.test_set = True
            test_areas.append(area_num)

        if KEEP_INSTANCE:
            data.instance_labels = inst_lbl
            data.instance_mask = (sem_lbl == 1) | (sem_lbl == 2)
            data.vote_label = None

        data_list[area_num].append(data)
        if area_num == 0:
            print(f"  示例: {area_name}, 点数: {xyz.shape[0]}")

    print("\n[阶段2] 保存原始区域数据...")
    raw_areas = cT.PointCloudFusion()(data_list)
    for i, area in enumerate(raw_areas):
        torch.save(area, os.path.join(processed_dir, f"raw_area_{i}.pt"))
    torch.save(data_list, os.path.join(processed_dir, "preprocessed.pt"))

    print("\n[阶段3] 划分数据集...")
    train_list, val_list, test_list = [], [], []
    for area in data_list:
        for data in area:
            if data.validation_set:
                val_list.append(data)
            elif data.test_set:
                test_list.append(data)
            else:
                train_list.append(data)
            del data.validation_set, data.test_set
    print(f"  train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    print("\n[阶段4] 应用网格采样 (SaveOriginalPosId + GridSampling3D)...")
    transform = Compose([
        cT.SaveOriginalPosId(),
        cT.GridSampling3D(size=grid_size, mode="last", quantize_coords=True)
    ])
    train_list = transform(train_list)
    val_list = transform(val_list)
    test_list = transform(test_list)
    trainval_list = val_list + train_list


    print("\n[阶段5] 重新计算 vote_label (基于采样后坐标)...")
    for lst, name in [(train_list,"train"), (val_list,"val"), (test_list,"test"), (trainval_list,"trainval")]:
        for data in lst:
            if not hasattr(data, 'instance_labels') or data.instance_labels is None:
                continue
            vote = torch.zeros_like(data.pos)
            for tid in torch.unique(data.instance_labels):
                if tid == 0: continue
                mask = data.instance_labels == tid
                if mask.sum() == 0: continue
                center = 0.5 * (data.pos[mask].max(dim=0).values + data.pos[mask].min(dim=0).values)
                vote[mask] = center - data.pos[mask]
            data.vote_label = vote

    if not skip_geometry:
        print("\n[阶段6] 计算几何特征 (基于采样后坐标)...")
        for lst, name in [(train_list,"train"), (val_list,"val"), (test_list,"test"), (trainval_list,"trainval")]:
            for i, data in enumerate(tqdm(lst, desc=f"  计算{name}特征")):
                if data.pos.shape[0] == 0: continue
                if getattr(data, 'geo_feats', None) is not None:
                    continue
                features = compute_geometry_features(data.pos.numpy(), k=k_neighbors, use_gpu=use_gpu)
                f1 = torch.from_numpy(features['f1']).unsqueeze(1)
                f2 = torch.from_numpy(features['f2']).unsqueeze(1)
                f3 = torch.from_numpy(features['f3']).unsqueeze(1)
                data.geo_feats = torch.cat([f1, f2, f3], dim=1)
        print("  几何特征计算完成")
    else:
        print("\n[阶段6] 跳过几何特征计算")

    print("\n[阶段7] 计算全局几何统计量 (仅训练集)...")
    if not skip_geometry and train_list:
        all_geo = torch.cat([d.geo_feats for d in train_list if hasattr(d,'geo_feats')], dim=0)
        global_mean = all_geo.mean(dim=0)
        global_std = all_geo.std(dim=0) + 1e-6
        print(f"  mean: {global_mean}")
        print(f"  std: {global_std}")
    else:
        global_mean = torch.zeros(3)
        global_std = torch.ones(3)

    for lst in [train_list, val_list, test_list, trainval_list]:
        for data in lst:
            data.geo_mean = global_mean
            data.geo_std = global_std

    print("\n[阶段8] 保存最终 .pt 文件...")
    torch.save(train_list, os.path.join(processed_dir, "train.pt"))
    torch.save(val_list, os.path.join(processed_dir, "val.pt"))
    torch.save(test_list, os.path.join(processed_dir, "test.pt"))
    torch.save(trainval_list, os.path.join(processed_dir, "trainval.pt"))

    print(f"\n✅ 预处理完成！输出目录: {processed_dir}")
    print("  - geo_feats: [N,3] 原始值 (f1~f3)")
    print("  - geo_mean/geo_std: 全局归一化参数")
    print("  - 训练时通过 NormalizeGeoFeatures 变换进行归一化")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='树木实例分割预处理（含f1~f4几何特征）')
    parser.add_argument('--data_root', type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--grid_size', type=float, default=GRID_SIZE)
    parser.add_argument('--k', type=int, default=K_NEIGHBORS)
    parser.add_argument('--skip_geometry', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--single_ply', type=str, default=None, help='处理单个PLY文件，输出到processed_{grid_size}_test目录')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录（单文件模式）')
    parser.add_argument('--train_geo_stats', type=str, default=None, help='训练数据的geo_mean/geo_std来源目录')
    args = parser.parse_args()

    if args.single_ply:
        process_single_ply(
            ply_path=args.single_ply,
            output_dir=args.output_dir,
            grid_size=args.grid_size,
            k_neighbors=args.k,
            train_geo_stats_dir=args.train_geo_stats,
            use_gpu=not args.cpu
        )
    else:
        process_data(
            data_root=args.data_root,
            grid_size=args.grid_size,
            k_neighbors=args.k,
            skip_geometry=args.skip_geometry,
            use_gpu=not args.cpu
        )
