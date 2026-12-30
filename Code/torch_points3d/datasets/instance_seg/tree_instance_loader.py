import os
import os.path as osp
from itertools import repeat, product
import numpy as np
import h5py
import torch
import random
import glob
from plyfile import PlyData, PlyElement
from torch_geometric.data import InMemoryDataset, Data, extract_zip, Dataset
from torch_geometric.data.dataset import files_exist
from torch_geometric.data import DataLoader
import torch_geometric.transforms as T
import logging
from sklearn.neighbors import NearestNeighbors, KDTree
from tqdm.auto import tqdm as tq
import csv
import pandas as pd
import pickle
import gdown
import shutil
from torch_points3d.modules.KPConv.plyutils import read_ply
from torch_points3d.datasets.samplers import BalancedRandomSampler
import torch_points3d.core.data_transform as cT
from torch_points3d.datasets.base_dataset import BaseDataset

try:
    import torch_geometric.data.batch as _pyg_batch
    if not hasattr(_pyg_batch, "DynamicInheritanceGetter"):
        class _DynamicInheritanceGetter:
            def __init__(self, *args, **kwargs):
                self._args, self._kwargs = args, kwargs

            def __call__(self, *args, **kwargs):
                for _k in ("cls", "base_cls", "cls_"):
                    if hasattr(self, _k):
                        return getattr(self, _k)
                return Data
        _pyg_batch.DynamicInheritanceGetter = _DynamicInheritanceGetter
except Exception:
    pass

DIR = os.path.dirname(os.path.realpath(__file__))
log = logging.getLogger(__name__)


TreeInstanceLoader_NUM_CLASSES = 3

INV_OBJECT_LABEL = {
    0: "non-tree",
    1: "wood",
    2: "leaf",
}

OBJECT_COLOR = np.asarray(
    [
        [179, 116, 81],
        [139, 69, 19],
        [34, 139, 34],
        [0, 0, 0],
    ]
)

OBJECT_LABEL = {name: i for i, name in INV_OBJECT_LABEL.items()}


def object_name_to_label(object_class):
    object_label = OBJECT_LABEL.get(object_class, OBJECT_LABEL["unclassified"])
    return object_label


def read_tree_instance_loader_format(train_file, label_out=True, verbose=False, debug=False):
    raw_path = train_file
    data = read_ply(raw_path)

    xyz = np.vstack((data['x'], data['y'], data['z'])).astype(np.float32).T

    if not label_out:
        return xyz

    semantic_labels = data['semantic_seg'].astype(np.int64) - 1
    instance_labels = data['treeID'].astype(np.int64)

    return (
        torch.from_numpy(xyz),
        torch.from_numpy(semantic_labels),
        torch.from_numpy(instance_labels),
    )


def read_tree_instance_loader_format_with_geometry(train_file, label_out=True, verbose=False, debug=False):
    raw_path = train_file
    data = read_ply(raw_path)

    xyz = np.vstack((data['x'], data['y'], data['z'])).astype(np.float32).T

    has_geometry = all(key in data for key in ['density', 'local_z_change', 'linearity', 'sphericity', 'normal_h', 'local_curvature', 'vertical_spacing'])

    if has_geometry:
        density = data['density'].astype(np.float32)
        local_z_change = data['local_z_change'].astype(np.float32)
        linearity = data['linearity'].astype(np.float32)
        sphericity = data['sphericity'].astype(np.float32)
        normal_h = data['normal_h'].astype(np.float32)
        local_curvature = data['local_curvature'].astype(np.float32)
        vertical_spacing = data['vertical_spacing'].astype(np.float32)

        eps = 1e-6
        _k2 = min(32, len(xyz) - 1)
        _nn32 = NearestNeighbors(n_neighbors=_k2 + 1, algorithm='ball_tree').fit(xyz)
        _, _idx32 = _nn32.kneighbors(xyz)
        zstd32 = xyz[_idx32[:, 1:], 2].std(axis=1)
        f1 = density / (local_z_change + eps)
        f2 = zstd32
        f3 = normal_h * local_z_change / (local_curvature + eps)
        f4 = vertical_spacing / (local_z_change + eps)

        geo_feats = np.stack([f1, f2, f3, f4], axis=1)
        geo_feats = torch.from_numpy(geo_feats)
    else:
        if verbose:
            log.warning(f"PLY文件中未找到几何特征: {train_file}，使用零填充")
        geo_feats = torch.zeros(len(xyz), 4, dtype=torch.float32)

    if not label_out:
        return torch.from_numpy(xyz), geo_feats

    semantic_labels = data['semantic_seg'].astype(np.int64) - 1
    instance_labels = data['treeID'].astype(np.int64)

    return (
        torch.from_numpy(xyz),
        torch.from_numpy(semantic_labels),
        torch.from_numpy(instance_labels),
        geo_feats,
    )


def to_ply(pos, label, file):
    assert len(label.shape) == 1
    assert pos.shape[0] == label.shape[0]
    pos = np.asarray(pos)

    colors = OBJECT_COLOR[np.asarray(label)]

    ply_array = np.ones(
        pos.shape[0], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    ply_array["x"] = pos[:, 0]
    ply_array["y"] = pos[:, 1]
    ply_array["z"] = pos[:, 2]
    ply_array["red"] = colors[:, 0]
    ply_array["green"] = colors[:, 1]
    ply_array["blue"] = colors[:, 2]

    el = PlyElement.describe(ply_array, "TreeInstanceLoader")
    PlyData([el], byte_order=">").write(file)


def to_eval_ply(pos, pre_label, gt, file):
    assert len(pre_label.shape) == 1
    assert len(gt.shape) == 1
    assert pos.shape[0] == pre_label.shape[0]
    assert pos.shape[0] == gt.shape[0]
    pos = np.asarray(pos)

    ply_array = np.ones(
        pos.shape[0], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("preds", "u16"), ("gt", "u16")]
    )
    ply_array["x"] = pos[:, 0]
    ply_array["y"] = pos[:, 1]
    ply_array["z"] = pos[:, 2]
    ply_array["preds"] = np.asarray(pre_label)
    ply_array["gt"] = np.asarray(gt)
    PlyData.write(file)


def to_ins_ply(pos, label, file):
    assert len(label.shape) == 1
    assert pos.shape[0] == label.shape[0]
    pos = np.asarray(pos)

    max_instance = np.max(np.asarray(label)).astype(np.int32) + 1
    rd_colors = np.random.randint(255, size=(max_instance, 3), dtype=np.uint8)
    colors = rd_colors[np.asarray(label)]

    ply_array = np.ones(
        pos.shape[0], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    ply_array["x"] = pos[:, 0]
    ply_array["y"] = pos[:, 1]
    ply_array["z"] = pos[:, 2]
    ply_array["red"] = colors[:, 0]
    ply_array["green"] = colors[:, 1]
    ply_array["blue"] = colors[:, 2]
    PlyData.write(file)


class TreeInstanceLoaderOriginalFused(InMemoryDataset):

    num_classes = TreeInstanceLoader_NUM_CLASSES

    def __init__(
        self,
        root,
        grid_size,
        forest_regions=[],
        test_area=[],
        split="train",
        transform=None,
        pre_transform=None,
        pre_collate_transform=None,
        pre_filter=None,
        keep_instance=False,
        use_dual_center=False,
        verbose=False,
        debug=False,
    ):
        self.transform = transform
        self.pre_collate_transform = pre_collate_transform
        self.forest_regions = forest_regions
        self.test_area = test_area
        self.keep_instance = keep_instance
        self.use_dual_center = use_dual_center
        self.verbose = verbose
        self.debug = debug
        self._split = split
        self.grid_size = grid_size

        super(TreeInstanceLoaderOriginalFused, self).__init__(root, transform, pre_transform, pre_filter)

        if len(self.test_area) == 0 or isinstance(self.test_area[0], int):
            if split == "train":
                path = self.processed_paths[0]
            elif split == "val":
                path = self.processed_paths[1]
            elif split == "test":
                path = self.processed_paths[2]
            elif split == "trainval":
                path = self.processed_paths[3]
            else:
                raise ValueError((f"Split {split} found, but expected either " "train, val, trainval or test"))
            self._load_data(path)

            if split == "test":
                if self.test_area == []:
                    for i, raw_path in enumerate(self.raw_areas_paths):
                        if os.path.exists(raw_path):
                            raw_data = torch.load(raw_path, map_location='cpu')
                            if hasattr(raw_data, 'test_set') and raw_data.test_set:
                                self.test_area.append(i)
                self.raw_test_data = [torch.load(self.raw_areas_paths[test_area_i]) for test_area_i in self.test_area]

        else:
            self.process_test(test_area)
            path = self.processed_path
            self._load_data(path)
            self.raw_test_data = [torch.load(raw_area_path) for raw_area_path in self.raw_areas_paths]

    @property
    def center_labels(self):
        if hasattr(self.data, "center_label"):
            return self.data.center_label
        else:
            return None

    @property
    def raw_file_names(self):
        if self.forest_regions == []:
            return glob.glob(self.raw_dir + '/**/*.ply', recursive=True)
        else:
            raw_files_list = []
            for region in self.forest_regions:
                raw_files_list += glob.glob(self.raw_dir + "/" + region + "/*.ply", recursive=False)
            return raw_files_list

    @property
    def processed_dir(self):
        processed_dir_prefix = 'processed_' + str(self.grid_size)
        if self.forest_regions != []:
            processed_dir_prefix += "_" + str(self.forest_regions)

        if len(self.test_area) == 0 or isinstance(self.test_area[0], int):
            return osp.join(self.root, processed_dir_prefix)
        else:
            return osp.join(self.root, processed_dir_prefix + '_test')

    @property
    def pre_processed_path(self):
        pre_processed_file_names = "preprocessed.pt"
        return os.path.join(self.processed_dir, pre_processed_file_names)

    @property
    def raw_areas_paths(self):
        if len(self.test_area) == 0 or isinstance(self.test_area[0], int):
            if not hasattr(self, "num_datafiles"):
                self.num_datafiles = len(self.raw_file_names)
            return [os.path.join(self.processed_dir, "raw_area_%i.pt" % i) for i in range(self.num_datafiles)]
        else:
            return [os.path.join(self.processed_dir, 'raw_area_' + os.path.split(f)[-1].split('.')[0] + '.pt') for f in self.test_area]

    @property
    def processed_file_names(self):
        if len(self.test_area) == 0 or isinstance(self.test_area[0], int):
            return (
            ["{}.pt".format(s) for s in ["train", "val", "test", "trainval"]]
            + self.raw_areas_paths
            + [self.pre_processed_path]
        )
        else:
            return ['processed_' + os.path.split(f)[-1].split('.')[0] + '.pt' for f in self.test_area]

    @property
    def raw_test_data(self):
        return self._raw_test_data

    @raw_test_data.setter
    def raw_test_data(self, value):
        self._raw_test_data = value

    @property
    def num_features(self):
        feats = self[0].x
        if feats is not None:
            return feats.shape[-1]
        return 0

    def process(self):
        if not os.path.exists(self.pre_processed_path):
            if not os.path.exists(self.processed_dir):
                os.makedirs(self.processed_dir)

            input_ply_files = self.raw_file_names

            data_list = [[] for _ in range(len(input_ply_files))]

            for area_num, file_path in enumerate(input_ply_files):
                area_name = os.path.split(file_path)[-1]

                try:
                    result = read_tree_instance_loader_format_with_geometry(
                        file_path, label_out=True, verbose=self.verbose, debug=self.debug
                    )
                    if len(result) == 4:
                        xyz, semantic_labels, instance_labels, geo_feats = result
                    else:
                        xyz, semantic_labels, instance_labels = result[:3]
                        geo_feats = None
                except Exception as e:
                    log.warning(f"读取几何特征失败: {file_path}, 错误: {e}，使用普通读取")
                    xyz, semantic_labels, instance_labels = read_tree_instance_loader_format(
                        file_path, label_out=True, verbose=self.verbose, debug=self.debug
                    )
                    geo_feats = None

                data = Data(pos=xyz, y=semantic_labels)
                data.validation_set = False
                data.test_set = False

                if geo_feats is not None and geo_feats.shape[1] >= 3:
                    geo_feats_3 = geo_feats[:, :3]
                    data.geo_feats = geo_feats_3
                    data.f1 = geo_feats_3[:, 0]
                    data.f2 = geo_feats_3[:, 1]
                    data.f3 = geo_feats_3[:, 2]

                if area_name[-7:-4] == "val":
                    data.validation_set = True
                elif area_name[-8:-4] == "test":
                    data.test_set = True
                    self.test_area.append(area_num)

                if self.keep_instance:
                    data.instance_labels = instance_labels

                    data.instance_mask = instance_labels != 0

                    num_points = xyz.shape[0]
                    point_votes = torch.zeros([num_points, 3], dtype=torch.float32)
                    instances = np.unique(instance_labels)

                    for i_instance in instances:
                        if i_instance == 0:
                            continue
                        ind = np.where(instance_labels == i_instance)[0]
                        if len(ind) == 0:
                            continue

                        instance_points = xyz[ind]

                        center = 0.5 * (instance_points.max(0)[0] + instance_points.min(0)[0])
                        point_votes[ind] = center - instance_points

                    data.vote_label = point_votes

                if self.pre_filter is not None and not self.pre_filter(data):
                    continue

                print("area_num:")
                print(area_num)
                print("data:")
                print(data)
                data_list[area_num].append(data)

            print("data_list")
            print(data_list)

            raw_areas = cT.PointCloudFusion()(data_list)
            print("raw_areas")
            print(raw_areas)

            for i, area in enumerate(raw_areas):
                torch.save(area, self.raw_areas_paths[i])

            for area_datas in data_list:
                if self.pre_transform is not None:
                    area_datas = self.pre_transform(area_datas)
            torch.save(data_list, self.pre_processed_path)
        else:
            data_list = torch.load(self.pre_processed_path)

        if self.debug:
            return

        train_data_list = []
        val_data_list = []
        trainval_data_list = []
        test_data_list = []

        for list in data_list:
            for data in list:
                validation_set = data.validation_set
                del data.validation_set
                test_set = data.test_set
                del data.test_set
                if validation_set:
                    val_data_list.append(data)
                elif test_set:
                    test_data_list.append(data)
                else:
                    train_data_list.append(data)

        trainval_data_list = val_data_list + train_data_list

        print("train_data_list:")
        print(train_data_list)
        print("test_data_list:")
        print(test_data_list)
        print("val_data_list:")
        print(val_data_list)
        print("trainval_data_list:")
        print(trainval_data_list)

        if self.pre_collate_transform:
            log.info("pre_collate_transform ...")
            log.info(self.pre_collate_transform)
            train_data_list = self.pre_collate_transform(train_data_list)
            val_data_list = self.pre_collate_transform(val_data_list)
            test_data_list = self.pre_collate_transform(test_data_list)
            trainval_data_list = self.pre_collate_transform(trainval_data_list)

        self._save_data(train_data_list, val_data_list, test_data_list, trainval_data_list)

    def process_test(self, test_area):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        self.processed_path = osp.join(self.processed_dir, 'processed_test.pt')

        test_data_list = []
        for i, file_path in enumerate(test_area):
            area_name = os.path.split(file_path)[-1]
            processed_area_path = osp.join(self.processed_dir, self.processed_file_names[i])

            if not os.path.exists(processed_area_path):
                try:
                    result = read_tree_instance_loader_format_with_geometry(
                        file_path, label_out=True, verbose=self.verbose, debug=self.debug
                    )
                    if len(result) == 4:
                        xyz, semantic_labels, instance_labels, geo_feats = result
                    else:
                        xyz, semantic_labels, instance_labels = result[:3]
                        geo_feats = None
                except Exception as e:
                    log.warning(f"读取几何特征失败: {file_path}, 错误: {e}，使用普通读取")
                    xyz, semantic_labels, instance_labels = read_tree_instance_loader_format(
                        file_path, label_out=True, verbose=self.verbose, debug=self.debug
                    )
                    geo_feats = None

                data = Data(pos=xyz, y=semantic_labels)

                if geo_feats is not None and geo_feats.shape[1] >= 3:
                    geo_feats_3 = geo_feats[:, :3]
                    data.geo_feats = geo_feats_3
                    data.f1 = geo_feats_3[:, 0]
                    data.f2 = geo_feats_3[:, 1]
                    data.f3 = geo_feats_3[:, 2]

                if self.keep_instance:
                    data.instance_labels = instance_labels
                    data.instance_mask = instance_labels != 0

                    num_points = xyz.shape[0]
                    point_votes = torch.zeros([num_points, 3], dtype=torch.float32)
                    instances = np.unique(instance_labels)

                    for i_instance in instances:
                        if i_instance == 0:
                            continue
                        ind = np.where(instance_labels == i_instance)[0]
                        if len(ind) == 0:
                            continue

                        instance_points = xyz[ind]

                        center = 0.5 * (instance_points.max(0)[0] + instance_points.min(0)[0])
                        point_votes[ind] = center - instance_points

                    data.vote_label = point_votes
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                test_data_list.append([data])
                torch.save(data, processed_area_path)
            else:
                data = torch.load(processed_area_path)
                test_data_list.append([data])

        raw_areas = cT.PointCloudFusion()(test_data_list)
        for i, area in enumerate(raw_areas):
            raw_path = self.raw_areas_paths[i]
            if os.path.exists(raw_path):
                existing_data = torch.load(raw_path, map_location='cpu')
                if hasattr(existing_data, 'pos') and existing_data.pos.shape[0] > area.pos.shape[0]:
                    log.info(f"保留已有的原始点云数据: {raw_path} ({existing_data.pos.shape[0]} 点)")
                    continue
            torch.save(area, raw_path)

        if self.debug:
            return

        print("test_data_list:")
        print(test_data_list)

        new_test_data_list = [listelem[0] for listelem in test_data_list]
        test_data_list = new_test_data_list

        if self.pre_collate_transform:
            log.info("pre_collate_transform ...")
            log.info(self.pre_collate_transform)
            test_data_list = self.pre_collate_transform(test_data_list)
        torch.save(self.collate(test_data_list), self.processed_path)

    def _save_data(self, train_data_list, val_data_list, test_data_list, trainval_data_list):
        if len(train_data_list) > 0:
            torch.save(self.collate(train_data_list), self.processed_paths[0])
        else:
            torch.save(Data(), self.processed_paths[0])

        if len(val_data_list) > 0:
            torch.save(self.collate(val_data_list), self.processed_paths[1])
        else:
            torch.save(Data(), self.processed_paths[1])

        if len(test_data_list) > 0:
            torch.save(self.collate(test_data_list), self.processed_paths[2])
        else:
            torch.save(Data(), self.processed_paths[2])

        if len(trainval_data_list) > 0:
            torch.save(self.collate(trainval_data_list), self.processed_paths[3])
        else:
            torch.save(Data(), self.processed_paths[3])

    def _load_data(self, path):
        self.data, self.slices = torch.load(path)


class TreeInstanceLoaderSphere(TreeInstanceLoaderOriginalFused):

    def __init__(self, root, sample_per_epoch=100, radius=8, grid_size=0.12, *args, **kwargs):
        self._sample_per_epoch = sample_per_epoch
        self._radius = radius
        self._grid_sphere_sampling = cT.GridSampling3D(size=grid_size, mode="last")
        super().__init__(root, grid_size, *args, **kwargs)

    def __len__(self):
        if self._sample_per_epoch > 0:
            return self._sample_per_epoch
        else:
            return len(self._test_spheres)

    def len(self):
        return len(self)

    def _attach_full_resolution(self, data):
        raw = getattr(self, "_raw_test_data", None)
        if not raw:
            return data

        area_idx = getattr(data, "area_idx", None)
        if area_idx is None or not (0 <= area_idx < len(raw)):
            return data

        raw_area = raw[area_idx]
        if raw_area is None or not hasattr(raw_area, "pos"):
            return data

        origin_id = getattr(data, "origin_id", None)
        if origin_id is None or origin_id.numel() == 0:
            return data
        if int(origin_id.max()) >= raw_area.pos.shape[0]:
            log.warning(
                "[全分辨率] 跳过: origin_id.max=%d 超出 raw_area 点数=%d (area_idx=%s)",
                int(origin_id.max()), raw_area.pos.shape[0], area_idx,
            )
            return data

        data.original_pos = raw_area.pos.clone()
        if hasattr(raw_area, "instance_labels") and raw_area.instance_labels is not None:
            data.full_res_ins_labels = raw_area.instance_labels.clone()
        return data

    def get(self, idx):
        if self._sample_per_epoch > 0:
            data = self._get_random(idx)
        else:
            data = self._test_spheres[idx].clone()
        return self._attach_full_resolution(data)

    def process(self):
        if len(self.test_area) == 0 or isinstance(self.test_area[0], int):
            super().process()
        else:
            super().process_test(self.test_area)

    def download(self):
        super().download()

    def _get_random(self, idx=None):
        log.debug("[DEBUG] _get_random 开始, idx=%s", idx)
        chosen_label = np.random.choice(self._labels, p=self._label_counts)
        valid_centres = self._centres_for_sampling[self._centres_for_sampling[:, 4] == chosen_label]
        centre_idx = int(random.random() * (valid_centres.shape[0] - 1))
        centre = valid_centres[centre_idx]

        area_data = self._datas[centre[3].int()]

        log.debug("[DEBUG] _get_random 开始 SphereSampling, idx=%s", idx)
        sphere_sampler = cT.SphereSampling(self._radius, centre[:3], align_origin=False)
        result = sphere_sampler(area_data)
        log.debug("[DEBUG] _get_random 完成, idx=%s", idx)
        return result

    def _save_data(self, train_data_list, val_data_list, test_data_list, trainval_data_list):
        torch.save(train_data_list, self.processed_paths[0])
        torch.save(val_data_list, self.processed_paths[1])
        torch.save(test_data_list, self.processed_paths[2])
        torch.save(trainval_data_list, self.processed_paths[3])

    def _load_data(self, path):
        self._datas = torch.load(path)

        if isinstance(self._datas, tuple):
            data, slices = self._datas
            self._datas = [data]
            self.slices = slices
            self.data = data
        elif not isinstance(self._datas, list):
            self._datas = [self._datas]
            self.data = self._datas[0]

        self._datas = [d for d in self._datas if d.pos is not None and d.pos.shape[0] > 0]

        if len(self._datas) == 0:
            self._centres_for_sampling = torch.empty((0, 5), dtype=torch.float)
            self._label_counts = []
            self._labels = []
            self._test_spheres = []
            return

        if self._sample_per_epoch > 0:
            self._centres_for_sampling = []
            for i, data in enumerate(self._datas):
                assert not hasattr(data, cT.SphereSampling.KDTREE_KEY)

                low_res = self._grid_sphere_sampling(data.clone())
                centres = torch.empty((low_res.pos.shape[0], 5), dtype=torch.float)
                centres[:, :3] = low_res.pos
                centres[:, 3] = i
                centres[:, 4] = low_res.y
                self._centres_for_sampling.append(centres)

                tree = KDTree(np.asarray(data.pos), leaf_size=10)
                setattr(data, cT.SphereSampling.KDTREE_KEY, tree)

            self._centres_for_sampling = torch.cat(self._centres_for_sampling, 0)

            uni, uni_counts = np.unique(np.asarray(self._centres_for_sampling[:, -1]), return_counts=True)
            uni_counts = np.sqrt(uni_counts.mean() / uni_counts)
            self._label_counts = uni_counts / np.sum(uni_counts)
            self._labels = uni
        else:
            grid_sampler = cT.GridSphereSampling(self._radius, self._radius, center=False)
            log.debug(f"[采样配置] 球形采样半径: {self._radius}米 (区域大小)")
            for i, data in enumerate(self._datas):
                if hasattr(data, 'pos') and data.pos is not None:
                    x_range = data.pos[:, 0].max() - data.pos[:, 0].min()
                    y_range = data.pos[:, 1].max() - data.pos[:, 1].min()
                    z_range = data.pos[:, 2].max() - data.pos[:, 2].min()
                    log.debug(f"[区域{i}] 点云范围: X={x_range:.1f}m, Y={y_range:.1f}m, Z={z_range:.1f}m, 点数={data.pos.shape[0]}")
            self._test_spheres = grid_sampler(self._datas)
            log.debug(f"[采样结果] 分批数量: {len(self._test_spheres)} 个球形区域 (半径={self._radius}m)")


class TreeInstanceLoaderCylinder(TreeInstanceLoaderSphere):

    def _get_random(self, idx=None):
        log.debug("[DEBUG] Cylinder _get_random 开始, idx=%s", idx)
        attempt = 0
        while True:
            attempt += 1
            if attempt > 100:
                log.warning("[DEBUG] Cylinder _get_random 尝试次数过多: %d, idx=%s", attempt, idx)
            chosen_label = np.random.choice(self._labels, p=self._label_counts)
            valid_centres = self._centres_for_sampling[self._centres_for_sampling[:, 4] == chosen_label]
            centre_idx = int(random.random() * (valid_centres.shape[0] - 1))
            centre = valid_centres[centre_idx]

            area_data = self._datas[centre[3].int()]

            log.debug("[DEBUG] Cylinder _get_random 开始 CylinderSampling, idx=%s, attempt=%d", idx, attempt)
            cylinder_sampler = cT.CylinderSampling(self._radius, centre[:3], align_origin=False)
            cylinder_area = cylinder_sampler(area_data)

            if (torch.any(cylinder_area.y == 1)).item():
                log.debug("[DEBUG] Cylinder _get_random 完成, idx=%s, attempts=%d", idx, attempt)
                return cylinder_area

    def _load_data(self, path):
        self._datas = torch.load(path)

        if isinstance(self._datas, tuple):
            data, slices = self._datas
            self._datas = [data]
            self.slices = slices
            self.data = data
        elif not isinstance(self._datas, list):
            self._datas = [self._datas]
            self.data = self._datas[0]

        self._datas = [d for d in self._datas if d.pos is not None and d.pos.shape[0] > 0]

        if len(self._datas) == 0:
            self._centres_for_sampling = torch.empty((0, 5), dtype=torch.float)
            self._label_counts = []
            self._labels = []
            self._test_spheres = []
            self._num_spheres = []
            return

        if self._sample_per_epoch > 0:
            self._centres_for_sampling = []
            for i, data in enumerate(self._datas):
                assert not hasattr(data, cT.CylinderSampling.KDTREE_KEY)

                low_res = self._grid_sphere_sampling(data.clone())
                centres = torch.empty((low_res.pos.shape[0], 5), dtype=torch.float)
                centres[:, :3] = low_res.pos
                centres[:, 3] = i
                centres[:, 4] = low_res.y
                self._centres_for_sampling.append(centres)

                tree = KDTree(np.asarray(data.pos[:, :-1]), leaf_size=10)
                setattr(data, cT.CylinderSampling.KDTREE_KEY, tree)

            self._centres_for_sampling = torch.cat(self._centres_for_sampling, 0)

            uni, uni_counts = np.unique(np.asarray(self._centres_for_sampling[:, -1]), return_counts=True)
            uni_counts = np.sqrt(uni_counts.mean() / uni_counts)
            self._label_counts = uni_counts / np.sum(uni_counts)
            self._labels = uni
        else:
            self._test_spheres = []
            self._num_spheres = []

            log.debug(f"[采样配置] 圆柱采样半径: {self._radius}米 (区域大小)")

            for i, data in enumerate(self._datas):
                if hasattr(data, 'pos') and data.pos is not None:
                    x_range = data.pos[:, 0].max() - data.pos[:, 0].min()
                    y_range = data.pos[:, 1].max() - data.pos[:, 1].min()

                    if self._radius >= max(x_range.item(), y_range.item()):
                        log.info(f"[区域{i}] radius={self._radius}m >= 点云范围，跳过GridCylinderSampling，直接使用整个点云 ({data.pos.shape[0]}点)")
                        sphere = data.clone()
                        sphere.area_idx = i
                        self._test_spheres.append(sphere)
                        self._num_spheres.append(1)
                        continue

                grid_sampler = cT.GridCylinderSampling(self._radius, self._radius, center=False)
                test_spheres = grid_sampler(data)
                for sphere in test_spheres:
                    sphere.area_idx = i
                self._test_spheres = self._test_spheres + test_spheres
                self._num_spheres = self._num_spheres + [len(test_spheres)]

                if hasattr(data, 'pos') and data.pos is not None:
                    z_range = data.pos[:, 2].max() - data.pos[:, 2].min()
                    log.debug(f"[区域{i}] 点云范围: X={x_range:.1f}m, Y={y_range:.1f}m, Z={z_range:.1f}m, 点数={data.pos.shape[0]}")
                    log.debug(f"[区域{i}] 分批数量: {len(test_spheres)} 个圆柱区域 (半径={self._radius}m)")


class TreeInstanceLoaderFusedDataset(BaseDataset):

    INV_OBJECT_LABEL = INV_OBJECT_LABEL

    stuff_classes = [0]

    def __init__(self, dataset_opt):
        super().__init__(dataset_opt)

        sampling_format = dataset_opt.get("sampling_format", "sphere")
        dataset_cls = TreeInstanceLoaderCylinder if sampling_format == "cylinder" else TreeInstanceLoaderSphere

        grid_size = dataset_opt.get("grid_size", 0.12)
        radius = dataset_opt.get("radius", 8)
        keep_instance = dataset_opt.get("keep_instance", False)
        log.debug(f"[DEBUG] dataset_opt.radius = {dataset_opt.get('radius', 'NOT SET')}, 实际使用 radius = {radius}")

        fold = self.dataset_opt.fold
        is_inference_mode = len(fold) > 0 and isinstance(fold[0], str) and fold[0].endswith('.ply')

        self.train_dataset = dataset_cls(
            self._data_path,
            sample_per_epoch=3000,
            radius=radius,
            grid_size=grid_size,
            test_area=[] if is_inference_mode else fold,
            split="train",
            pre_collate_transform=self.pre_collate_transform,
            transform=self.train_transform,
            keep_instance=keep_instance,
        )

        self.val_dataset = dataset_cls(
            self._data_path,
            sample_per_epoch=-1,
            radius=radius,
            grid_size=grid_size,
            test_area=[] if is_inference_mode else fold,
            split="val",
            pre_collate_transform=self.pre_collate_transform,
            transform=self.val_transform,
            keep_instance=keep_instance,
        )

        self.test_dataset = dataset_cls(
            self._data_path,
            sample_per_epoch=-1,
            radius=radius,
            grid_size=grid_size,
            test_area=fold,
            split="test",
            pre_collate_transform=self.pre_collate_transform,
            transform=self.test_transform,
            keep_instance=keep_instance,
        )

        if hasattr(dataset_opt, 'class_weight_method') and dataset_opt.class_weight_method:
            self.add_weights(class_weight_method=dataset_opt.class_weight_method)

    @property
    def test_data(self):
        return self.test_dataset[0].raw_test_data

    @property
    def test_data_spheres(self):
        return self.test_dataset[0]._test_spheres

    @property
    def test_data_num_spheres(self):
        return self.test_dataset[0]._num_spheres

    @staticmethod
    def to_ply(pos, label, file):
        to_ply(pos, label, file)

    def get_tracker(self, wandb_log: bool, tensorboard_log: bool):
        from torch_points3d.metrics.instance_seg_tracker import PanopticTracker
        return PanopticTracker(self, wandb_log=wandb_log, use_tensorboard=tensorboard_log)
