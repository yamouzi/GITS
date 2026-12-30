import json
import logging
import numpy as np
import os
import os.path as osp
from plyfile import PlyData
import shutil
import torch

from torch_geometric.data import Dataset, download_url, extract_zip
from torch_geometric.data import Data
from torch_points3d.datasets.registration.detector import RandomDetector
from torch_points3d.datasets.registration.utils import rgbd2fragment_rough
from torch_points3d.datasets.registration.utils import rgbd2fragment_fine
from torch_points3d.datasets.registration.utils import compute_overlap_and_matches
from torch_points3d.datasets.registration.utils import to_list
from torch_points3d.datasets.registration.utils import files_exist
from torch_points3d.datasets.registration.utils import makedirs
from torch_points3d.datasets.registration.utils import get_urls
from torch_points3d.datasets.registration.utils import PatchExtractor

log = logging.getLogger(__name__)


class Base3DMatch(Dataset):

    base = osp.abspath(osp.join(osp.realpath(__file__),
                                '..'))
    list_urls_train = get_urls(osp.join(base, 'urls', 'url_train.txt'))
    list_urls_train_small = get_urls(osp.join(base, 'urls', 'url_train_small.txt'))
    list_urls_train_tiny = get_urls(osp.join(base, 'urls', 'url_train_tiny.txt'))
    list_urls_val = get_urls(osp.join(base, 'urls', 'url_val.txt'))
    dict_urls = dict(train=list_urls_train,
                     train_small=list_urls_train_small,
                     train_tiny=list_urls_train_tiny,
                     val=list_urls_val)

    def __init__(self, root,
                 num_frame_per_fragment=50,
                 mode='train_small',
                 min_overlap_ratio=0.3,
                 max_overlap_ratio=1.0,
                 max_dist_overlap=0.01,
                 tsdf_voxel_size=0.01,
                 limit_size=700,
                 depth_thresh=6,
                 is_fine=True,
                 transform=None,
                 pre_transform=None,
                 pre_filter=None,
                 verbose=False,
                 debug=False,
                 num_random_pt=5000,
                 is_offline=False,
                 radius_patch=None,
                 pre_transform_patch=None):

        self.verbose = verbose
        self.debug = debug
        self.is_fine = is_fine
        self.num_frame_per_fragment = num_frame_per_fragment
        self.tsdf_voxel_size = tsdf_voxel_size
        self.limit_size = limit_size
        self.depth_thresh = depth_thresh
        self.mode = mode
        self.num_random_pt = num_random_pt
        self.detector = RandomDetector(num_points=self.num_random_pt)
        self.min_overlap_ratio = min_overlap_ratio
        self.max_overlap_ratio = max_overlap_ratio
        self.max_dist_overlap = max_dist_overlap

        self.is_offline = is_offline
        self.num_random_pt = num_random_pt
        self.radius_patch = radius_patch
        self.pre_transform_patch = pre_transform_patch
        if mode not in self.dict_urls.keys():
            raise RuntimeError('this mode {} does '
                               'not exist'
                               '(train_small|train_tiny|train|val|test)'.format(mode))
        super(Base3DMatch, self).__init__(root,
                                          transform,
                                          pre_transform,
                                          pre_filter)


    @property
    def raw_file_names(self):
        return [self.mode]

    @property
    def processed_file_names(self):
        res =  [osp.join(self.mode, 'raw_fragment'),
                osp.join(self.mode, 'matches'),
                osp.join(self.mode, 'fragment')]
        if self.is_offline:
            res.append(osp.join(self.mode, 'patches'))
        return res

    def download(self):
        folder = osp.join(self.raw_dir, self.mode)
        if files_exist([folder]):
            log.warning("already downloaded {}".format(self.mode))
            return
        log.info("Download elements in the file {}...".format(folder))
        for url in self.dict_urls[self.mode]:
            path = download_url(url, folder, self.verbose)
            extract_zip(path, folder, self.verbose)
            os.unlink(path)


    def _create_fragment(self, mod):

        print("Create fragment from RGBD frames...")
        if files_exist([osp.join(self.processed_dir, mod, 'raw_fragment')]):
            log.warning("the fragments on mode {} already exists".format(mod))
            return
        for scene_path in os.listdir(osp.join(self.raw_dir, mod)):
            list_seq = [f for f in os.listdir(osp.join(self.raw_dir, mod,
                                                       scene_path)) if 'seq' in f]
            for seq in list_seq:
                frames_dir = osp.join(self.raw_dir, self.mode,
                                      scene_path, seq)
                out_dir = osp.join(self.processed_dir,
                                   mod, 'raw_fragment',
                                   scene_path, seq)
                makedirs(out_dir)
                path_intrinsic = osp.join(self.raw_dir,
                                          self.mode, scene_path,
                                          'camera-intrinsics.txt')
                list_path_frames = sorted([osp.join(frames_dir, f)
                                           for f in os.listdir(frames_dir)
                                           if 'png' in f and 'depth' in f])
                list_path_trans = sorted([osp.join(frames_dir, f)
                                          for f in os.listdir(frames_dir)
                                          if 'pose' in f and 'txt' in f])
                if(not self.is_fine):
                    rgbd2fragment_rough(list_path_frames, path_intrinsic,
                                        list_path_trans, out_dir,
                                        self.num_frame_per_fragment,
                                        pre_transform=None)
                else:
                    assert len(list_path_frames) == len(list_path_trans), \
                        log.error("For the sequence {},"
                                  "the number of frame "
                                  "and the number of "
                                  "pose is different".format(frames_dir))
                    rgbd2fragment_fine(list_path_frames,
                                       path_intrinsic,
                                       list_path_trans,
                                       out_dir, self.num_frame_per_fragment,
                                       voxel_size=self.tsdf_voxel_size,
                                       pre_transform=None,
                                       depth_thresh=self.depth_thresh,
                                       limit_size=self.limit_size)

    def _pre_transform_fragment(self, mod):
        out_dir = osp.join(self.processed_dir,
                           mod, 'fragment')
        if files_exist([out_dir]):
            return
        makedirs(out_dir)
        for scene_path in os.listdir(osp.join(self.raw_dir, mod)):
            list_seq = [f for f in os.listdir(osp.join(self.raw_dir, mod,
                                                       scene_path)) if 'seq' in f]
            for seq in list_seq:
                in_dir = osp.join(self.processed_dir,
                                  mod, 'raw_fragment',
                                  scene_path, seq)
                out_dir = osp.join(self.processed_dir,
                                   mod, 'fragment',
                                   scene_path, seq)
                makedirs(out_dir)
                list_fragment_path = sorted([f
                                             for f in os.listdir(in_dir)
                                             if 'fragment' in f])
                for path in list_fragment_path:
                    data = torch.load(osp.join(in_dir, path))
                    if(self.pre_transform is not None):
                        data = self.pre_transform(data)
                    torch.save(data, osp.join(out_dir, path))

    def _compute_matches_between_fragments(self, mod):

        out_dir = osp.join(self.processed_dir,
                           mod, 'matches')
        if files_exist([out_dir]):
            return
        makedirs(out_dir)
        ind = 0
        for scene_path in os.listdir(osp.join(self.raw_dir, mod)):

            list_seq = sorted([f for f in os.listdir(osp.join(self.raw_dir, mod,
                                                              scene_path)) if 'seq' in f])
            for seq in list_seq:
                log.info("{}, {}".format(scene_path, seq))
                fragment_dir = osp.join(self.processed_dir,
                                        mod, 'fragment',
                                        scene_path, seq)
                list_fragment_path = sorted([osp.join(fragment_dir, f)
                                             for f in os.listdir(fragment_dir)
                                             if 'fragment' in f])
                log.info("compute_overlap_and_matches")

                for path1 in list_fragment_path:
                    for path2 in list_fragment_path:
                        if path1 < path2:
                            out_path = osp.join(out_dir,
                                                'matches{:06d}.npy'.format(ind))
                            data1 = torch.load(path1)
                            data2 = torch.load(path2)
                            match = compute_overlap_and_matches(
                                data1, data2, self.max_dist_overlap)
                            match['path_source'] = path1
                            match['path_target'] = path2

                            if(np.max(match['overlap']) > self.min_overlap_ratio and
                               np.max(match['overlap']) < self.max_overlap_ratio):
                                np.save(out_path, match)
                                ind += 1

    def _save_patches(self, mod):
        p_extractor = PatchExtractor(self.radius_patch)
        out_dir = osp.join(self.processed_dir,
                           mod, 'patches')
        if files_exist([out_dir]):
            return
        makedirs(out_dir)
        match_dir = osp.join(self.processed_dir,
                             mod, 'matches')
        idx = 0
        for i in range(len(os.listdir(match_dir))):
            match = np.load(
                osp.join(match_dir,
                         'matches{:06d}.npy'.format(i)),
                allow_pickle=True).item()

            for _ in range(self.num_random_pt):
                data_source = torch.load(match['path_source'])
                data_target = torch.load(match['path_target'])
                rand = np.random.randint(0, len(match['pair']))
                data_source = p_extractor(data_source, match['pair'][rand][0])
                data_target = p_extractor(data_target, match['pair'][rand][1])
                if(self.pre_transform_patch is not None):
                    data_source = self.pre_transform_patch(data_source)
                    data_target = self.pre_transform_patch(data_target)
                if(self.pre_filter is not None):
                    if(self.pre_filter(data_source) and self.pre_filter(data_target)):

                        torch.save(data_source,
                                   osp.join(out_dir,
                                            'patches_source{:06d}.pt'.format(idx)))
                        torch.save(data_target,
                                   osp.join(out_dir,
                                            'patches_target{:06d}.pt'.format(idx)))
                        idx += 1
                else:
                    torch.save(data_source,
                               osp.join(out_dir,
                                        'patches_source{:06d}.pt'.format(idx)))
                    torch.save(data_target,
                               osp.join(out_dir,
                                        'patches_target{:06d}.pt'.format(idx)))
                    idx += 1

    def process(self):
        log.info("create fragments")
        self._create_fragment(self.mode)
        log.info("pre_transform those fragments")
        self._pre_transform_fragment(self.mode)
        log.info("compute matches")
        self._compute_matches_between_fragments(self.mode)
        if(self.is_offline):
            log.info("precompute patches and save it")
            self._save_patches(self.mode)

    def get(self, idx):
        raise NotImplementedError("implement class to get patch or fragment or more")

    def __getitem__(self, idx):

        data = self.get(idx)
        return data
