from sklearn.metrics import f1_score
import torchnet as tnt
from typing import NamedTuple, Dict, Any, List, Tuple
import torch
import logging
from torch_geometric.nn import knn
import numpy as np
from torch_scatter import scatter_add
from collections import OrderedDict, defaultdict, Counter
from torch_geometric.nn.unpool import knn_interpolate
from torch_points3d.metrics.confusion_matrix import ConfusionMatrix
from torch_points3d.models.model_interface import TrackerInterface
from torch_points3d.metrics.segmentation_tracker import SegmentationTracker
from torch_points3d.metrics.base_tracker import BaseTracker, meter_value
from torch_points3d.models.instance_seg.structures import PanopticResults, PanopticLabels
from torch_points3d.core.data_transform import SaveOriginalPosId, SaveLocalOriginalPosId
from torch_points_kernels import instance_iou
from .box_detection.ap import voc_ap
import time
import os
from os.path import exists, join
from torch_points3d.models.instance_seg.ply import read_ply, write_ply
from sklearn.preprocessing import normalize
import csv


time_for_blockMerging = 0
log = logging.getLogger(__name__)


class _Instance(NamedTuple):
    classname: str
    score: float
    indices: np.array
    scan_id: int

    def iou(self, other: "_Instance") -> float:
        assert self.scan_id == other.scan_id
        intersection = float(len(np.intersect1d(other.indices, self.indices)))
        return intersection / float(len(other.indices) + len(self.indices) - intersection)

    def find_best_match(self, others: List["_Instance"]) -> Tuple[float, int]:
        ioumax = -np.inf
        best_match = -1
        for i, other in enumerate(others):
            iou = self.iou(other)
            if iou > ioumax:
                ioumax = iou
                best_match = i
        return ioumax, best_match


class InstanceAPMeter:
    def __init__(self):
        self._pred_clusters = defaultdict(list)
        self._gt_clusters = defaultdict(lambda: defaultdict(list))

    def add(self, pred_clusters: List[_Instance], gt_clusters: List[_Instance]):
        for instance in pred_clusters:
            self._pred_clusters["tree"].append(instance)
        for instance in gt_clusters:
            self._gt_clusters["tree"][instance.scan_id].append(instance)

    def _eval_cls(self, classname, iou_threshold):
        preds = self._pred_clusters.get(classname, [])
        allgts = self._gt_clusters.get(classname, {})
        visited = {scan_id: len(gt) * [False] for scan_id, gt in allgts.items()}
        ngt = 0
        for gts in allgts.values():
            ngt += len(gts)

        preds.sort(key=lambda x: x.score, reverse=True)
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        for p, pred in enumerate(preds):
            scan_id = pred.scan_id
            gts = allgts.get(scan_id, [])
            if len(gts) == 0:
                fp[p] = 1
                continue

            ioumax, best_match = pred.find_best_match(gts)

            if ioumax < iou_threshold:
                fp[p] = 1
                continue

            if visited[scan_id][best_match]:
                fp[p] = 1
            else:
                visited[scan_id][best_match] = True
                tp[p] = 1

        fp = np.cumsum(fp)
        tp = np.cumsum(tp)
        rec = tp / float(ngt)

        prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        ap = voc_ap(rec, prec)
        return rec, prec, ap

    def eval(self, iou_threshold, processes=1):
        rec = {}
        prec = {}
        ap = {}
        for classname in self._gt_clusters.keys():
            rec[classname], prec[classname], ap[classname] = self._eval_cls(classname, iou_threshold)

        for i, classname in enumerate(self._gt_clusters.keys()):
            if classname not in self._pred_clusters:
                rec[classname] = 0
                prec[classname] = 0
                ap[classname] = 0

        return rec, prec, ap


class PanopticTracker(SegmentationTracker):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._metric_func = {**self._metric_func, "pos": max, "neg": min, "map": max, "cov": max, "wcov": max,
                             "mIPre": max, "mIRec": max, "F1": max,
                             "wood_cov": max, "wood_mIPre": max, "wood_mIRec": max, "wood_F1": max,
                             "offset_combined": min}
        self._save_debug_files = False
        self._f1_diagnostic_data = []

    def reset(self, stage="train"):
        super().reset(stage=stage)
        self._test_area = None
        self.spheres_count = 0
        self.cloud_count = 0
        self._full_vote_miou = None
        self._vote_miou = None
        self._full_confusion = None
        self._iou_per_class = {}
        self._pos = tnt.meter.AverageValueMeter()
        self._neg = tnt.meter.AverageValueMeter()
        self._acc_meter = tnt.meter.AverageValueMeter()
        self._cov = tnt.meter.AverageValueMeter()
        self._wcov = tnt.meter.AverageValueMeter()
        self._mIPre = tnt.meter.AverageValueMeter()
        self._mIRec = tnt.meter.AverageValueMeter()
        self._F1 = tnt.meter.AverageValueMeter()
        self._wood_cov = tnt.meter.AverageValueMeter()
        self._wood_mIPre = tnt.meter.AverageValueMeter()
        self._wood_mIRec = tnt.meter.AverageValueMeter()
        self._wood_F1 = tnt.meter.AverageValueMeter()
        self._ap_meter = InstanceAPMeter()
        self._scan_id_offset = 0
        self._rec: Dict[str, float] = {}
        self._ap: Dict[str, float] = {}
        self._iou_per_class = {}
        self._f1_diagnostic_data = []

    def enable_debug_files(self, enable=True):
        self._save_debug_files = enable

    def _format_gt_id(self, gt_id):
        if self._tree_id_mapping is not None and int(gt_id) in self._tree_id_mapping:
            return f"Tree{self._tree_id_mapping[int(gt_id)]}"
        if self._tree_id_mapping is not None:
            return f"Map{int(gt_id)}"
        return f"ID{int(gt_id)}"

    def track(
            self,
            model: TrackerInterface,
            full_res=False,
            data=None,
            iou_threshold=0.5,
            track_instances=True,
            min_cluster_points=10,
            **kwargs
    ):
        if not hasattr(self, "block_count"):
            self.block_count = 0
        if not hasattr(self, "cloud_count"):
            self.cloud_count = 0

        self._iou_threshold = iou_threshold
        BaseTracker.track(self, model)
        outputs: PanopticResults = model.get_output()
        labels: PanopticLabels = model.get_labels()

        super()._compute_metrics(outputs.semantic_logits, labels.y)

        if not data:
            return
        assert data.pos.dim() == 2, "Only supports packed batches"

        tree_id_mapping = getattr(data, 'tree_id_mapping', None)
        if isinstance(tree_id_mapping, list) and len(tree_id_mapping) > 0:
            tree_id_mapping = tree_id_mapping[0] if isinstance(tree_id_mapping[0], dict) else None
        self._tree_id_mapping = tree_id_mapping
        if self._tree_id_mapping is not None:
            sample_key = next(iter(self._tree_id_mapping.keys()), None)
            if sample_key is not None and isinstance(sample_key, str):
                self._tree_id_mapping = {int(k): v for k, v in self._tree_id_mapping.items()}

        clusters, valid_c_idx = PanopticTracker._extract_clusters(outputs, min_cluster_points)
        predicted_labels = outputs.semantic_logits.max(1)[1]

        if clusters:
            if torch.max(labels.instance_labels) > 0:
                _data_batch = data.batch
                pred_class_counts = Counter()
                for cl in clusters:
                    pred_class_counts[predicted_labels[cl[0]].item()] += 1

                gt_class_counts = Counter()
                for b in range(_data_batch[-1].item() + 1):
                    batch_mask = _data_batch == b
                    sample_gt_instances = labels.instance_labels[batch_mask]
                    sample_num_gt_instances = int(torch.max(sample_gt_instances).item()) if sample_gt_instances.numel() > 0 else 0
                    for i in range(1, sample_num_gt_instances + 1):
                        instance_mask = sample_gt_instances == i
                        if instance_mask.sum() > 0:
                            gt_class_counts[labels.y[batch_mask][instance_mask][0].item()] += 1


                for b in range(_data_batch[-1].item() + 1):
                    batch_mask = _data_batch == b
                    sample_gt_instances = labels.instance_labels[batch_mask]
                    sample_num_gt = int(torch.max(sample_gt_instances).item()) if sample_gt_instances.numel() > 0 else 0
                    sample_sem = labels.y[batch_mask]
                    for i in range(1, sample_num_gt + 1):
                        instance_mask = sample_gt_instances == i
                        num_pts = instance_mask.sum().item()
                        if num_pts == 0:
                            continue
                        sem_label = sample_sem[instance_mask][0].item()

            if torch.max(labels.instance_labels) > 0:
                tree_clusters = []
                for i, cl in enumerate(clusters):
                    if i == 0:
                        cluster_sem_labels = predicted_labels[cl]
                        if (cluster_sem_labels == 0).all():
                            continue
                    tree_clusters.append(cl)

                if len(tree_clusters) > 0:
                    tp, fp, acc = self._compute_acc(
                        tree_clusters, predicted_labels, labels, data.batch, labels.num_instances, iou_threshold
                    )
                    self._pos.add(tp)
                    self._neg.add(fp)
                    self._acc_meter.add(acc)

                    cov, wcov, mPre, mRec, F1 = self._compute_eval(
                        tree_clusters, predicted_labels, labels, data.batch, labels.num_instances, self._num_classes,
                        iou_threshold
                    )
                    self._cov.add(cov)
                    self._wcov.add(wcov)
                    self._mIPre.add(mPre)
                    self._mIRec.add(mRec)
                    self._F1.add(F1)

                    wood_cov, wood_mPre, wood_mRec, wood_F1 = self._compute_wood_eval(
                        tree_clusters, predicted_labels, labels, data.batch, labels.num_instances, self._num_classes,
                        iou_threshold
                    )
                    self._wood_cov.add(wood_cov)
                    self._wood_mIPre.add(wood_mPre)
                    self._wood_mIRec.add(wood_mRec)
                    self._wood_F1.add(wood_F1)

                    if float(F1) < 0.99 and hasattr(self, '_format_gt_id'):
                        diag = self._diagnose_f1(
                            tree_clusters, predicted_labels, labels, data.batch, iou_threshold
                        )
                        self._f1_diagnostic_data.append(diag)

            if track_instances:
                pred_clusters = self._pred_instances_per_scan(
                    clusters, predicted_labels, outputs.cluster_scores, data.batch, self._scan_id_offset
                )
                gt_clusters = self._gt_instances_per_scan(
                    labels.instance_labels, labels.y, data.batch, self._scan_id_offset
                )
                self._ap_meter.add(pred_clusters, gt_clusters)

                self._scan_id_offset += data.batch[-1].item() + 1

        if self._stage == "train" or not full_res:
            return

        if self._test_area is None:
            self._test_area = self._dataset.test_data
            for i, test_area_i in enumerate(self._test_area):
                if self._test_area[i].y is None:
                    raise ValueError("It seems that the test area data does not have labels (attribute y).")
                self._test_area[i].prediction_count = torch.zeros(self._test_area[i].y.shape[0], dtype=torch.int)
                self._test_area[i].votes = torch.zeros((self._test_area[i].y.shape[0], self._num_classes),
                                                       dtype=torch.float)
                self._test_area[i].wl_prob = torch.zeros(self._test_area[i].y.shape[0], dtype=torch.float)
                self._test_area[i].ins_pre = -1 * torch.ones(self._test_area[i].y.shape[0], dtype=torch.int)
                self._test_area[i].max_instance = 0
                self._test_area[i].clusters = []
                self._test_area[i].scores = None
                self._test_area[i].to(model.device)

        inputs = data if data is not None else model.get_input()
        if inputs[SaveOriginalPosId.KEY] is None:
            raise ValueError("The inputs given to the model do not have a %s attribute." % SaveOriginalPosId.KEY)

        originids = inputs[SaveOriginalPosId.KEY]
        if originids.dim() == 2:
            originids = originids.flatten()

        unique_batches = torch.unique(data.batch)
        num_batches = len(unique_batches)

        batch_offsets = {}
        offset = 0
        for b in unique_batches:
            batch_size_b = (data.batch == b).sum().item()
            batch_offsets[b.item()] = (offset, offset + batch_size_b)
            offset += batch_size_b

        for b in unique_batches:
            b_int = b.item()

            batch_mask = data.batch == b
            batch_indices = torch.where(batch_mask)[0]
            start_idx, end_idx = batch_offsets[b_int]

            if hasattr(data, 'area_idx') and data.area_idx is not None:
                area_idx = data.area_idx[b_int].item()
            else:
                area_idx = self.cloud_count

            if area_idx < 0 or area_idx >= len(self._test_area):
                log.warning(f"区域索引 {area_idx} 无效，跳过")
                continue

            sample_idx = area_idx

            if sample_idx >= len(self._test_area):
                log.warning(f"样本索引 {sample_idx} 超出 _test_area 范围 ({len(self._test_area)})，跳过")
                continue

            batch_originids = originids[batch_indices]

            batch_semantic_logits = outputs.semantic_logits[batch_indices]

            self._test_area[sample_idx].votes[batch_originids] += batch_semantic_logits
            self._test_area[sample_idx].prediction_count[batch_originids] += 1
            try:
                _wl = getattr(outputs, 'wood_leaf_logits', None)
                if _wl is not None:
                    self._test_area[sample_idx].wl_prob[batch_originids] += torch.exp(_wl[batch_indices][:, 0])
            except Exception:
                pass

            batch_clusters = []
            for cl in clusters:
                cluster_in_batch = cl[(cl >= start_idx) & (cl < end_idx)]
                if len(cluster_in_batch) > 0:
                    local_cluster = cluster_in_batch - start_idx
                    batch_clusters.append(local_cluster)

            batch_predicted_labels = predicted_labels[batch_indices]

            sphere_idx = self.block_count + b_int
            if sphere_idx < len(self._dataset.test_data_spheres):
                original_input_ids = self._dataset.test_data_spheres[sphere_idx].origin_id
            else:
                continue


            if len(batch_clusters) > 0:
                curins_pre = self.get_cur_ins_pre_label(batch_clusters, None, batch_predicted_labels.cpu().numpy())
                self._test_area[sample_idx].ins_pre, self._test_area[
                    sample_idx].max_instance = self.block_merging(original_input_ids.cpu().numpy(),
                                                                        batch_originids.cpu().numpy(), curins_pre,
                                                                        self._test_area[
                                                                            sample_idx].ins_pre.cpu().numpy(),
                                                                        self._test_area[sample_idx].max_instance,
                                                                        model.get_opt_mergeTh(), outputs, batch_predicted_labels)

                unique_tree_ids = np.unique(curins_pre)
                unique_tree_ids = unique_tree_ids[unique_tree_ids >= 0]
                tree_id_list = list(unique_tree_ids)
                log.info(f"  区域 {area_idx} 生成的 treeID: {tree_id_list} (共{len(tree_id_list)}个)")

        self.block_count += num_batches


    def _dump_visuals_fortest(self, outputs, originids, valid_c_idx):
        if not os.path.exists("viz_for_test_all_proposals"):
            os.mkdir("viz_for_test_all_proposals")
        if not os.path.exists("viz_for_test_valid_proposals"):
            os.mkdir("viz_for_test_valid_proposals")
        if not hasattr(self, "spheres_count"):
            self.spheres_count = 0
        j = 0
        for i, cluster in enumerate(outputs.clusters):
            semantic_prob = outputs.semantic_logits[cluster, :].softmax(dim=1)
            score_i = -1
            if outputs.cluster_scores != None:
                score_i = outputs.cluster_scores[i]
            instance_type_i = outputs.cluster_type[i]
            predicted_semlabels = outputs.semantic_logits[cluster, :].max(1)[1]
            mask_score_i = torch.ones_like(predicted_semlabels)
            if outputs.mask_scores != None:
                mask_score_i = outputs.mask_scores[j: cluster.shape[0] + j, :].squeeze().sigmoid()
                j = j + cluster.shape[0]
            example_name = 'instance_sphere{:d}_instance{:d}_score{:f}_type{:d}'.format(self.spheres_count, i, score_i,
                                                                                        instance_type_i)
            val_name = join("viz_for_test_all_proposals", example_name)
            write_ply(val_name,
                      [self._test_area[self.cloud_count].pos[originids[cluster]].detach().cpu().numpy(),
                       semantic_prob.detach().cpu().numpy(),
                       predicted_semlabels.detach().cpu().numpy().astype('int32'),
                       mask_score_i.detach().cpu().numpy().astype('float32'),
                       self._test_area[self.cloud_count].y[originids[cluster]].detach().cpu().numpy().astype('int32')
                       ],
                      ['x', 'y', 'z',
                       'sem_prob_1', 'sem_prob_2',
                       'pre_sem_label', 'mask_score', 'gt_sem_label'])
            if i in valid_c_idx:
                val_name = join("viz_for_test_valid_proposals", example_name)
                write_ply(val_name,
                          [self._test_area[self.cloud_count].pos[originids[cluster]].detach().cpu().numpy(),
                           semantic_prob.detach().cpu().numpy(),
                           predicted_semlabels.detach().cpu().numpy().astype('int32'),
                           mask_score_i.detach().cpu().numpy().astype('float32'),
                           self._test_area[self.cloud_count].y[originids[cluster]].detach().cpu().numpy().astype(
                               'int32')
                           ],
                          ['x', 'y', 'z',
                           'sem_prob_1', 'sem_prob_2',
                           'pre_sem_label', 'mask_score', 'gt_sem_label'])
        self.spheres_count += 1

    def _debug_pred_gt_matching(self, clusters, batch_mask, start_idx, end_idx,
                                 gt_instance_labels, predicted_labels,
                                 gt_instance_ids, batch_clusters_info, area_idx):
        import numpy as np

        pred_cluster_points = {}
        for info in batch_clusters_info:
            cl_idx = info['cluster_idx']
            if cl_idx == 0 or info['nontree'] == info['total_points']:
                continue
            cl = clusters[cl_idx]
            cluster_in_batch = cl[(cl >= start_idx) & (cl < end_idx)] - start_idx
            pred_cluster_points[cl_idx] = set(cluster_in_batch.cpu().numpy().tolist())

        gt_instance_points = {}
        batch_indices = torch.where(batch_mask)[0] - start_idx
        batch_gt_labels = gt_instance_labels[batch_mask].cpu().numpy()

        for gt_id in gt_instance_ids:
            gt_mask = batch_gt_labels == gt_id
            gt_point_indices = np.where(gt_mask)[0].tolist()
            gt_instance_points[gt_id] = set(gt_point_indices)

        iou_threshold = 0.25
        iou_matrix = {}

        for pred_idx, pred_points in pred_cluster_points.items():
            for gt_id, gt_points in gt_instance_points.items():
                if len(pred_points) == 0 or len(gt_points) == 0:
                    continue
                inter = len(pred_points & gt_points)
                union = len(pred_points | gt_points)
                iou = inter / union if union > 0 else 0
                if iou > 0.01:
                    iou_matrix[(pred_idx, gt_id)] = iou

        pred_to_best_gt = {}
        gt_to_best_pred = {}

        for (pred_idx, gt_id), iou in iou_matrix.items():
            if pred_idx not in pred_to_best_gt or iou > pred_to_best_gt[pred_idx][1]:
                pred_to_best_gt[pred_idx] = (gt_id, iou)
            if gt_id not in gt_to_best_pred or iou > gt_to_best_pred[gt_id][1]:
                gt_to_best_pred[gt_id] = (pred_idx, iou)


        missed_gts = []
        for gt_id in gt_instance_ids:
            if gt_id not in gt_to_best_pred or gt_to_best_pred[gt_id][1] < iou_threshold:
                gt_size = len(gt_instance_points[gt_id])
                missed_gts.append((gt_id, gt_size))

        false_positives = []
        for pred_idx in pred_cluster_points.keys():
            if pred_idx not in pred_to_best_gt or pred_to_best_gt[pred_idx][1] < iou_threshold:
                pred_size = len(pred_cluster_points[pred_idx])
                false_positives.append((pred_idx, pred_size))

        gt_to_all_preds = {}
        for (pred_idx, gt_id), iou in iou_matrix.items():
            if iou >= iou_threshold:
                if gt_id not in gt_to_all_preds:
                    gt_to_all_preds[gt_id] = []
                gt_to_all_preds[gt_id].append((pred_idx, iou))

        oversegmented_gts = [(gt_id, preds) for gt_id, preds in gt_to_all_preds.items() if len(preds) > 1]

        pred_to_all_gts = {}
        for (pred_idx, gt_id), iou in iou_matrix.items():
            if iou >= iou_threshold:
                if pred_idx not in pred_to_all_gts:
                    pred_to_all_gts[pred_idx] = []
                pred_to_all_gts[pred_idx].append((gt_id, iou))

        undersegmented_preds = [(pred_idx, gts) for pred_idx, gts in pred_to_all_gts.items() if len(gts) > 1]

        if missed_gts or false_positives or oversegmented_gts or undersegmented_preds:
            log.info(f"    [匹配分析] 区域{area_idx}:")

            if missed_gts:
                missed_info = [(self._format_gt_id(g), f'{s}点') for g, s in missed_gts[:5]]
                log.info(f"      漏检GT ({len(missed_gts)}个): {missed_info}"
                         + (f" ..." if len(missed_gts) > 5 else ""))

            if false_positives:
                log.info(f"      假阳性预测 ({len(false_positives)}个): {[(p, f'{s}点') for p, s in false_positives[:5]]}"
                         + (f" ..." if len(false_positives) > 5 else ""))

            if oversegmented_gts:
                log.info(f"      过分割GT ({len(oversegmented_gts)}个):")
                for gt_id, preds in oversegmented_gts[:3]:
                    pred_info = [(p, f'IoU={i:.2f}') for p, i in sorted(preds, key=lambda x: -x[1])]
                    log.info(f"        {self._format_gt_id(gt_id)} → {pred_info}")

            if undersegmented_preds:
                log.info(f"      欠分割预测 ({len(undersegmented_preds)}个):")
                for pred_idx, gts in undersegmented_preds[:3]:
                    gt_info = [(self._format_gt_id(g), f'IoU={i:.2f}') for g, i in sorted(gts, key=lambda x: -x[1])]
                    log.info(f"        预测{pred_idx} → {gt_info}")

                if not hasattr(self, '_undersegmented_preds_debug'):
                    self._undersegmented_preds_debug = []
                self._undersegmented_preds_debug.append({
                    'area_idx': area_idx,
                    'preds': undersegmented_preds,
                    'batch_clusters_info': batch_clusters_info
                })

        matched_gts = len([gt_id for gt_id in gt_instance_ids if gt_id in gt_to_best_pred and gt_to_best_pred[gt_id][1] >= iou_threshold])
        matched_preds = len([p for p in pred_cluster_points.keys() if p in pred_to_best_gt and pred_to_best_gt[p][1] >= iou_threshold])

        gt_count = len(gt_instance_ids)
        pred_count = len([info for info in batch_clusters_info if info['nontree'] < info['total_points']])
        if gt_count > 0 and pred_count > 0:
            log.info(f"      匹配统计: GT匹配率={matched_gts}/{gt_count} ({100*matched_gts/gt_count:.1f}%), "
                     f"预测匹配率={matched_preds}/{pred_count} ({100*matched_preds/pred_count:.1f}%)")

    def get_cur_ins_pre_label(self, clusters, cluster_scores, predicted_semlabels):
        cur_ins_pre_label = -1 * np.ones_like(predicted_semlabels)
        if clusters:
            if cluster_scores is not None and len(cluster_scores) == len(clusters):
                idx = np.argsort(cluster_scores)
                for i, j in enumerate(idx):
                    cur_ins_pre_label[clusters[j].cpu().numpy()] = i
            else:
                for i, cl in enumerate(clusters):
                    cur_ins_pre_label[cl.cpu().numpy()] = i
        return cur_ins_pre_label

    def block_merging(self, originids, origin_sub_ids, pre_sub_ins, all_pre_ins, max_instance, th_merge, outputs,
                      predicted_sem_labels):

        has_prediction = pre_sub_ins != -1
        if np.any(has_prediction):
            if getattr(self, '_save_debug_files', False):
                if not os.path.exists("viz"):
                    os.mkdir("viz")
                if hasattr(outputs, 'embed_logits'):
                    val_name = join("viz", "block_sub_embed_" + str(self.block_count))
                    embed_i = outputs.embed_logits.cpu().detach().numpy()
                    sample_embed_logits = normalize(embed_i, axis=0)
                    write_ply(val_name,
                              [self._test_area[self.cloud_count].pos[origin_sub_ids].detach().cpu().numpy(),
                               pre_sub_ins.astype('int32'),
                               self._test_area[self.cloud_count].instance_labels[
                                   origin_sub_ids].detach().cpu().numpy().astype('int32'),
                               sample_embed_logits.astype('float32'),
                               predicted_sem_labels.cpu().numpy().astype('int32'),
                               self._test_area[self.cloud_count].y[origin_sub_ids].detach().cpu().numpy().astype('int32')
                               ],
                              ['x', 'y', 'z', 'preins_label', 'ins_gt', 'embed1', 'embed2', 'embed3', 'embed4', 'embed5',
                               'pre_sem_label', 'gt_sem_label'])
                if hasattr(outputs, 'offset_logits'):
                    val_name = join("viz", "block_sub_offset_" + str(self.block_count))
                    offset_i = outputs.offset_logits.cpu().detach().numpy()
                    shifted_cor = offset_i + self._test_area[self.cloud_count].pos[origin_sub_ids].detach().cpu().numpy()
                    write_ply(val_name,
                              [self._test_area[self.cloud_count].pos[origin_sub_ids].detach().cpu().numpy(),
                               pre_sub_ins.astype('int32'),
                               self._test_area[self.cloud_count].instance_labels[
                                   origin_sub_ids].detach().cpu().numpy().astype('int32'),
                               shifted_cor.astype('float32'),
                               predicted_sem_labels.cpu().numpy().astype('int32'),
                               self._test_area[self.cloud_count].y[origin_sub_ids].detach().cpu().numpy().astype('int32')
                               ],
                              ['x', 'y', 'z', 'preins_label', 'ins_gt', 'center_pre_x', 'center_pre_y', 'center_pre_z',
                               'pre_sem_label', 'gt_sem_label'])

            assign_index = knn(self._test_area[self.cloud_count].pos[origin_sub_ids],
                               self._test_area[self.cloud_count].pos[originids], k=1)

            y_idx, x_idx = assign_index

            pre_ins = pre_sub_ins[x_idx.detach().cpu().numpy()]
            if getattr(self, '_save_debug_files', False):
                val_name = join("viz", "block_" + str(self.block_count))
                write_ply(val_name,
                          [self._test_area[self.cloud_count].pos[originids].detach().cpu().numpy(),
                           pre_ins.astype('int32'),
                           ],
                          ['x', 'y', 'z', 'preins_label'])

            t_num_clusters = np.max(pre_ins) + 1
            idx = np.argwhere(all_pre_ins[originids] != -1)
            idx2 = np.argwhere(all_pre_ins[originids] == -1)

            if len(idx) == 0:
                mask_valid = pre_ins != -1
                all_pre_ins[originids[mask_valid]] = pre_ins[mask_valid] + max_instance
                max_instance = max_instance + t_num_clusters
            elif len(idx2) == 0:
                return torch.from_numpy(all_pre_ins), max_instance
            else:
                new_label = pre_ins.reshape(-1)

                for ii_idx in range(t_num_clusters):
                    new_label_ii_idx = originids[np.argwhere(new_label == ii_idx).reshape(-1)]

                    new_has_old_idx = new_label_ii_idx[
                        np.argwhere(all_pre_ins[new_label_ii_idx] != -1)]
                    new_not_old_idx = new_label_ii_idx[
                        np.argwhere(all_pre_ins[new_label_ii_idx] == -1)]
                    if len(new_has_old_idx) == 0:
                        all_pre_ins[new_not_old_idx] = max_instance + 1
                        max_instance = max_instance + 1
                    elif len(new_not_old_idx) == 0:
                        continue
                    else:
                        old_labels_ii = all_pre_ins[new_has_old_idx]
                        un = np.unique(old_labels_ii)
                        max_iou_ii = 0
                        max_iou_ii_oldlabel = 0

                        iou_details = []
                        for ig, g in enumerate(un):
                            idx_old_all = originids[np.argwhere(all_pre_ins[originids] == g).reshape(-1)]
                            union_label_idx = np.union1d(idx_old_all, new_label_ii_idx)
                            inter_label_idx = np.intersect1d(idx_old_all, new_label_ii_idx)
                            iou = float(inter_label_idx.size) / float(union_label_idx.size)
                            iou_details.append((int(g), iou, len(inter_label_idx), len(union_label_idx)))
                            if iou > max_iou_ii:
                                max_iou_ii = iou
                                max_iou_ii_oldlabel = g

                        high_iou_count = sum(1 for _, iou, _, _ in iou_details if iou > 0.3)

                        if len(un) > 1 and high_iou_count > 1:
                            all_pre_ins[new_not_old_idx] = max_instance + 1
                            max_instance = max_instance + 1
                        elif max_iou_ii > th_merge:
                            all_pre_ins[new_not_old_idx] = max_iou_ii_oldlabel
                        else:
                            all_pre_ins[new_not_old_idx] = max_instance + 1
                            max_instance = max_instance + 1
        unique_preds = np.unique(all_pre_ins[originids])
        unique_preds = unique_preds[unique_preds != -1]
        return torch.from_numpy(all_pre_ins), max_instance

    def _merge_clusters_by_center_distance(self, pos, ins_pred, sem_pred, distance_threshold=2.0, debug_ids=None):
        unique_ids = torch.unique(ins_pred)
        valid_ids = unique_ids[(unique_ids > 0) & (unique_ids != -1)]

        if len(valid_ids) <= 1:
            return ins_pred

        centers_xy = {}
        centers_3d = {}
        sizes = {}
        for tid in valid_ids:
            mask = ins_pred == tid
            cluster_pos = pos[mask]
            centers_xy[tid.item()] = cluster_pos[:, :2].mean(dim=0)
            centers_3d[tid.item()] = cluster_pos.mean(dim=0)
            sizes[tid.item()] = mask.sum().item()

        ids_list = list(centers_xy.keys())
        n_clusters = len(ids_list)
        center_array_xy = torch.stack([centers_xy[id] for id in ids_list])

        dist_matrix = torch.cdist(center_array_xy, center_array_xy)

        if debug_ids:
            for pair in debug_ids:
                if len(pair) >= 2:
                    id1, id2 = int(pair[0]), int(pair[1])
                    if id1 in centers_xy and id2 in centers_xy:
                        idx1 = ids_list.index(id1)
                        idx2 = ids_list.index(id2)
                        dist_xy = dist_matrix[idx1, idx2].item()
                        log.info("[DEBUG 距离合并] treeID=%d vs treeID=%d:", id1, id2)
                        log.info("  - treeID=%d 点数: %d, XY中心: [%s], 3D中心: [%s]",
                                 id1, sizes[id1], centers_xy[id1], centers_3d[id1])
                        log.info("  - treeID=%d 点数: %d, XY中心: [%s], 3D中心: [%s]",
                                 id2, sizes[id2], centers_xy[id2], centers_3d[id2])
                        log.info("  - XY平面距离: %.3f 米", dist_xy)
                        log.info("  - 阈值: %.3f 米", distance_threshold)
                        log.info("  - 是否合并: %s", dist_xy < distance_threshold)
                    else:
                        log.info("[DEBUG 距离合并] treeID=%d 或 treeID=%d 不存在", id1, id2)

        parent = list(range(n_clusters))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                if sizes[ids_list[px]] >= sizes[ids_list[py]]:
                    parent[py] = px
                else:
                    parent[px] = py

        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                if dist_matrix[i, j] < distance_threshold:
                    union(i, j)

        id_mapping = {}
        for i in range(n_clusters):
            root = find(i)
            root_id = ids_list[root]
            current_id = ids_list[i]
            id_mapping[current_id] = root_id

        merged_ins_pred = ins_pred.clone()
        for old_id, new_id in id_mapping.items():
            if old_id != new_id:
                merged_ins_pred[ins_pred == old_id] = new_id

        n_merged = sum(1 for old, new in id_mapping.items() if old != new)
        if n_merged > 0:
            log.info("[距离合并] 合并了 %d 个聚类，距离阈值=%.2f米", n_merged, distance_threshold)

        return merged_ins_pred

    def _debug_slice_split_for_undersegmentation(self):
        if not hasattr(self, '_undersegmented_preds_debug') or not hasattr(self, '_final_pred_debug'):
            return

        if not self._undersegmented_preds_debug:
            return

        log.info("")
        log.info("".join(["=" for i in range(60)]))
        log.info("[切片分离调试] 分析欠分割预测")
        log.info("".join(["-" for i in range(60)]))

        from scipy.ndimage import maximum_filter, label as scipy_label

        final_debug = self._final_pred_debug[0] if self._final_pred_debug else None
        if final_debug is None:
            log.info("  无最终预测信息")
            return

        debug_mapping = final_debug.get('tree_id_mapping', None)
        if debug_mapping is not None:
            self._tree_id_mapping = debug_mapping
        else:
            orig_labels = final_debug.get('gt_ins_labels_original', None)
            if orig_labels is not None:
                consecutive = final_debug['gt_ins_labels']
                unique_cons = torch.unique(consecutive)
                mapping = {}
                for c_id_t in unique_cons:
                    c_id = c_id_t.item()
                    if c_id <= 0:
                        continue
                    mask = consecutive == c_id_t
                    orig_ids = orig_labels[mask]
                    unique_orig = torch.unique(orig_ids[(orig_ids > 0) & (orig_ids != -1)])
                    if len(unique_orig) == 1:
                        mapping[c_id] = int(unique_orig[0].item())
                if mapping:
                    self._tree_id_mapping = mapping

        pos = final_debug['pos'].numpy()
        full_ins_pred = final_debug['full_ins_pred'].numpy()
        gt_ins_labels = final_debug['gt_ins_labels'].numpy()

        for underseg_info in self._undersegmented_preds_debug:
            area_idx = underseg_info['area_idx']
            preds = underseg_info['preds']

            for pred_idx, matched_gts in preds:
                pred_mask = full_ins_pred == pred_idx
                pred_pos = pos[pred_mask]

                if len(pred_pos) < 100:
                    continue

                xy_range = max(pred_pos[:, 0].max() - pred_pos[:, 0].min(),
                              pred_pos[:, 1].max() - pred_pos[:, 1].min())
                z_range = pred_pos[:, 2].max() - pred_pos[:, 2].min()
                z_min = pred_pos[:, 2].min()
                z_max = pred_pos[:, 2].max()

                log.info(f"  预测{pred_idx}: {len(pred_pos)}点, XY={xy_range:.2f}m, Z={z_range:.2f}m")
                log.info(f"    匹配GT: {[(g, f'IoU={i:.2f}') for g, i in matched_gts]}")

                gt_positions = []
                for gt_id, iou in matched_gts:
                    _gt_id_for_mask = int(gt_id)
                    if self._tree_id_mapping and _gt_id_for_mask in self._tree_id_mapping:
                        _gt_id_for_mask = self._tree_id_mapping[_gt_id_for_mask]
                    gt_mask = gt_ins_labels == _gt_id_for_mask
                    gt_pos = pos[gt_mask]
                    if len(gt_pos) == 0:
                        log.info(f"    {self._format_gt_id(gt_id)}: 空点集，跳过")
                        continue
                    gt_xy_center = gt_pos[:, :2].mean(axis=0)
                    gt_z_range = gt_pos[:, 2].max() - gt_pos[:, 2].min()
                    gt_positions.append((gt_id, gt_xy_center, gt_z_range, len(gt_pos)))
                    log.info(f"    {self._format_gt_id(gt_id)}: {len(gt_pos)}点, XY中心=({gt_xy_center[0]:.2f}, {gt_xy_center[1]:.2f}), Z范围={gt_z_range:.2f}m")

                if len(gt_positions) >= 2:
                    gt1_id, gt1_center, _, _ = gt_positions[0]
                    gt2_id, gt2_center, _, _ = gt_positions[1]
                    center_dist = np.sqrt((gt1_center[0] - gt2_center[0])**2 + (gt1_center[1] - gt2_center[1])**2)
                    log.info(f"    {self._format_gt_id(gt1_id)}与{self._format_gt_id(gt2_id)}的XY中心距离: {center_dist:.2f}m")

                slice_step = 0.3
                slice_z_values = np.arange(z_min + slice_step, z_max, slice_step)

                if len(slice_z_values) < 5:
                    log.info(f"    切片数={len(slice_z_values)} < 5，无法进行切片分析")
                    continue

                log.info(f"    切片分析: {len(slice_z_values)}个切片")

                n_peaks_per_slice = []
                for slice_z in slice_z_values[:10]:
                    z_mask = (pred_pos[:, 2] >= slice_z - slice_step/2) & \
                             (pred_pos[:, 2] < slice_z + slice_step/2)
                    slice_xy = pred_pos[z_mask, :2]

                    if len(slice_xy) < 10:
                        continue

                    x_min, x_max = slice_xy[:, 0].min() - 0.5, slice_xy[:, 0].max() + 0.5
                    y_min, y_max = slice_xy[:, 1].min() - 0.5, slice_xy[:, 1].max() + 0.5

                    grid_resolution = 0.1
                    x_bins = max(10, int((x_max - x_min) / grid_resolution))
                    y_bins = max(10, int((y_max - y_min) / grid_resolution))

                    density, _, _ = np.histogram2d(
                        slice_xy[:, 0], slice_xy[:, 1],
                        bins=[x_bins, y_bins],
                        range=[[x_min, x_max], [y_min, y_max]]
                    )

                    min_peak_distance = 0.4
                    footprint_size = max(3, int(min_peak_distance / grid_resolution))
                    local_max = maximum_filter(density, size=footprint_size)
                    peaks = (density == local_max) & (density > density.max() * 0.2)

                    labeled_peaks, n_peaks = scipy_label(peaks)
                    n_peaks_per_slice.append(n_peaks)

                if n_peaks_per_slice:
                    slices_with_2plus_peaks = sum(1 for n in n_peaks_per_slice if n >= 2)
                    log.info(f"    峰值统计: 平均{np.mean(n_peaks_per_slice):.1f}个峰值/切片, "
                             f"{slices_with_2plus_peaks}/{len(n_peaks_per_slice)}个切片有≥2个峰值")

                    if slices_with_2plus_peaks >= 3:
                        log.info(f"    → 切片分离可能有效！但未被触发，检查触发条件")
                    else:
                        log.info(f"    → 切片分离条件不满足：峰值数不足")

        log.info("".join(["=" for i in range(60)]))

    def non_max_suppression(self, ious, scores, threshold):
        ixs = scores.argsort()[::-1]
        pick = []
        while len(ixs) > 0:
            i = ixs[0]
            pick.append(i)
            iou = ious[i, ixs[1:]]
            remove_ixs = np.where(iou > threshold)[0] + 1
            ixs = np.delete(ixs, remove_ixs)
            ixs = np.delete(ixs, 0)
        return pick

    def block_merging_by_score(self, all_scores, all_clusters, new_scores, new_clusters, originids, origin_sub_ids):
        if not new_clusters:
            return all_clusters, all_scores

        assign_index = knn(self._test_area[self.cloud_count].pos[origin_sub_ids],
                           self._test_area[self.cloud_count].pos[originids], k=1)
        y_idx, x_idx = assign_index
        new_clusters_backp = []
        for i, cluster in enumerate(new_clusters):
            indices = torch.zeros_like(originids, dtype=torch.uint8).to(cluster.device)
            for elem in cluster:
                indices = indices | (x_idx == elem)
            new_clusters_backp.append(originids[indices].to(cluster.device))

        nms_threshold = th_merge
        all_prop_to_be_merged = all_clusters + new_clusters_backp
        if all_scores is None:
            all_prop_scores = new_scores
        else:
            all_prop_scores = torch.cat((all_scores, new_scores))

        n_prop = len(all_prop_to_be_merged)
        cross_ious = np.identity(n_prop)
        for i, cluster_i in enumerate(all_prop_to_be_merged[:-2]):
            t1 = cluster_i.cpu().numpy()
            j = i + 1
            t2 = all_prop_to_be_merged[j].cpu().numpy()
            intersection = np.intersect1d(t1, t2).shape[0]
            union = np.union1d(t1, t2).shape[0]
            iou = intersection / union
            cross_ious[i][j] = iou
            cross_ious[j][i] = iou
        pick_idxs = self.non_max_suppression(cross_ious, all_prop_scores.cpu().numpy(), nms_threshold)
        all_scores = []
        all_clusters = []
        for i in pick_idxs:
            all_clusters.append(all_prop_to_be_merged[i])
        all_scores = all_prop_scores[pick_idxs]
        return all_clusters, all_scores

    def finalise(self, full_res=False, vote_miou=True, ply_output="", track_instances=True, **kwargs):
        if vote_miou and self._test_area:
            for i, test_area_i in enumerate(self._test_area):
                per_class_iou = self._confusion_matrix.get_intersection_union_per_class()[0]
                self._iou_per_class = {
                    i: "{:.2f}".format(100 * v)
                    for i, v in enumerate(per_class_iou)
                }
                test_area_i = test_area_i.to("cpu")
                c = ConfusionMatrix(self._num_classes)
                has_prediction = test_area_i.prediction_count > 0
                gt = test_area_i.y[has_prediction].numpy()
                pred = torch.argmax(test_area_i.votes[has_prediction], 1).numpy()
                gt_effect = gt >= 0
                c.count_predicted_batch(gt[gt_effect], pred[gt_effect])
                self._vote_miou = c.get_average_intersection_union() * 100

                if ply_output:
                    has_prediction = test_area_i.prediction_count > 0
                    self._dataset.to_ply(
                        test_area_i.pos[has_prediction].cpu(),
                        torch.argmax(test_area_i.votes[has_prediction], 1).cpu().numpy(),
                        ply_output + ("_{}.ply".format(i)),
                    )

                    full_pred = knn_interpolate(
                        test_area_i.votes[has_prediction], test_area_i.pos[has_prediction], test_area_i.pos, k=1,
                    )
                    self._dataset.to_eval_ply(
                        test_area_i.pos,
                        torch.argmax(full_pred, 1).numpy(),
                        test_area_i.y,
                        "Semantic_results_forEval_{}.ply".format(i),
                    )
                    has_prediction = test_area_i.ins_pre != -1

                    ins_pre_values = test_area_i.ins_pre[has_prediction].cpu().numpy()
                    log.info(f"  [诊断] 下采样预测标签范围: min={ins_pre_values.min()}, max={ins_pre_values.max()}, "
                             f"唯一值数量={len(np.unique(ins_pre_values))}")

                    if hasattr(test_area_i, 'instance_labels') and test_area_i.instance_labels is not None:
                        gt_labels = test_area_i.instance_labels.cpu().numpy()
                        gt_valid = gt_labels[gt_labels > 0]
                        if len(gt_valid) > 0:
                            log.info(f"  [诊断] GT实例标签范围: min={gt_valid.min()}, max={gt_valid.max()}, "
                                     f"唯一值数量={len(np.unique(gt_valid))}")
                            if gt_valid.max() > 100:
                                log.warning(f"  [诊断] 警告: GT实例ID超过100，最大值={gt_valid.max()}")

                        gt_sem = test_area_i.y.cpu().numpy()
                        missed_gts = [14, 17, 18, 29]
                        for gt_id in missed_gts:
                            gt_ins_mask_full = gt_labels == gt_id
                            n_full = gt_ins_mask_full.sum()
                            if n_full == 0:
                                continue
                            gt_ins_mask_sub = gt_labels[has_prediction.cpu().numpy()] == gt_id
                            n_sub = gt_ins_mask_sub.sum()
                            if n_sub > 0:
                                sub_sem_pred = torch.argmax(test_area_i.votes[has_prediction][gt_ins_mask_sub], 1).cpu().numpy()
                                sem_counts = np.bincount(sub_sem_pred, minlength=3)
                                sub_ins_pred = ins_pre_values[gt_ins_mask_sub]
                                n_treeid_0 = (sub_ins_pred == 0).sum()
                                n_treeid_neg1 = (sub_ins_pred == -1).sum()
                                n_treeid_valid = (sub_ins_pred > 0).sum()
                                _v_sub = torch.softmax(test_area_i.votes[has_prediction][gt_ins_mask_sub], dim=1)[:, 1]
                                _p_wood = _v_sub.cpu().numpy()
                                _p10, _p50, _p90 = np.percentile(_p_wood, [10, 50, 90])
                                _frac50 = float((_p_wood > 0.5).mean())
                                _frac30 = float((_p_wood > 0.3).mean())
                                _pmin = float(_p_wood.min())
                                _y_sub = test_area_i.y[has_prediction][gt_ins_mask_sub].cpu().numpy()
                                _sep = ""
                                for _cv, _cn in ((1, "木"), (2, "叶")):
                                    _pm = _p_wood[_y_sub == _cv]
                                    if len(_pm) > 0:
                                        _sep += (f"  [{_cn}点{len(_pm)}: 中位{np.median(_pm):.3f} "
                                                 f"p90={np.percentile(_pm, 90):.3f} >0.3占{float((_pm > 0.3).mean()):.0%}]")
                                log.info(f"  [诊断] {self._format_gt_id(gt_id)}: 全分辨率{n_full}点, 下采样{n_sub}点, 语义预测[nontree={sem_counts[0]},wood={sem_counts[1]},leaf={sem_counts[2]}], treeID[0:{n_treeid_0},-1:{n_treeid_neg1},>0:{n_treeid_valid}]")
                                log.info(f"        └ 语义头P(wood) p10={_p10:.3f} 中位={_p50:.3f} p90={_p90:.3f} min={_pmin:.3f} | "
                                         f">0.5占{_frac50:.0%} >0.3占{_frac30:.0%}")
                                log.info(f"        └ 分离度(阈值召回可行性){_sep}")
                                try:
                                    _wl_all = test_area_i.wl_prob / test_area_i.prediction_count.clamp(min=1).float()
                                    _wl_sub = _wl_all[has_prediction][gt_ins_mask_sub].cpu().numpy()
                                    _w10, _w50, _w90 = np.percentile(_wl_sub, [10, 50, 90])
                                    log.info(f"        └ wood/leaf头P(wood) p10={_w10:.3f} 中位={_w50:.3f} p90={_w90:.3f} min={float(_wl_sub.min()):.3f} | "
                                             f">0.5占{float((_wl_sub > 0.5).mean()):.0%} >0.3占{float((_wl_sub > 0.3).mean()):.0%}")
                                except Exception as _e:
                                    log.info(f"        └ wood/leaf头统计失败: {_e}")
                            else:
                                gt_pos = test_area_i.pos[gt_ins_mask_full].cpu().numpy()
                                sampled_pos = test_area_i.pos[has_prediction].cpu().numpy()
                                from scipy.spatial import cKDTree
                                tree = cKDTree(sampled_pos)
                                distances, _ = tree.query(gt_pos, k=1)
                                log.info(f"  [诊断] {self._format_gt_id(gt_id)}: 全分辨率{n_full}点, 下采样后0点（未被采样）")
                                log.info(f"        GT点距最近采样点距离: min={distances.min():.2f}m, max={distances.max():.2f}m, mean={distances.mean():.2f}m")
                                log.info(f"        GT点位置范围: x=[{gt_pos[:,0].min():.2f}, {gt_pos[:,0].max():.2f}], y=[{gt_pos[:,1].min():.2f}, {gt_pos[:,1].max():.2f}], z=[{gt_pos[:,2].min():.2f}, {gt_pos[:,2].max():.2f}]")

                    self._dataset.to_ins_ply(
                        test_area_i.pos[has_prediction].cpu(),
                        test_area_i.ins_pre[has_prediction].cpu().numpy(),
                        "Instance_subsample_{}.ply".format(i),
                    )

                    assign_index = knn(test_area_i.pos[has_prediction], test_area_i.pos, k=1)


                    y_idx, x_idx = assign_index

                    full_ins_pred = test_area_i.ins_pre[has_prediction][x_idx]

                    full_ins_pred = torch.reshape(full_ins_pred, (-1,))

                    pre_sem_labels_full = torch.argmax(full_pred, 1)

                    mat_pos = torch.sub(test_area_i.pos[has_prediction][x_idx], test_area_i.pos[y_idx])
                    mat_pos = mat_pos.pow(2)
                    mat_pos = torch.sum(mat_pos, 1)
                    mat_pos = mat_pos.sqrt()
                    idx_in_cur = mat_pos > 1
                    full_ins_pred[idx_in_cur] = -1


                    for idx, l in enumerate(self._dataset.stuff_classes):
                        idx_in_cur = (pre_sem_labels_full == l).nonzero(as_tuple=True)[0].numpy().astype(int)
                        valid_idx = idx_in_cur[idx_in_cur < len(full_ins_pred)]
                        full_ins_pred[valid_idx] = 0


                    unique_predicted_inslabels = torch.unique(full_ins_pred)
                    for l in unique_predicted_inslabels:
                        if l == -1:
                            continue
                        label_mask_l = full_ins_pred == l
                        size_l = full_ins_pred[label_mask_l].shape[0]
                        if size_l < 10:
                            full_ins_pred[label_mask_l] = -1


                    unassigned_wood_mask = (full_ins_pred <= 0) & (pre_sem_labels_full == 1)
                    if unassigned_wood_mask.any():
                        assigned_mask = full_ins_pred > 0
                        if assigned_mask.any():
                            unassigned_pos = test_area_i.pos[unassigned_wood_mask]
                            assigned_pos = test_area_i.pos[assigned_mask]
                            assigned_labels = full_ins_pred[assigned_mask]
                            from scipy.spatial import cKDTree
                            tree = cKDTree(assigned_pos.cpu().numpy())
                            _, nearest_idx = tree.query(unassigned_pos.cpu().numpy(), k=1)
                            nearest_labels = assigned_labels[nearest_idx]
                            full_ins_pred[unassigned_wood_mask] = nearest_labels

                    distance_merge_threshold = kwargs.get('distance_merge_threshold', 2.0)
                    debug_merge_ids = kwargs.get('debug_merge_ids', None)
                    full_ins_pred = self._merge_clusters_by_center_distance(
                        test_area_i.pos, full_ins_pred, pre_sem_labels_full,
                        distance_threshold=distance_merge_threshold,
                        debug_ids=debug_merge_ids
                    )


                    diag_ins_pred = full_ins_pred
                    diag_sem_pred = pre_sem_labels_full
                    unique_pred = torch.unique(diag_ins_pred)
                    pred_clusters_local = []
                    for pid in unique_pred:
                        if pid <= 0:
                            continue
                        mask = diag_ins_pred == pid
                        if (diag_sem_pred[mask] == 0).all():
                            continue
                        pred_clusters_local.append(torch.where(mask)[0])
                    unique_gt = torch.unique(test_area_i.instance_labels)
                    gt_clusters_local = []
                    gt_id_list_local = []
                    gt_size_list_local = []
                    for gid in unique_gt:
                        if gid <= 0:
                            continue
                        mask = test_area_i.instance_labels == gid
                        if mask.sum() == 0:
                            continue
                        gt_clusters_local.append(torch.where(mask)[0])
                        gt_id_list_local.append(gid.item())
                        gt_size_list_local.append(mask.sum().item())

                    total_gt_d = len(gt_clusters_local)
                    total_pred_d = len(pred_clusters_local)

                    if pred_clusters_local and gt_clusters_local:
                        pts_in_pred_d = []
                        for g in pred_clusters_local:
                            tmp = torch.zeros_like(diag_ins_pred, dtype=torch.bool)
                            tmp[g] = True
                            pts_in_pred_d.append(tmp)
                        pts_in_gt_d = []
                        for g in gt_clusters_local:
                            tmp = torch.zeros_like(test_area_i.instance_labels, dtype=torch.bool)
                            tmp[g] = True
                            pts_in_gt_d.append(tmp)

                        iou_matrix_d = np.zeros((total_pred_d, total_gt_d))
                        for ip, ins_pred_m in enumerate(pts_in_pred_d):
                            for ig, ins_gt_m in enumerate(pts_in_gt_d):
                                inter = (ins_pred_m & ins_gt_m).sum().item()
                                union = (ins_pred_m | ins_gt_m).sum().item()
                                iou_matrix_d[ip, ig] = inter / union if union > 0 else 0

                        best_iou_per_pred_d = iou_matrix_d.max(axis=1)
                        best_gt_per_pred_d = iou_matrix_d.argmax(axis=1)

                        matched_gt_d = set()
                        tp_d = 0
                        fp_d = 0
                        fp_indices_d = []
                        match_ious_d = []

                        pred_order_d = np.argsort(-best_iou_per_pred_d)
                        for ip in pred_order_d:
                            iou_max = best_iou_per_pred_d[ip]
                            gt_idx = int(best_gt_per_pred_d[ip])
                            if iou_max >= 0.5 and gt_idx not in matched_gt_d:
                                tp_d += 1
                                matched_gt_d.add(gt_idx)
                                match_ious_d.append(float(iou_max))
                            else:
                                fp_d += 1
                                fp_indices_d.append(ip)

                        fn_d = total_gt_d - tp_d

                        fn_list_d = []
                        for ig in range(total_gt_d):
                            if ig in matched_gt_d:
                                continue
                            best_iou = float(iou_matrix_d[:, ig].max())
                            best_pred = int(iou_matrix_d[:, ig].argmax())
                            fn_list_d.append({
                                'gt_id': gt_id_list_local[ig] if ig < len(gt_id_list_local) else -1,
                                'gt_size': gt_size_list_local[ig] if ig < len(gt_size_list_local) else 0,
                                'best_iou': best_iou,
                                'best_pred_size': len(pred_clusters_local[best_pred]) if best_pred < len(pred_clusters_local) else 0
                            })

                        fp_list_d = []
                        for ip in fp_indices_d:
                            best_iou = float(iou_matrix_d[ip].max())
                            best_gt = int(best_gt_per_pred_d[ip])
                            gt_id = gt_id_list_local[best_gt] if best_gt < len(gt_id_list_local) else -1
                            gt_s = gt_size_list_local[best_gt] if best_gt < len(gt_size_list_local) else 0
                            fp_list_d.append({
                                'pred_idx': ip,
                                'pred_size': len(pred_clusters_local[ip]) if ip < len(pred_clusters_local) else 0,
                                'best_iou': best_iou,
                                'best_gt_id': gt_id,
                                'best_gt_size': gt_s
                            })

                        prec_d = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0
                        rec_d = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0
                        f1_d = 2 * prec_d * rec_d / (prec_d + rec_d) if (prec_d + rec_d) > 0 else 0
                        log.info(f"  [F1归因] F1={f1_d:.3f} (TP={tp_d}, FP={fp_d}, FN={fn_d}, GT={total_gt_d}, Pred={total_pred_d})")
                        for f in fn_list_d:
                            log.info(f"    [FN] GT Tree{f['gt_id']}({f['gt_size']}点): 半覆盖best IoU={f['best_iou']:.2f} 预测#{f['best_pred_size']}(欠分割/碎片)")
                        for f in fp_list_d:
                            log.info(f"    [FP] 预测#{f['pred_idx']}({f['pred_size']}点): best GT=Tree{f['best_gt_id']} IoU={f['best_iou']:.2f}(未达阈值)")

                    metrics, wood_metrics = self._compute_instance_metrics_from_labels(
                        full_ins_pred,
                        pre_sem_labels_full,
                        test_area_i.instance_labels,
                        test_area_i.y,
                        iou_threshold=self._iou_threshold,
                        prefix=f"  [距离合并后-区域{i}]"
                    )
                    if not hasattr(self, '_distance_merge_metrics'):
                        self._distance_merge_metrics = []
                    self._distance_merge_metrics.append({
                        'region': i,
                        'cov': metrics[0],
                        'prec': metrics[1],
                        'rec': metrics[2],
                        'F1': metrics[3],
                        'wood_cov': wood_metrics[0],
                        'wood_prec': wood_metrics[1],
                        'wood_rec': wood_metrics[2],
                        'wood_F1': wood_metrics[3],
                    })

                    if not hasattr(self, '_final_pred_debug'):
                        self._final_pred_debug = []

                    _tree_id_map = getattr(self, '_tree_id_mapping', None)
                    if _tree_id_map is None:
                        _tree_id_map = getattr(test_area_i, 'tree_id_mapping', None)
                    if isinstance(_tree_id_map, list) and len(_tree_id_map) > 0:
                        _tree_id_map = _tree_id_map[0] if isinstance(_tree_id_map[0], dict) else None

                    self._final_pred_debug.append({
                        'area_idx': i,
                        'pos': test_area_i.pos.clone(),
                        'full_ins_pred': full_ins_pred.clone(),
                        'gt_ins_labels': test_area_i.instance_labels.clone(),
                        'tree_id_mapping': _tree_id_map,
                        'gt_ins_labels_original': getattr(test_area_i, 'original_instance_labels', None),
                    })

                    final_unique_ids = torch.unique(full_ins_pred)
                    final_tree_ids = final_unique_ids[(final_unique_ids > 0) & (final_unique_ids != -1)]
                    log.info(f"  区域 {i} 最终 treeID (PLY输出): {sorted(final_tree_ids.tolist())} (共{len(final_tree_ids)}个)")

                    ins_pred_np = full_ins_pred.numpy()
                    unique_preds = np.unique(ins_pred_np)
                    log.info(f"  [诊断] 保存前 full_ins_pred 范围: min={ins_pred_np.min()}, max={ins_pred_np.max()}, "
                             f"唯一值={unique_preds[:20].tolist()}{'...' if len(unique_preds) > 20 else ''}")

                    if ins_pred_np.max() > 1000:
                        log.warning(f"  [诊断] 警告: 发现异常大值，可能是-1被转换为{ins_pred_np.max()}")
                    if np.any(ins_pred_np == 255):
                        log.warning(f"  [诊断] 警告: 发现值255，数量={np.sum(ins_pred_np == 255)}")

                    self._dataset.to_eval_ply(
                        test_area_i.pos,
                        full_ins_pred.numpy(),
                        test_area_i.instance_labels,
                        "Instance_Results_forEval{}.ply".format(i),
                    )

                    self._dataset.final_eval(
                        torch.argmax(full_pred, 1).numpy(),
                        full_ins_pred.numpy(),
                        full_ins_pred.numpy(),
                        test_area_i.y,
                        test_area_i.instance_labels,
                        "Evaluation_{}".format(i),
                    )
                    things_idx = full_ins_pred != -1
                    if things_idx.sum() > 0:
                        self._dataset.to_ins_ply(
                            test_area_i.pos[things_idx],
                            full_ins_pred[things_idx].numpy(),
                            "Instance_results_withColor_{}.ply".format(i),
                        )

        if not track_instances:
            return

        rec, _, ap = self._ap_meter.eval(self._iou_threshold)
        self._ap = OrderedDict(sorted(ap.items()))

        self._rec = OrderedDict({})
        for key, val in sorted(rec.items()):
            try:
                value = val[-1]
            except TypeError:
                value = val
            self._rec[key] = value

    @staticmethod
    def _compute_acc(clusters, predicted_labels, labels, batch, num_instances, iou_threshold):
        iou_values, gt_ids = instance_iou(clusters, labels.instance_labels, batch).max(1)
        gt_ids += 1
        instance_offsets = torch.cat((torch.tensor([0]).to(num_instances.device), num_instances.cumsum(-1)))
        tp = 0
        fp = 0
        for i, iou in enumerate(iou_values):
            if iou < iou_threshold:
                fp += 1
                continue

            sample_idx = batch[clusters[i][0]]
            sample_mask = batch == sample_idx
            instance_offset = instance_offsets[sample_idx]
            gt_mask = labels.instance_labels[sample_mask] == (gt_ids[i] - instance_offset)
            gt_classes = labels.y[sample_mask][torch.nonzero(gt_mask, as_tuple=False)]
            if gt_classes.numel() == 0:
                fp += 1
                continue
            gt_classes, counts = torch.unique(gt_classes, return_counts=True)
            gt_class = gt_classes[counts.max(-1)[1]]
            pred_class = torch.mode(predicted_labels[clusters[i]])
            if gt_class == pred_class[0]:
                tp += 1
            else:
                fp += 1
        acc = tp / len(clusters)
        tp = tp / torch.sum(labels.num_instances).cpu().item()
        fp = fp / torch.sum(labels.num_instances).cpu().item()
        return tp, fp, acc

    @staticmethod
    def _compute_eval(clusters, predicted_labels, labels, batch, num_instances, num_classe, iou_threshold):


        pts_in_pred = []
        for i, g in enumerate(clusters):
            if i == 0:
                cluster_sem_labels = predicted_labels[g]
                if (cluster_sem_labels == 0).all():
                    continue
            tmp = torch.zeros_like(predicted_labels, dtype=torch.bool)
            tmp[g] = True
            pts_in_pred.append(tmp)

        pts_in_gt = []
        unique_in_batch = torch.unique(batch)

        debug_gt_info = []
        for s in unique_in_batch:
            batch_mask = batch == s
            un = torch.unique(labels.instance_labels[batch_mask])
            for ig, g in enumerate(un):
                if g == -1 or g == 0:
                    continue
                tmp = (labels.instance_labels == g) & batch_mask.to(num_instances.device)
                num_pts = int(tmp.sum().item())
                if num_pts == 0:
                    continue
                pts_in_gt.append(tmp)
                debug_gt_info.append((int(s.item()), g.item(), num_pts))

        total_gt_ins = len(pts_in_gt)

        all_gt_sizes = [info[2] for info in debug_gt_info]
        if all_gt_sizes:
            pass

        if not pts_in_pred or not pts_in_gt:
            return torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.)

        iou_matrix = np.zeros((len(pts_in_pred), len(pts_in_gt)))
        for ip, ins_pred in enumerate(pts_in_pred):
            for ig, ins_gt in enumerate(pts_in_gt):
                union = (ins_pred | ins_gt)
                intersect = (ins_pred & ins_gt)
                iou_matrix[ip, ig] = float(torch.sum(intersect)) / max(torch.sum(union).item(), 1e-6)

        valid_ious = iou_matrix[iou_matrix > 0]
        if len(valid_ious) > 0:
            pass

        best_iou_per_pred = iou_matrix.max(axis=1)
        best_gt_per_pred = iou_matrix.argmax(axis=1)

        matched_gt = set()
        tp = 0
        fp = 0
        tpsins = []
        fpsins = []
        match_quality = []

        pred_order = np.argsort(-best_iou_per_pred)

        for ip in pred_order:
            iou_max = best_iou_per_pred[ip]
            gt_idx = best_gt_per_pred[ip]

            if iou_max >= iou_threshold and gt_idx not in matched_gt:
                tp += 1
                matched_gt.add(gt_idx)
                tpsins.append(1)
                fpsins.append(0)
                match_quality.append(iou_max)
            else:
                fp += 1
                tpsins.append(0)
                fpsins.append(0)
                match_quality.append(0)

        total_pred = len(pts_in_pred)
        total_tp = tp
        total_fp = fp


        if total_gt_ins == 0:
            rec = torch.tensor(0.)
        else:
            rec = torch.tensor(total_tp / total_gt_ins)

        if (total_tp + total_fp) == 0:
            prec = torch.tensor(0.)
        else:
            prec = torch.tensor(total_tp / (total_tp + total_fp))

        if (prec + rec) == 0:
            F1_score = torch.tensor(0.)
        else:
            F1_score = (2 * prec * rec / (prec + rec))

        IoU_Tp = sum(match_quality)
        SQ = IoU_Tp / total_tp if total_tp > 0 else torch.tensor(0.)

        PQ = SQ * (2 * prec * rec / (prec + rec + 1e-6))
        PQStar = PQ

        mean_cov = 0
        if len(pts_in_gt) > 0:
            best_iou_per_gt = iou_matrix.max(axis=0)
            mean_cov = np.mean(best_iou_per_gt)


        return torch.tensor(mean_cov), torch.tensor(mean_cov), prec, rec, F1_score

    def _diagnose_f1(self, clusters, predicted_labels, labels, batch, iou_threshold):
        pts_in_pred = []
        for i, g in enumerate(clusters):
            if i == 0:
                cluster_sem_labels = predicted_labels[g]
                if (cluster_sem_labels == 0).all():
                    continue
            tmp = torch.zeros_like(predicted_labels, dtype=torch.bool)
            tmp[g] = True
            pts_in_pred.append(tmp)

        pts_in_gt = []
        gt_id_list = []
        gt_size_list = []
        unique_in_batch = torch.unique(batch)
        for s in unique_in_batch:
            batch_mask = batch == s
            un = torch.unique(labels.instance_labels[batch_mask])
            for g in un:
                if g == -1 or g == 0:
                    continue
                tmp = (labels.instance_labels == g) & batch_mask.to(labels.instance_labels.device)
                num_pts = int(tmp.sum().item())
                if num_pts == 0:
                    continue
                pts_in_gt.append(tmp)
                gt_id_list.append(g.item())
                gt_size_list.append(num_pts)

        total_gt = len(pts_in_gt)
        total_pred = len(pts_in_pred)
        result = {'total_gt': total_gt, 'total_pred': total_pred, 'tp': 0, 'fp': total_pred,
                  'fn': total_gt, 'fp_list': [], 'fn_list': [], 'match_iou_list': [],
                  'multi_hit_preds': [], 'fn_by_size': {'small<50': 0, 'mid<200': 0, 'big>=200': 0},
                  'gt_size_list': gt_size_list}

        if not pts_in_pred or not pts_in_gt:
            return result

        iou_matrix = np.zeros((total_pred, total_gt))
        for ip, ins_pred in enumerate(pts_in_pred):
            for ig, ins_gt in enumerate(pts_in_gt):
                union = (ins_pred | ins_gt)
                intersect = (ins_pred & ins_gt)
                iou_matrix[ip, ig] = float(torch.sum(intersect)) / max(torch.sum(union).item(), 1e-6)

        best_iou_per_pred = iou_matrix.max(axis=1)
        best_gt_per_pred = iou_matrix.argmax(axis=1)

        matched_gt = set()
        tp = 0
        fp = 0
        match_iou_list = []
        fp_pred_indices = []

        pred_order = np.argsort(-best_iou_per_pred)
        for ip in pred_order:
            iou_max = best_iou_per_pred[ip]
            gt_idx = int(best_gt_per_pred[ip])
            if iou_max >= iou_threshold and gt_idx not in matched_gt:
                tp += 1
                matched_gt.add(gt_idx)
                match_iou_list.append(float(iou_max))
            else:
                fp += 1
                fp_pred_indices.append(ip)

        fn = total_gt - tp

        fp_list = []
        for ip in fp_pred_indices:
            best_iou = float(iou_matrix[ip].max())
            best_gt = int(iou_matrix[ip].argmax())
            gt_id = gt_id_list[best_gt] if best_gt < len(gt_id_list) else -1
            gt_s = gt_size_list[best_gt] if best_gt < len(gt_size_list) else 0
            fp_list.append({
                'pred_idx': ip, 'pred_size': len(clusters[ip]) if ip < len(clusters) else 0,
                'best_iou': best_iou, 'best_gt_id': gt_id, 'best_gt_size': gt_s
            })

        fn_list = []
        for ig in range(total_gt):
            if ig in matched_gt:
                continue
            best_iou = float(iou_matrix[:, ig].max())
            best_pred = int(iou_matrix[:, ig].argmax())
            fn_list.append({
                'gt_idx': ig, 'gt_id': gt_id_list[ig] if ig < len(gt_id_list) else -1,
                'gt_size': gt_size_list[ig] if ig < len(gt_size_list) else 0,
                'best_iou': best_iou,
                'best_pred_size': len(clusters[best_pred]) if best_pred < len(clusters) else 0
            })

        multi_hit_preds = []
        for ip in range(total_pred):
            hit_gts = [{'gt_idx': ig, 'gt_id': gt_id_list[ig], 'iou': float(iou_matrix[ip, ig])}
                       for ig in range(total_gt) if iou_matrix[ip, ig] >= iou_threshold]
            if len(hit_gts) > 1:
                multi_hit_preds.append({'pred_idx': ip, 'hits': hit_gts})

        fn_by_size = {'small<50': 0, 'mid<200': 0, 'big>=200': 0}
        for fi in fn_list:
            s = fi['gt_size']
            if s < 50:
                fn_by_size['small<50'] += 1
            elif s < 200:
                fn_by_size['mid<200'] += 1
            else:
                fn_by_size['big>=200'] += 1

        return {'total_gt': total_gt, 'total_pred': total_pred, 'tp': tp, 'fp': fp, 'fn': fn,
                'fp_list': fp_list, 'fn_list': fn_list, 'match_iou_list': match_iou_list,
                'multi_hit_preds': multi_hit_preds, 'fn_by_size': fn_by_size, 'gt_size_list': gt_size_list}

    @staticmethod
    def _compute_wood_eval(clusters, predicted_labels, labels, batch, num_instances, num_classe, iou_threshold):
        pts_in_pred = []
        for g in clusters:
            tmp = torch.zeros_like(predicted_labels, dtype=torch.bool)
            tmp[g] = True
            if (predicted_labels[g] == 1).any():
                pts_in_pred.append(tmp)

        pts_in_gt = []
        unique_in_batch = torch.unique(batch)
        for s in unique_in_batch:
            batch_mask = batch == s
            un = torch.unique(labels.instance_labels[batch_mask])
            for g in un:
                if g <= 0:
                    continue
                tmp = (labels.instance_labels == g) & batch_mask.to(num_instances.device)
                if tmp.sum() == 0:
                    continue
                sem_labels = labels.y[tmp]
                if (sem_labels == 1).any():
                    pts_in_gt.append(tmp)

        total_gt_ins = len(pts_in_gt)

        if not pts_in_pred or not pts_in_gt:
            return (torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))

        iou_matrix = np.zeros((len(pts_in_pred), len(pts_in_gt)))
        for i, pred_mask in enumerate(pts_in_pred):
            for j, gt_mask in enumerate(pts_in_gt):
                intersection = (pred_mask & gt_mask).sum().item()
                union = (pred_mask | gt_mask).sum().item()
                if union > 0:
                    iou_matrix[i, j] = intersection / union

        best_iou_per_pred = iou_matrix.max(axis=1)
        best_gt_per_pred = iou_matrix.argmax(axis=1)
        matched_gt = set()
        tp = 0
        fp = 0

        pred_order = np.argsort(-best_iou_per_pred)
        for ip in pred_order:
            iou_max = best_iou_per_pred[ip]
            gt_idx = best_gt_per_pred[ip]
            if iou_max >= iou_threshold and gt_idx not in matched_gt:
                tp += 1
                matched_gt.add(gt_idx)
            else:
                fp += 1

        total_pred = len(pts_in_pred)

        rec = torch.tensor(tp / total_gt_ins) if total_gt_ins > 0 else torch.tensor(0.)
        prec = torch.tensor(tp / (tp + fp)) if (tp + fp) > 0 else torch.tensor(0.)
        F1_score = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else torch.tensor(0.)

        mean_cov = 0.
        if len(pts_in_gt) > 0:
            best_iou_per_gt = iou_matrix.max(axis=0)
            mean_cov = np.mean(best_iou_per_gt)

        return torch.tensor(mean_cov), prec, rec, F1_score

    def _compute_instance_metrics_from_labels(self, ins_pred, sem_pred, gt_instance_labels, gt_sem_labels,
                                                iou_threshold=0.5, prefix=""):
        def ins_to_clusters(ins_labels, sem_labels):
            unique_ids = torch.unique(ins_labels)
            clusters = []
            for id in unique_ids:
                if id <= 0 or id == -1:
                    continue
                mask = ins_labels == id
                indices = torch.where(mask)[0]
                if (sem_labels[indices] == 0).all():
                    continue
                clusters.append(indices)
            return clusters

        pred_clusters = ins_to_clusters(ins_pred, sem_pred)

        unique_gt_ids = torch.unique(gt_instance_labels)
        gt_clusters = []
        for id in unique_gt_ids:
            if id <= 0:
                continue
            mask = gt_instance_labels == id
            indices = torch.where(mask)[0]
            gt_clusters.append(indices)

        if len(pred_clusters) == 0 or len(gt_clusters) == 0:
            log.info(f"{prefix} 无有效聚类，跳过指标计算")
            return (0, 0, 0, 0), (0, 0, 0, 0)

        n_pred = len(pred_clusters)
        n_gt = len(gt_clusters)
        iou_matrix = np.zeros((n_pred, n_gt))

        for i, pred_cl in enumerate(pred_clusters):
            pred_set = set(pred_cl.cpu().numpy().tolist())
            for j, gt_cl in enumerate(gt_clusters):
                gt_set = set(gt_cl.cpu().numpy().tolist())
                inter = len(pred_set & gt_set)
                union = len(pred_set | gt_set)
                iou_matrix[i, j] = inter / union if union > 0 else 0

        tp = 0
        fp = 0
        matched_gt = set()
        for i in range(n_pred):
            max_iou = iou_matrix[i].max() if n_gt > 0 else 0
            max_gt_idx = iou_matrix[i].argmax() if n_gt > 0 else -1
            if max_iou >= iou_threshold:
                tp += 1
                matched_gt.add(max_gt_idx)
            else:
                fp += 1

        total_gt_ins = n_gt
        total_pred = n_pred

        rec = tp / total_gt_ins if total_gt_ins > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        F1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

        mean_cov = np.mean(iou_matrix.max(axis=0)) if n_gt > 0 else 0

        wood_pred_clusters = []
        for cl in pred_clusters:
            if (sem_pred[cl] == 1).any():
                wood_pred_clusters.append(cl)

        wood_gt_clusters = []
        for cl in gt_clusters:
            if (gt_sem_labels[cl] == 1).any():
                wood_gt_clusters.append(cl)

        n_wood_pred = len(wood_pred_clusters)
        n_wood_gt = len(wood_gt_clusters)

        if n_wood_pred > 0 and n_wood_gt > 0:
            wood_iou_matrix = np.zeros((n_wood_pred, n_wood_gt))
            for i, pred_cl in enumerate(wood_pred_clusters):
                pred_set = set(pred_cl.cpu().numpy().tolist())
                for j, gt_cl in enumerate(wood_gt_clusters):
                    gt_set = set(gt_cl.cpu().numpy().tolist())
                    inter = len(pred_set & gt_set)
                    union = len(pred_set | gt_set)
                    wood_iou_matrix[i, j] = inter / union if union > 0 else 0

            wood_tp = 0
            wood_fp = 0
            matched_wood_gt = set()
            for i in range(n_wood_pred):
                max_iou = wood_iou_matrix[i].max() if n_wood_gt > 0 else 0
                max_gt_idx = wood_iou_matrix[i].argmax() if n_wood_gt > 0 else -1
                if max_iou >= iou_threshold:
                    wood_tp += 1
                    matched_wood_gt.add(max_gt_idx)
                else:
                    wood_fp += 1

            wood_rec = wood_tp / n_wood_gt if n_wood_gt > 0 else 0
            wood_prec = wood_tp / (wood_tp + wood_fp) if (wood_tp + wood_fp) > 0 else 0
            wood_F1 = 2 * wood_prec * wood_rec / (wood_prec + wood_rec) if (wood_prec + wood_rec) > 0 else 0
            wood_cov = np.mean(wood_iou_matrix.max(axis=0)) if n_wood_gt > 0 else 0
        else:
            wood_cov, wood_prec, wood_rec, wood_F1 = 0, 0, 0, 0

        if prefix:
            log.info(f"[{prefix}指标] Pred={total_pred}, GT={total_gt_ins}, TP={tp}, FP={fp}, Prec={prec:.4f}, Rec={rec:.4f}, F1={F1:.4f}")
            log.info(f"[{prefix}Wood指标] PredWood={n_wood_pred}, GTWood={n_wood_gt}, WoodF1={wood_F1:.4f}")

        return (mean_cov, prec, rec, F1), (wood_cov, wood_prec, wood_rec, wood_F1)

    def _compute_full_miou(self):
        self._full_vote_miou = self._full_confusion.get_average_intersection_union() * 100

    @staticmethod
    def _extract_clusters(outputs, min_cluster_points):
        valid_cluster_idx, clusters = outputs.get_instances(min_cluster_points=min_cluster_points)
        return clusters, valid_cluster_idx

    @staticmethod
    def _pred_instances_per_scan(clusters, predicted_labels, scores, batch, scan_id_offset):
        ones = torch.ones_like(batch)
        sample_sizes = torch.cat((torch.tensor([0]).to(batch.device), scatter_add(ones, batch)))
        offsets = sample_sizes.cumsum(dim=-1).cpu().numpy()

        instances = []
        for i, cl in enumerate(clusters):
            sample_idx = batch[cl[0]].item()
            scan_id = sample_idx + scan_id_offset
            indices = cl.cpu().numpy() - offsets[sample_idx]
            if scores == None:
                instances.append(
                    _Instance(
                        classname=predicted_labels[cl[0]].item(), score=-1, indices=indices, scan_id=scan_id
                    )
                )
            else:
                instances.append(
                    _Instance(
                        classname=predicted_labels[cl[0]].item(), score=scores[i].item(), indices=indices,
                        scan_id=scan_id
                    )
                )
        return instances

    @staticmethod
    def _gt_instances_per_scan(instance_labels, gt_labels, batch, scan_id_offset):
        batch_size = batch[-1] + 1
        instances = []
        for b in range(batch_size):
            sample_mask = batch == b
            instances_in_sample = instance_labels[sample_mask]
            gt_labels_sample = gt_labels[sample_mask]
            num_instances = torch.max(instances_in_sample) if instances_in_sample.numel() > 0 else 0
            scan_id = b + scan_id_offset
            for i in range(num_instances):
                instance_indices = torch.where(instances_in_sample == i + 1)[0].cpu().numpy()
                if len(instance_indices) == 0:
                    continue
                instances.append(
                    _Instance(
                        classname=gt_labels_sample[instance_indices[0]].item(),
                        score=-1,
                        indices=instance_indices,
                        scan_id=scan_id,
                    )
                )
        return instances

    def get_metrics(self, verbose=False) -> Dict[str, Any]:
        metrics = super().get_metrics(verbose)

        metrics["{}_pos".format(self._stage)] = meter_value(self._pos)
        metrics["{}_neg".format(self._stage)] = meter_value(self._neg)
        metrics["{}_Iacc".format(self._stage)] = meter_value(self._acc_meter)

        metrics["{}_cov".format(self._stage)] = meter_value(self._cov)
        metrics["{}_wcov".format(self._stage)] = meter_value(self._wcov)
        metrics["{}_mIPre".format(self._stage)] = meter_value(self._mIPre)
        metrics["{}_mIRec".format(self._stage)] = meter_value(self._mIRec)
        metrics["{}_F1".format(self._stage)] = meter_value(self._F1)

        metrics["{}_wood_cov".format(self._stage)] = meter_value(self._wood_cov)
        metrics["{}_wood_mIPre".format(self._stage)] = meter_value(self._wood_mIPre)
        metrics["{}_wood_mIRec".format(self._stage)] = meter_value(self._wood_mIRec)
        metrics["{}_wood_F1".format(self._stage)] = meter_value(self._wood_F1)

        if self._has_instance_data:
            mAP = sum(self._ap.values()) / len(self._ap)
            metrics["{}_map".format(self._stage)] = mAP

        if verbose:
            metrics["{}_iou_per_class".format(self._stage)] = self._iou_per_class

        if verbose and self._has_instance_data:
            metrics["{}_class_rec".format(self._stage)] = self._dict_to_str(self._rec)
            metrics["{}_class_ap".format(self._stage)] = self._dict_to_str(self._ap)
        return metrics

    @property
    def _has_instance_data(self):
        return len(self._rec)

    def print_summary(self):
        log = logging.getLogger(__name__)

        log.info("".join(["=" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 损失函数")
        log.info("".join(["-" for i in range(60)]))
        loss_keys = ['loss', 'offset_norm_loss', 'offset_dir_loss', 'offset_len_loss', 'offset_magnitude_loss', 'ins_loss',
                    'ins_var_loss', 'ins_dist_loss', 'ins_reg_loss', 'semantic_loss',
                    'score_loss', 'mask_loss', 'connectivity_loss', 'wood_leaf_loss',
                    'scale_loss', 'contrastive_loss', 'wood_separation_loss',
                    'wood_offset_norm_loss', 'wood_offset_dir_loss',
                    'leaf_offset_norm_loss', 'leaf_offset_dir_loss']
        metrics = self.get_metrics(verbose=False)
        for key in loss_keys:
            if f"{self._stage}_{key}" in metrics:
                value = metrics[f"{self._stage}_{key}"]
                if value is not None:
                    log.info(f"  {key:30s}: {value:.6f}")
            elif key in metrics:
                value = metrics[key]
                if value is not None:
                    log.info(f"  {key:30s}: {value:.6f}")

        log.info("".join(["=" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 分割指标摘要")
        log.info("".join(["-" for i in range(60)]))

        log.info(f"  总体准确率 (Acc):     {self._acc:.2f}%")
        log.info(f"  平均类别准确率 (mAcc): {self._macc:.2f}%")
        log.info(f"  平均交并比 (mIoU):    {self._miou:.2f}%")

        if hasattr(self, '_wood_acc') and self._wood_acc > 0:
            log.info("".join(["-" for i in range(60)]))
            log.info(f"[{self._stage.upper()}] Wood类指标 (类别1)")
            log.info("".join(["-" for i in range(60)]))
            log.info(f"  Wood准确率:   {self._wood_acc:.2f}%")
            log.info(f"  Wood召回率:   {self._wood_recall:.2f}%")
            log.info(f"  Wood精确率:   {self._wood_precision:.2f}%")
            log.info(f"  Wood F1分数:  {self._wood_f1:.2f}%")

        log.info("".join(["-" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 实例分割指标")
        log.info("".join(["-" for i in range(60)]))
        log.info(f"  覆盖率 (cov):       {meter_value(self._cov)*100:.2f}%")
        log.info(f"  加权覆盖率 (wcov): {meter_value(self._wcov)*100:.2f}%")
        log.info(f"  实例精确率 (mIPre): {meter_value(self._mIPre)*100:.2f}%")
        log.info(f"  实例召回率 (mIRec): {meter_value(self._mIRec)*100:.2f}%")
        log.info(f"  F1分数 (F1):        {meter_value(self._F1)*100:.2f}%")

        if self._f1_diagnostic_data:
            log.info("".join(["-" for i in range(60)]))
            log.info(f"[{self._stage.upper()}] F1诊断分析 (共{len(self._f1_diagnostic_data)}个batch)")
            log.info("".join(["-" for i in range(60)]))

            total_tp = sum(d['tp'] for d in self._f1_diagnostic_data)
            total_fp = sum(d['fp'] for d in self._f1_diagnostic_data)
            total_fn = sum(d['fn'] for d in self._f1_diagnostic_data)
            total_gt = sum(d['total_gt'] for d in self._f1_diagnostic_data)
            total_pred = sum(d['total_pred'] for d in self._f1_diagnostic_data)
            all_match_ious = []
            for d in self._f1_diagnostic_data:
                all_match_ious.extend(d['match_iou_list'])
            all_fn = []
            for d in self._f1_diagnostic_data:
                all_fn.extend(d['fn_list'])
            all_fp = []
            for d in self._f1_diagnostic_data:
                all_fp.extend(d['fp_list'])
            all_multi_hit = []
            for d in self._f1_diagnostic_data:
                all_multi_hit.extend(d['multi_hit_preds'])
            fn_by_size = {'small<50': 0, 'mid<200': 0, 'big>=200': 0}
            for d in self._f1_diagnostic_data:
                for k in fn_by_size:
                    fn_by_size[k] += d['fn_by_size'].get(k, 0)

            total_fn_check = sum(fn_by_size.values())
            log.info(f"  Pred={total_pred}, GT={total_gt}, TP={total_tp}, FP={total_fp}, FN={total_fn}")
            log.info(f"  Precision={total_tp/(total_tp+total_fp)*100:.2f}%, Recall={total_tp/(total_tp+total_fn)*100:.2f}%")

            if all_match_ious:
                bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
                log.info(f"  TP匹配IoU分布 (共{len(all_match_ious)}个TP):")
                for lo, hi in bins:
                    cnt = sum(1 for v in all_match_ious if lo <= v < hi)
                    log.info(f"    IoU [{lo:.1f}, {hi:.1f}): {cnt} ({100*cnt/len(all_match_ious):.1f}%)")

            if all_fn:
                log.info(f"  漏检(FN)分析 (共{len(all_fn)}个):")
                log.info(f"    按GT大小: small<50={fn_by_size['small<50']}, mid<200={fn_by_size['mid<200']}, big>=200={fn_by_size['big>=200']} (sum={total_fn_check})")

                fn_no_overlap = [f for f in all_fn if f['best_iou'] == 0]
                fn_low_iou = [f for f in all_fn if 0 < f['best_iou'] < 0.5]
                log.info(f"    无重叠(FP类): {len(fn_no_overlap)}个, 低IoU(<0.5): {len(fn_low_iou)}个")

                fn_severe = sorted([f for f in all_fn if f['gt_size'] > 100 and f['best_iou'] < 0.1],
                                   key=lambda x: -x['gt_size'])[:10]
                if fn_severe:
                    log.info(f"    严重漏检(大GT+低IoU) TOP10:")
                    for f in fn_severe:
                        log.info(f"      GT#{f['gt_id']} (size={f['gt_size']}) best_iou={f['best_iou']:.3f} best_pred_size={f['best_pred_size']}")

            if all_fp:
                log.info(f"  假阳(FP)分析 (共{len(all_fp)}个):")
                fp_stolen = [f for f in all_fp if f['best_iou'] >= 0.5]
                fp_partial = [f for f in all_fp if 0 < f['best_iou'] < 0.5]
                fp_no_overlap = [f for f in all_fp if f['best_iou'] == 0]
                log.info(f"    被其他GT匹配(>=0.5): {len(fp_stolen)}个, 部分重叠(<0.5): {len(fp_partial)}个, 无重叠: {len(fp_no_overlap)}个")

                fp_severe = sorted([f for f in all_fp if f['best_iou'] < 0.1],
                                   key=lambda x: -x['pred_size'])[:10]
                if fp_severe:
                    log.info(f"    严重FP(低IoU) TOP10:")
                    for f in fp_severe:
                        log.info(f"      pred#{f['pred_idx']} (size={f['pred_size']}) best_iou={f['best_iou']:.3f} best_GT=#{f['best_gt_id']}(size={f['best_gt_size']})")

            if all_multi_hit:
                log.info(f"  欠分割(一个pred命中多个GT) (共{len(all_multi_hit)}个):")
                for m in all_multi_hit[:10]:
                    hits_str = ", ".join([f"GT#{h['gt_id']}(IoU={h['iou']:.2f})" for h in m['hits'][:3]])
                    log.info(f"    pred#{m['pred_idx']} → {hits_str}")

        log.info("".join(["-" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 树干实例分割指标")
        log.info("".join(["-" for i in range(60)]))
        log.info(f"  树干覆盖率 (wood_cov):    {meter_value(self._wood_cov)*100:.2f}%")
        log.info(f"  树干精确率 (wood_mIPre): {meter_value(self._wood_mIPre)*100:.2f}%")
        log.info(f"  树干召回率 (wood_mIRec): {meter_value(self._wood_mIRec)*100:.2f}%")
        log.info(f"  树干F1分数 (wood_F1):    {meter_value(self._wood_F1)*100:.2f}%")

        if hasattr(self, '_ap') and len(self._ap) > 0:
            mAP = sum(self._ap.values()) / len(self._ap)
            log.info(f"  mAP:              {mAP:.2f}%")

        log.info("".join(["-" for i in range(60)]))
        log.info(f"[{self._stage.upper()}] 各类别IoU")
        log.info("".join(["-" for i in range(60)]))

        class_names = ['non_tree', 'wood', 'leaf']
        for i, iou_str in self._iou_per_class.items():
            class_name = class_names[i] if i < len(class_names) else f'class_{i}'
            log.info(f"  {class_name}: {iou_str}%")

        if hasattr(self, '_distance_merge_metrics') and len(self._distance_merge_metrics) > 0:
            log.info("".join(["=" for i in range(60)]))
            log.info(f"[{self._stage.upper()}] 距离合并后实例分割指标")
            log.info("".join(["-" for i in range(60)]))

            total_cov = sum(m['cov'] for m in self._distance_merge_metrics)
            total_prec = sum(m['prec'] for m in self._distance_merge_metrics)
            total_rec = sum(m['rec'] for m in self._distance_merge_metrics)
            total_F1 = sum(m['F1'] for m in self._distance_merge_metrics)
            total_wood_cov = sum(m['wood_cov'] for m in self._distance_merge_metrics)
            total_wood_F1 = sum(m['wood_F1'] for m in self._distance_merge_metrics)
            n = len(self._distance_merge_metrics)

            log.info(f"  覆盖率 (cov):       {total_cov/n*100:.2f}%")
            log.info(f"  实例精确率 (mIPre): {total_prec/n*100:.2f}%")
            log.info(f"  实例召回率 (mIRec): {total_rec/n*100:.2f}%")
            log.info(f"  F1分数 (F1):        {total_F1/n*100:.2f}%")
            log.info("".join(["-" for i in range(60)]))
            log.info(f"  树干覆盖率 (wood_cov):    {total_wood_cov/n*100:.2f}%")
            log.info(f"  树干F1分数 (wood_F1):    {total_wood_F1/n*100:.2f}%")

            for m in self._distance_merge_metrics:
                log.info(f"  区域{m['region']}: F1={m['F1']*100:.2f}%, Wood_F1={m['wood_F1']*100:.2f}%")

        self._debug_slice_split_for_undersegmentation()

        log.info("".join(["=" for i in range(60)]))
