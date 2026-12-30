import os
import numpy as np
import torch
from sklearn.cluster import MeanShift
import time

import torch.multiprocessing as multiprocessing
from functools import partial

try:
    mp_context = multiprocessing.get_context('fork')
except ValueError:
    mp_context = None

_MAX_PROCESSES_ENV = os.environ.get('MEANSHIFT_MAX_PROCESSES', None)
MAX_PROCESSES = int(_MAX_PROCESSES_ENV) if _MAX_PROCESSES_ENV else None


def meanshift_cluster(prediction, bandwidth):
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(prediction)
    labels = ms.labels_
    cluster_centers = ms.cluster_centers_

    return torch.from_numpy(labels)


def cluster_loop(embed_logits_logits_u, unique_in_batch, label_batch, local_ind, low, high, loop_num):
    all_clusters = []
    cluster_type = []
    final_result = []
    local_logits = []
    cluster_type_loop = []

    embed_logits_logits_u = embed_logits_logits_u.cpu().detach()
    unique_in_batch = unique_in_batch.cpu().detach()
    label_batch = label_batch.cpu().detach()
    local_ind = local_ind.cpu().detach()

    pick_num = 5
    for loop_i in range(loop_num):
        feature_choose = torch.multinomial(
            torch.ones(embed_logits_logits_u.shape[-1]),
            pick_num,
            replacement=False,
            out=None
        )
        embed_logits_logits_typei = embed_logits_logits_u[:, feature_choose]
        for s in unique_in_batch:
            batch_mask = label_batch == s
            if torch.sum(batch_mask) > 5:
                sampleInBatch_local_ind = local_ind[batch_mask]
                local_logits.append(sampleInBatch_local_ind)
                sample_embed_logits = embed_logits_logits_typei[batch_mask]
                all_clusters.append(sample_embed_logits.cpu().detach().numpy())
                cluster_type_loop.append(loop_i)

    num_processes = unique_in_batch.shape[0] if unique_in_batch.shape[0] > 0 else 1
    if MAX_PROCESSES is not None:
        num_processes = min(num_processes, MAX_PROCESSES)

    if mp_context is not None:
        with mp_context.Pool(processes=num_processes) as pool:
            results = pool.map(meanshift_cluster, all_clusters)
    else:
        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(meanshift_cluster, all_clusters)

    for i in range(len(results)):
        pre_ins_labels_embed = results[i]
        sampleInBatch_local_ind = local_logits[i]
        loop_i_ = cluster_type_loop[i]
        unique_preInslabels = torch.unique(pre_ins_labels_embed)
        for l in unique_preInslabels:
            if l == -1:
                continue
            label_mask_l = pre_ins_labels_embed == l
            final_result.append(sampleInBatch_local_ind[label_mask_l])
            cluster_type.append(loop_i_)

    return final_result, cluster_type


def cluster_single(embed_logits_logits_u, unique_in_batch, label_batch, local_ind, type, bandwidth):
    all_clusters = []
    cluster_type = []
    final_result = []
    local_logits = []

    embed_logits_logits_u = embed_logits_logits_u.cpu().detach()
    unique_in_batch = unique_in_batch.cpu().detach()
    label_batch = label_batch.cpu().detach()
    local_ind = local_ind.cpu().detach()

    for s in unique_in_batch:
        batch_mask = label_batch == s
        if torch.sum(batch_mask) > 3:
            sampleInBatch_local_ind = local_ind[batch_mask]
            local_logits.append(sampleInBatch_local_ind)
            sample_embed_logits = embed_logits_logits_u[batch_mask]
            all_clusters.append(sample_embed_logits.cpu().detach().numpy())

    partial_meanshift_cluster = partial(meanshift_cluster, bandwidth=bandwidth)

    num_processes = unique_in_batch.shape[0] if unique_in_batch.shape[0] > 0 else 1
    if MAX_PROCESSES is not None:
        num_processes = min(num_processes, MAX_PROCESSES)

    if mp_context is not None:
        with mp_context.Pool(processes=num_processes) as pool:
            results = pool.map(partial_meanshift_cluster, all_clusters)
    else:
        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(partial_meanshift_cluster, all_clusters)

    for i in range(len(results)):
        pre_ins_labels_embed = results[i]
        sampleInBatch_local_ind = local_logits[i]
        unique_preInslabels = torch.unique(pre_ins_labels_embed)
        for l in unique_preInslabels:
            if l == -1:
                continue
            label_mask_l = pre_ins_labels_embed == l
            final_result.append(sampleInBatch_local_ind[label_mask_l])
            cluster_type.append(type)

    return final_result, cluster_type


if __name__ == "__main__":
    embed_logits_logits_u = torch.load("embed_logits_logits_u.pt").cpu()
    label_batch = torch.load("label_batch.pt").cpu()
    local_ind = torch.load("local_ind.pt").cpu()
    unique_in_batch = torch.load("unique_in_batch.pt").cpu()
    print(np.shape(embed_logits_logits_u))
    print(np.shape(label_batch))
    print(np.shape(local_ind))
    print(np.shape(unique_in_batch))
    t = time.time()
    for i in range(4):
        cluster_loop(embed_logits_logits_u, unique_in_batch, label_batch, local_ind, low=3, high=5, loop_num=10)
    print("total time", time.time() - t)
