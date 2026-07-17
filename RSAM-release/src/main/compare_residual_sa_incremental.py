import os
import sys
import argparse
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import numpy as np
import pandas as pd
import torch
try:
    from openai import OpenAI
except Exception:  # Optional when all LLM outputs are already cached.
    OpenAI = None
from collections import Counter
from sklearn.preprocessing import normalize

import main as ssa
from utils import preprocess_sentence
from config import LLAMA3_BASE_URL, LLAMA3_API_KEY, LLAMA3_MODEL
from compare_main_incremental import (
    INCREMENTAL_WINDOW,
    EMB_TYPE,
    log,
    load_block,
    ResidualGatedFusion,
    train_residual_gated_ce,
    apply_residual_gated,
    add_result,
    cluster_with_merge_features,
)

# ---------- 方法名 ----------
METHOD_MAIN   = 'w/o memory, w/ Residual-SA merge'
METHOD_SA_CLU = f'preblock{INCREMENTAL_WINDOW}_residual_sa_cluster+residual_sa_merge'
METHOD_PROTO       = 'Full model'
METHOD_PROTO_NO_B  = 'w/ memory, w/o Residual-SA merge'          # 仅原型匹配，无 Stage B
METHOD_PROTO_SBERT_B = 'w/ memory, w/ SBERT merge'        # Stage B 换成 SBERT
METHOD_PROTO_ANCHOR_B = 'w/ memory, w/ Anchor-merge'
METHOD_PROTO_MIXED   = f'preblock{INCREMENTAL_WINDOW}_mixed_cluster+residual_sa+proto_merge'   # 第一阶段用 SBERT+SA 混合聚类
METHOD_NO_MEMORY_NO_RESIDUAL_MERGE = 'w/o memory, w/o Residual-SA merge'
METHOD_NO_MEMORY_SBERT_MERGE = 'w/o memory, w/ SBERT merge'
METHOD_NO_MEMORY_ANCHOR_MERGE = 'w/o memory, w/ Anchor-merge'
METHOD_RESIDUAL_SA_NO_MERGE = 'w/ Residual-SA, w/o merge'
ANCHOR_LLM_TAG = 'llama3'

PROTO_TAU = 0.80  # 簇质心原型匹配阈值（SBERT 空间）
TAU_NOISE = 0.84  # 噪声点原型救援阈值（单点匹配，设得更严格）
STD_TAU   = 0.78  # 标准簇间合并阈值（与 ssa.merge_overclustered 一致）


def encode_block_semantics(dataset_name, df, text_col, hashtags_col, mentions_col, user_col,
                           entities_col, cache_path, anchor_emb_cache_path, result_file, client):
    texts = np.array([preprocess_sentence(str(s)) for s in df[text_col].values])
    raw_texts = np.array([str(s) for s in df[text_col].values])
    ht_list = df[hashtags_col].values if hashtags_col in df.columns else None
    mt_list = df[mentions_col].values if mentions_col in df.columns else None
    anchors = ssa.extract_anchors_batch(texts, raw_texts, ht_list, mt_list, cache_path, result_file,
                                        llm_client=client, llm_model=LLAMA3_MODEL)
    anchor_emb = ssa.encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache_path)
    attr = ssa.build_attribute_matrix(df, user_col, hashtags_col, entities_col)
    return anchor_emb, attr


class EventPrototypeLibrary:
    """滚动事件原型库：每个 block 用真实标签更新，超出时间窗口的自动淘汰。"""

    def __init__(self, window=INCREMENTAL_WINDOW):
        self.window = window
        self.prototypes = {}  # key -> (unit_vector, block_num)

    def update(self, features, labels, block):
        feats = normalize(features, norm='l2')
        for eid in np.unique(labels):
            mask = labels == eid
            c = feats[mask].mean(axis=0)
            norm_c = np.linalg.norm(c)
            if norm_c > 1e-8:
                c = c / norm_c
            self.prototypes[f'b{block}_e{eid}'] = (c.astype(np.float32), block)
        cutoff = block - self.window + 1
        self.prototypes = {k: v for k, v in self.prototypes.items() if v[1] >= cutoff}

    def __len__(self):
        return len(self.prototypes)


def _reassign_noise(pred, features):
    """将噪声点（pred==-1）分配到 sa_features 空间最近的簇质心。"""
    noise_mask = pred == -1
    if not noise_mask.any():
        return pred.copy()
    unique = sorted(set(pred) - {-1})
    if not unique:
        return np.zeros(len(pred), dtype=np.int64)
    feats = normalize(features, norm='l2')
    centroids = normalize(
        np.vstack([feats[pred == l].mean(axis=0) for l in unique]), norm='l2'
    )
    new_pred = pred.copy().astype(np.int64)
    sims = feats[noise_mask] @ centroids.T
    new_pred[noise_mask] = np.array(unique)[sims.argmax(axis=1)]
    return new_pred


def proto_assisted_merge(pred_raw, cluster_features, merge_features, proto_lib,
                         tau_proto=PROTO_TAU, tau_noise=TAU_NOISE, tau_std=STD_TAU,
                         skip_stage_b=False, stage_b_features=None, verbose=False,
                         true_labels=None, return_diagnostics=False):
    """原型辅助合并（含噪声救援）：
    Step 0 - 噪声点原型救援：每个噪声点与 SBERT 原型做 1-to-1 相似度
             >= tau_noise → 直接分配到该原型组（从噪声中救回）
    Step 1 - 剩余噪声 → 最近 HDBSCAN 簇质心，跟随该簇的 Stage A 分组
    Stage A - 簇质心原型匹配（tau_proto），与 Step 0 共享 proto_map
              → 匹配同一原型的簇与救援噪声点合并为一组
    Stage B - residual_sa 全局 pairwise merge（tau_std）
    """
    sbert = normalize(cluster_features, norm='l2')
    sa    = normalize(merge_features,   norm='l2')

    unique = sorted(set(pred_raw) - {-1})
    if not unique:
        empty = np.zeros(len(pred_raw), dtype=np.int64)
        diagnostics = {
            'n_input_clusters': 0, 'n_final_clusters': 1,
            'noise_total': int((pred_raw == -1).sum()), 'noise_proto_rescued': 0,
            'proto_matched_clusters': 0, 'proto_unmatched_clusters': 0,
            'stage_b_candidates': 0, 'stage_b_blocked': 0,
            'stage_b_blocked_same_majority': 0,
            'stage_b_blocked_different_majority': 0,
            'stage_b_blocked_finally_separated': 0,
            'stage_b_blocked_same_majority_finally_separated': 0,
            'stage_b_blocked_different_majority_finally_separated': 0,
            'no_constraint_NMI': None,
            'no_constraint_AMI': None,
            'no_constraint_ARI': None,
        }
        return (empty, diagnostics) if return_diagnostics else empty

    noise_mask = pred_raw == -1
    result = pred_raw.copy().astype(np.int64)

    pk = list(proto_lib.prototypes.keys()) if len(proto_lib) > 0 else []
    pv = np.vstack([proto_lib.prototypes[k][0] for k in pk]) if pk else None

    def proto_sim(query_vec):
        return pv @ query_vec

    proto_map = {}   # proto_key → group_id（噪声救援和簇匹配共享）
    new_id = max(unique) + 1
    n_rescued = 0

    # ---- Step 0: 噪声点原型救援 (tau_noise) ----
    if pv is not None and noise_mask.any():
        noise_idx = np.where(noise_mask)[0]
        q_n = sbert[noise_idx]                 # (n_noise, dim)
        sims_n = q_n @ pv.T                    # (n_noise, n_protos)
        best_sim_n = sims_n.max(axis=1)
        best_idx_n = sims_n.argmax(axis=1)
        for i, idx in enumerate(noise_idx):
            if best_sim_n[i] >= tau_noise:
                key = pk[best_idx_n[i]]
                if key not in proto_map:
                    proto_map[key] = new_id; new_id += 1
                result[idx] = proto_map[key]
                n_rescued += 1

    # ---- Stage A: 簇质心原型匹配 (tau_proto) ----
    # 用 pred_raw 原始簇成员（不含噪声）计算质心
    cluster_centroids = {}
    for l in unique:
        pts = sbert[pred_raw == l]
        v = pts.mean(axis=0); nrm = np.linalg.norm(v)
        cluster_centroids[l] = v / (nrm + 1e-8)

    match_sims, miss_sims = [], []
    cluster_to_group = {}   # 记录每个原始簇最终归属的 group id

    if pv is not None:
        for l in unique:
            sims_c = proto_sim(cluster_centroids[l])
            bi = int(np.argmax(sims_c))
            if sims_c[bi] >= tau_proto:
                key = pk[bi]
                if key not in proto_map:
                    proto_map[key] = new_id; new_id += 1
                group = proto_map[key]
                result[pred_raw == l] = group
                cluster_to_group[l] = group
                match_sims.append(float(sims_c[bi]))
            else:
                miss_sims.append(float(sims_c[bi]))

    # 未匹配簇各自分配新 id
    for l in unique:
        if l not in cluster_to_group:
            result[pred_raw == l] = new_id
            cluster_to_group[l] = new_id
            new_id += 1

    # ---- Step 1: 剩余噪声 → 最近簇质心 → 跟随该簇的 group ----
    remaining_noise = result == -1
    if remaining_noise.any():
        centroid_arr = np.vstack([cluster_centroids[l] for l in unique])
        sims_r = sbert[remaining_noise] @ centroid_arr.T
        best_cl = np.array(unique)[sims_r.argmax(axis=1)]
        for idx, cl in zip(np.where(remaining_noise)[0], best_cl):
            # fallback 到原始 HDBSCAN label（未匹配原型的簇直接保留 id）
            result[idx] = cluster_to_group.get(int(cl), int(cl))

    # ---- Stage B 跳过：直接重编号返回 ----
    if skip_stage_b:
        groups_early = sorted(set(result.tolist()))
        g2f = {g: i for i, g in enumerate(groups_early)}
        final_early = np.array([g2f[r] for r in result], dtype=np.int64)
        if verbose:
            print(f'    [ProtoDebug] StageB: SKIPPED, groups_out={len(groups_early)}', flush=True)
        diagnostics = {
            'n_input_clusters': len(unique),
            'n_final_clusters': len(groups_early),
            'noise_total': int(noise_mask.sum()),
            'noise_proto_rescued': n_rescued,
            'proto_matched_clusters': len(match_sims),
            'proto_unmatched_clusters': len(miss_sims),
            'stage_b_candidates': 0,
            'stage_b_blocked': 0,
            'stage_b_blocked_same_majority': 0,
            'stage_b_blocked_different_majority': 0,
            'stage_b_blocked_finally_separated': 0,
            'stage_b_blocked_same_majority_finally_separated': 0,
            'stage_b_blocked_different_majority_finally_separated': 0,
            'no_constraint_NMI': None,
            'no_constraint_AMI': None,
            'no_constraint_ARI': None,
        }
        return (final_early, diagnostics) if return_diagnostics else final_early

    # ---- Stage B: 全局 pairwise merge ----
    # stage_b_features 未指定时默认用 residual_sa
    b_feats = normalize(stage_b_features, norm='l2') if stage_b_features is not None else sa
    groups = sorted(set(result.tolist()) - {-1})  # 排除尚未分配的噪声点

    # Stage A 约束：group_id → proto_key（None 表示未匹配原型）
    group_to_proto = {gid: k for k, gid in proto_map.items()}

    def get_sa_centroid(g):
        pts = b_feats[result == g]
        v = pts.mean(axis=0); nrm = np.linalg.norm(v)
        return v / (nrm + 1e-8)

    gc_mat = np.vstack([get_sa_centroid(g) for g in groups])
    sim_mat = gc_mat @ gc_mat.T

    parent = list(range(len(groups)))
    # Counterfactual union-find using the same similarity graph with the
    # prototype constraint removed. This isolates the net effect of Eq. (6).
    parent_no_constraint = list(range(len(groups)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def find_no_constraint(x):
        while parent_no_constraint[x] != x:
            parent_no_constraint[x] = parent_no_constraint[parent_no_constraint[x]]
            x = parent_no_constraint[x]
        return x

    n_candidates = 0
    n_blocked = 0
    n_blocked_same_majority = 0
    n_blocked_different_majority = 0
    blocked_pairs = []

    def majority_event(group_id):
        if true_labels is None:
            return None
        group_labels = np.asarray(true_labels)[result == group_id]
        if len(group_labels) == 0:
            return None
        return Counter(group_labels.tolist()).most_common(1)[0][0]

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if sim_mat[i, j] >= tau_std:
                n_candidates += 1
                pi_free, pj_free = find_no_constraint(i), find_no_constraint(j)
                if pi_free != pj_free:
                    parent_no_constraint[pi_free] = pj_free
                pi_proto = group_to_proto.get(groups[i])
                pj_proto = group_to_proto.get(groups[j])
                # 两个 group 均匹配了不同原型 → 禁止合并
                if pi_proto is not None and pj_proto is not None and pi_proto != pj_proto:
                    n_blocked += 1
                    same_majority = None
                    if true_labels is not None:
                        same_majority = majority_event(groups[i]) == majority_event(groups[j])
                        if same_majority:
                            n_blocked_same_majority += 1
                        else:
                            n_blocked_different_majority += 1
                    blocked_pairs.append((i, j, same_majority))
                    continue
                pi, pj = find(i), find(j)
                if pi != pj: parent[pi] = pj

    root_to_final = {}
    counter = 0
    final = np.full(len(result), -1, dtype=np.int64)
    for i, g in enumerate(groups):
        r = find(i)
        if r not in root_to_final:
            root_to_final[r] = counter; counter += 1
        final[result == g] = root_to_final[r]

    # A rejected direct edge may still be connected through a third group.
    # Count only pairs that remain separated in the final constrained graph.
    n_blocked_finally_separated = 0
    n_blocked_same_majority_finally_separated = 0
    n_blocked_different_majority_finally_separated = 0
    for i, j, same_majority in blocked_pairs:
        if find(i) == find(j):
            continue
        n_blocked_finally_separated += 1
        if same_majority is True:
            n_blocked_same_majority_finally_separated += 1
        elif same_majority is False:
            n_blocked_different_majority_finally_separated += 1

    no_constraint_root_to_final = {}
    no_constraint_counter = 0
    final_no_constraint = np.full(len(result), -1, dtype=np.int64)
    for i, g in enumerate(groups):
        r = find_no_constraint(i)
        if r not in no_constraint_root_to_final:
            no_constraint_root_to_final[r] = no_constraint_counter
            no_constraint_counter += 1
        final_no_constraint[result == g] = no_constraint_root_to_final[r]

    no_constraint_scores = (None, None, None)
    if true_labels is not None:
        no_constraint_scores = ssa.evaluate(true_labels, final_no_constraint)

    # ---- Stage B 后处理: 尚未分配的噪声点 → residual_sa 最近质心分配 ----
    still_noise = final == -1
    n_post_rescued = 0
    if still_noise.any() and counter > 0:
        final_ids = list(range(counter))
        group_centroids = np.array([
            sa[final == gid].mean(axis=0) for gid in final_ids
        ])
        norms = np.linalg.norm(group_centroids, axis=1, keepdims=True)
        group_centroids = group_centroids / (norms + 1e-8)
        noise_feats = sa[still_noise]   # sa 已经 l2-normalized
        sims_post = noise_feats @ group_centroids.T
        final[still_noise] = np.array(final_ids)[sims_post.argmax(axis=1)]
        n_post_rescued = int(still_noise.sum())

    if verbose:
        n_final = len(set(final.tolist()))
        n_matched   = len(match_sims)
        n_unmatched = len(miss_sims)
        avg_match = sum(match_sims)/n_matched if match_sims else 0.0
        avg_miss  = sum(miss_sims)/n_unmatched if miss_sims else 0.0
        max_miss  = max(miss_sims) if miss_sims else 0.0
        proto_sizes = Counter(cluster_to_group.values())
        multi_merged = sum(1 for v in proto_sizes.values() if v > 1)
        print(f'    [ProtoDebug] clusters={len(unique)} protos={len(proto_lib)} '
              f'tau_noise={tau_noise} tau_proto={tau_proto}', flush=True)
        print(f'    [ProtoDebug] Step0: noise_rescued={n_rescued}/{int(noise_mask.sum())} '
              f'({100*n_rescued/max(int(noise_mask.sum()),1):.1f}%)', flush=True)
        print(f'    [ProtoDebug] StageA: matched={n_matched} unmatched={n_unmatched} '
              f'avg_match={avg_match:.4f} avg_miss={avg_miss:.4f} max_miss={max_miss:.4f}', flush=True)
        print(f'    [ProtoDebug] StageA clusters merged>1: {multi_merged}', flush=True)
        print(f'    [ProtoDebug] StageB: groups_in={len(groups)} groups_out={n_final} blocked={n_blocked}', flush=True)
        print(f'    [ProtoDebug] PostB:  noise_assigned={n_post_rescued}', flush=True)

    diagnostics = {
        'n_input_clusters': len(unique),
        'n_final_clusters': len(set(final.tolist())),
        'noise_total': int(noise_mask.sum()),
        'noise_proto_rescued': n_rescued,
        'noise_post_assigned': n_post_rescued,
        'proto_matched_clusters': len(match_sims),
        'proto_unmatched_clusters': len(miss_sims),
        'stage_b_candidates': n_candidates,
        'stage_b_blocked': n_blocked,
        # Same majority ground-truth event is a diagnostic proxy for an
        # incorrectly blocked merge. Labels are used only after prediction.
        'stage_b_blocked_same_majority': n_blocked_same_majority,
        'stage_b_blocked_different_majority': n_blocked_different_majority,
        'stage_b_blocked_finally_separated': n_blocked_finally_separated,
        'stage_b_blocked_same_majority_finally_separated': (
            n_blocked_same_majority_finally_separated
        ),
        'stage_b_blocked_different_majority_finally_separated': (
            n_blocked_different_majority_finally_separated
        ),
        'no_constraint_NMI': (
            None if no_constraint_scores[0] is None else float(no_constraint_scores[0])
        ),
        'no_constraint_AMI': (
            None if no_constraint_scores[1] is None else float(no_constraint_scores[1])
        ),
        'no_constraint_ARI': (
            None if no_constraint_scores[2] is None else float(no_constraint_scores[2])
        ),
    }
    return (final, diagnostics) if return_diagnostics else final


def log_block(results, block_methods, results_dict, result_file, n, n_events, n_days):
    log(f'\n  Block {block_methods[0].split("_")[1] if isinstance(block_methods, list) else block_methods} '
        f'({n} samples, {n_events} events, {n_days} days)', result_file)
    for method in results_dict.get('_order', block_methods):
        latest = results[method][-1]
        log(f'  {method:<65} NMI:{latest[1]:.4f}  AMI:{latest[2]:.4f}  ARI:{latest[3]:.4f}', result_file)


# ---------- 工具：只收集 sbert+anchor 的训练数据 ----------
def make_sa_train_data(dataset_name, open_set_dir, columns, train_blocks, event_id_col,
                       text_col, hashtags_col, mentions_col, user_col, entities_col,
                       cache_path, anchor_cache, result_file, client):
    all_emb, all_anchor, all_labels = [], [], []
    for b in train_blocks:
        item = load_block(open_set_dir, b, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(set(labels)) < 2:
            continue
        anchor_emb, _ = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        all_emb.append(emb)
        all_anchor.append(anchor_emb)
        all_labels.append(labels)
    if not all_emb:
        return None
    return (
        np.vstack(all_emb).astype(np.float32),
        np.vstack(all_anchor).astype(np.float32),
        np.concatenate(all_labels),
    )


def train_sa_model(model, train_emb, train_anchor, train_labels, device):
    zeros = np.zeros((len(train_emb), 0), dtype=np.float32)
    if model is None or model.dense_dim != train_emb.shape[1] or model.anchor_dim != train_anchor.shape[1]:
        model = ResidualGatedFusion(train_emb.shape[1], train_anchor.shape[1], 0)
    return train_residual_gated_ce(model, train_emb, train_anchor, zeros, train_labels, device=device)


def apply_sa_model(model, emb, anchor_emb, device):
    zeros = np.zeros((len(emb), 0), dtype=np.float32)
    return apply_residual_gated(model, emb, anchor_emb, zeros, device)


def make_proto_train_data(open_set_dir, columns, train_blocks, event_id_col):
    all_emb, all_labels = [], []
    for b in train_blocks:
        item = load_block(open_set_dir, b, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue
        all_emb.append(emb)
        all_labels.append(labels)
    if not all_emb:
        return None
    return normalize(np.vstack(all_emb).astype(np.float32), norm='l2'), np.concatenate(all_labels)


def run_open_memory_anchor_merge_only(dataset_name, open_set_dir, columns, event_id_col, time_col,
                                      text_col, hashtags_col, mentions_col, user_col, entities_col,
                                      num_blocks, result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Open-set memory + Anchor-merge only: {dataset_name}', result_file)
    log(f'  Method: SBERT cluster + memory proto match + anchor Stage-B merge', result_file)
    log(f'{"="*60}', result_file)

    cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{ANCHOR_LLM_TAG}.json')
    anchor_cache = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{ANCHOR_LLM_TAG}.pkl')
    client = OpenAI(base_url=LLAMA3_BASE_URL, api_key=LLAMA3_API_KEY)
    results = {}

    for block in range(1, num_blocks + 1):
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue

        train_blocks = list(range(max(0, block - INCREMENTAL_WINDOW), block))
        train_data = make_proto_train_data(open_set_dir, columns, train_blocks, event_id_col)
        if train_data is None:
            log(f'  Block M{block}: 无可用前序 memory 数据, 跳过', result_file)
            continue

        train_emb, train_labels = train_data
        proto_lib = EventPrototypeLibrary(window=INCREMENTAL_WINDOW)
        proto_lib.update(train_emb, train_labels, block - 1)

        anchor_emb, _ = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        day_features, n_days = ssa.extract_day_features(df[time_col])

        if n_days > 1:
            raw_pred = ssa.two_stage_hdbscan(day_features, n_days, emb, skip_merge=True, return_raw=True)
        else:
            raw_pred = ssa.sub_cluster_hdbscan(emb, skip_merge=True, return_raw=True)
        pred = proto_assisted_merge(raw_pred, emb, anchor_emb, proto_lib, stage_b_features=anchor_emb, verbose=True)
        nmi, ami, ari = ssa.evaluate(labels, pred)
        add_result(results, METHOD_PROTO_ANCHOR_B, block, nmi, ami, ari)

        n_total = len(df)
        n_events = len(set(labels))
        log(f'\n  Block M{block} ({n_total} samples, {n_events} events, {n_days} days)', result_file)
        log(f'  {METHOD_PROTO_ANCHOR_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}  [protos={len(proto_lib)}]', result_file)

    for method, method_results in results.items():
        if method_results:
            avg = [np.mean([r[i] for r in method_results]) for i in (1, 2, 3)]
            log(f'\n  Avg {dataset_name} {method}: NMI:{avg[0]:.4f}  AMI:{avg[1]:.4f}  ARI:{avg[2]:.4f}', result_file)
    return results


# ============================================================
#  Open-set
# ============================================================
def run_open_residual_sa(dataset_name, open_set_dir, columns, event_id_col, time_col,
                         text_col, hashtags_col, mentions_col, user_col, entities_col,
                         num_blocks, result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Open-set Residual(sbert+anchor) comparison: {dataset_name}', result_file)
    log(f'  Main:  SBERT cluster + Residual(sbert+anchor) merge', result_file)
    log(f'  Comp:  Residual(sbert+anchor) cluster + merge', result_file)
    log(f'{"="*60}', result_file)

    cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{ANCHOR_LLM_TAG}.json')
    anchor_cache = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{ANCHOR_LLM_TAG}.pkl')
    client = OpenAI(base_url=LLAMA3_BASE_URL, api_key=LLAMA3_API_KEY)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    sa_model = None
    proto_lib = EventPrototypeLibrary(window=INCREMENTAL_WINDOW)
    results = {}

    for block in range(1, num_blocks + 1):
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue

        train_blocks = list(range(max(0, block - INCREMENTAL_WINDOW), block))
        train_data = make_sa_train_data(
            dataset_name, open_set_dir, columns, train_blocks, event_id_col,
            text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        if train_data is None:
            log(f'  Block M{block}: 无可用前序训练数据, 跳过', result_file)
            continue

        train_emb, train_anchor, train_labels = train_data
        log(f'  Block M{block}: 训练 Residual(sbert+anchor), train_blocks={train_blocks}, samples={len(train_labels)}', result_file)
        sa_model = train_sa_model(sa_model, train_emb, train_anchor, train_labels, device)

        # 用训练数据的 SBERT 特征建原型库（SBERT 跨 block 更稳定）
        proto_lib = EventPrototypeLibrary(window=INCREMENTAL_WINDOW)
        proto_lib.update(normalize(train_emb, norm='l2'), train_labels, block - 1)

        anchor_emb, _ = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        sa_features = apply_sa_model(sa_model, emb, anchor_emb, device)
        day_features, n_days = ssa.extract_day_features(df[time_col])

        n_total = len(df)
        n_events = len(set(labels))
        log(f'\n  Block M{block} ({n_total} samples, {n_events} events, {n_days} days)', result_file)

        # 主方案: SBERT cluster + residual(sbert+anchor) merge
        nmi, ami, ari = cluster_with_merge_features(emb, sa_features, day_features, n_days, labels)
        add_result(results, METHOD_MAIN, block, nmi, ami, ari)
        log(f'  {METHOD_MAIN:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        # 对比: residual(sbert+anchor) cluster + merge
        nmi, ami, ari = ssa.cluster_and_evaluate(sa_features, day_features, n_days, labels, merge_enabled=True)
        add_result(results, METHOD_SA_CLU, block, nmi, ami, ari)
        log(f'  {METHOD_SA_CLU:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        # 原型辅助合并: SBERT cluster → proto match + standard merge
        # return_raw=True 保留原始 -1 噪声点，供噪声救援使用
        if n_days > 1:
            raw_pred = ssa.two_stage_hdbscan(day_features, n_days, emb, skip_merge=True, return_raw=True)
        else:
            raw_pred = ssa.sub_cluster_hdbscan(emb, skip_merge=True, return_raw=True)
        proto_pred = proto_assisted_merge(raw_pred, emb, sa_features, proto_lib, verbose=True)
        nmi, ami, ari = ssa.evaluate(labels, proto_pred)
        add_result(results, METHOD_PROTO, block, nmi, ami, ari)
        log(f'  {METHOD_PROTO:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}  [protos={len(proto_lib)}]', result_file)

        # 消融1: 仅原型匹配，无 Stage B
        pred_no_b = proto_assisted_merge(raw_pred, emb, sa_features, proto_lib, skip_stage_b=True)
        nmi, ami, ari = ssa.evaluate(labels, pred_no_b)
        add_result(results, METHOD_PROTO_NO_B, block, nmi, ami, ari)
        log(f'  {METHOD_PROTO_NO_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        # 消融2: Stage B 换成 SBERT
        pred_sbert_b = proto_assisted_merge(raw_pred, emb, sa_features, proto_lib, stage_b_features=emb)
        nmi, ami, ari = ssa.evaluate(labels, pred_sbert_b)
        add_result(results, METHOD_PROTO_SBERT_B, block, nmi, ami, ari)
        log(f'  {METHOD_PROTO_SBERT_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        pred_anchor_b = proto_assisted_merge(raw_pred, emb, anchor_emb, proto_lib, stage_b_features=anchor_emb)
        nmi, ami, ari = ssa.evaluate(labels, pred_anchor_b)
        add_result(results, METHOD_PROTO_ANCHOR_B, block, nmi, ami, ari)
        log(f'  {METHOD_PROTO_ANCHOR_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        # 消融3: 第一阶段用 SBERT+residual_sa 混合聚类
        mixed_feat = normalize(np.hstack([normalize(emb, norm='l2'), normalize(sa_features, norm='l2')]), norm='l2')
        if n_days > 1:
            raw_pred_mixed = ssa.two_stage_hdbscan(day_features, n_days, mixed_feat, skip_merge=True, return_raw=True)
        else:
            raw_pred_mixed = ssa.sub_cluster_hdbscan(mixed_feat, skip_merge=True, return_raw=True)
        pred_mixed = proto_assisted_merge(raw_pred_mixed, emb, sa_features, proto_lib)
        nmi, ami, ari = ssa.evaluate(labels, pred_mixed)
        add_result(results, METHOD_PROTO_MIXED, block, nmi, ami, ari)
        log(f'  {METHOD_PROTO_MIXED:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

        # 基线消融
        for method, feat, merge in [
            (METHOD_NO_MEMORY_NO_RESIDUAL_MERGE,  emb,       False),
            (METHOD_NO_MEMORY_SBERT_MERGE,        emb,       True),
            (METHOD_NO_MEMORY_ANCHOR_MERGE,       anchor_emb, True),
            (METHOD_RESIDUAL_SA_NO_MERGE,         sa_features, False),
        ]:
            if merge:
                nmi, ami, ari = ssa.cluster_and_evaluate(feat, day_features, n_days, labels, merge_enabled=True)
            else:
                nmi, ami, ari = ssa.cluster_and_evaluate(feat, day_features, n_days, labels, merge_enabled=False)
            add_result(results, method, block, nmi, ami, ari)
            log(f'  {method:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    for method, method_results in results.items():
        if method_results:
            avg = [np.mean([r[i] for r in method_results]) for i in (1, 2, 3)]
            log(f'\n  Avg {dataset_name} {method}: NMI:{avg[0]:.4f}  AMI:{avg[1]:.4f}  ARI:{avg[2]:.4f}', result_file)
    return results


# ============================================================
#  Closed-set
# ============================================================
def run_closed_residual_sa(dataset_name, closed_set_dir, columns, event_id_col, time_col,
                           text_col, hashtags_col, mentions_col, user_col, entities_col,
                           result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Closed-set Residual(sbert+anchor) comparison: {dataset_name}', result_file)
    log(f'  Train: first 70% days, Test: remaining 30% days', result_file)
    log(f'{"="*60}', result_file)

    data_path = os.path.join(closed_set_dir, 'data.npy')
    split_path = os.path.join(closed_set_dir, 'split_indices.pkl')
    emb_path = os.path.join(closed_set_dir, f'{EMB_TYPE}_embeddings.pkl')
    if not os.path.exists(data_path) or not os.path.exists(split_path) or not os.path.exists(emb_path):
        log(f'  [ERROR] closed-set 数据或 embedding 缺失: {closed_set_dir}', result_file)
        return {}

    arr = np.load(data_path, allow_pickle=True)
    df = pd.DataFrame(data=arr, columns=columns)
    with open(split_path, 'rb') as f:
        split = pickle.load(f)
    train_idx, test_idx = split['train'], split['test']

    all_emb = normalize(ssa.load_embeddings(emb_path), norm='l2')
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    train_emb = all_emb[train_idx]
    test_emb = all_emb[test_idx]
    train_labels = arr[:, event_id_col][train_idx]
    test_labels = arr[:, event_id_col][test_idx]

    cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{ANCHOR_LLM_TAG}.json')
    anchor_cache = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{ANCHOR_LLM_TAG}.pkl')
    client = OpenAI(base_url=LLAMA3_BASE_URL, api_key=LLAMA3_API_KEY)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_anchor, _ = encode_block_semantics(
        dataset_name, train_df, text_col, hashtags_col, mentions_col, user_col, entities_col,
        cache_path, anchor_cache, result_file, client
    )
    test_anchor, _ = encode_block_semantics(
        dataset_name, test_df, text_col, hashtags_col, mentions_col, user_col, entities_col,
        cache_path, anchor_cache, result_file, client
    )

    log(f'  训练 Residual(sbert+anchor), train_samples={len(train_labels)}, test_samples={len(test_labels)}', result_file)
    sa_model = train_sa_model(None, train_emb, train_anchor, train_labels, device)
    sa_features = apply_sa_model(sa_model, test_emb, test_anchor, device)
    day_features, n_days = ssa.extract_day_features(test_df[time_col])

    # 用训练数据的 SBERT 特征建原型库（含全部训练事件，不淘汰）
    proto_lib = EventPrototypeLibrary(window=999999)
    proto_lib.update(normalize(train_emb, norm='l2'), train_labels, 0)

    n_total = len(test_df)
    log(f'\n  Closed test ({n_total} samples, {len(set(test_labels))} events, {n_days} days, protos={len(proto_lib)})', result_file)

    results = {}
    for method, c_feat, m_feat, merge in [
        (METHOD_MAIN,   test_emb,    sa_features, True),
        (METHOD_SA_CLU, sa_features, sa_features, True),
        (METHOD_NO_MEMORY_NO_RESIDUAL_MERGE, test_emb,    test_emb,    False),
        (METHOD_NO_MEMORY_SBERT_MERGE,       test_emb,    test_emb,    True),
        (METHOD_NO_MEMORY_ANCHOR_MERGE,      test_emb,    test_anchor, True),
        (METHOD_RESIDUAL_SA_NO_MERGE,        sa_features, sa_features, False),
    ]:
        if method in (METHOD_MAIN,):
            nmi, ami, ari = cluster_with_merge_features(c_feat, m_feat, day_features, n_days, test_labels)
        elif merge:
            nmi, ami, ari = ssa.cluster_and_evaluate(c_feat, day_features, n_days, test_labels, merge_enabled=True)
        else:
            nmi, ami, ari = ssa.cluster_and_evaluate(c_feat, day_features, n_days, test_labels, merge_enabled=False)
        add_result(results, method, 'closed', nmi, ami, ari)
        log(f'  {method:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    # 原型辅助合并
    if n_days > 1:
        raw_pred = ssa.two_stage_hdbscan(day_features, n_days, test_emb, skip_merge=True, return_raw=True)
    else:
        raw_pred = ssa.sub_cluster_hdbscan(test_emb, skip_merge=True, return_raw=True)
    proto_pred = proto_assisted_merge(raw_pred, test_emb, sa_features, proto_lib)
    nmi, ami, ari = ssa.evaluate(test_labels, proto_pred)
    add_result(results, METHOD_PROTO, 'closed', nmi, ami, ari)
    log(f'  {METHOD_PROTO:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    # 消融1: 仅原型匹配，无 Stage B
    pred_no_b = proto_assisted_merge(raw_pred, test_emb, sa_features, proto_lib, skip_stage_b=True)
    nmi, ami, ari = ssa.evaluate(test_labels, pred_no_b)
    add_result(results, METHOD_PROTO_NO_B, 'closed', nmi, ami, ari)
    log(f'  {METHOD_PROTO_NO_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    # 消融2: Stage B 换成 SBERT
    pred_sbert_b = proto_assisted_merge(raw_pred, test_emb, sa_features, proto_lib, stage_b_features=test_emb)
    nmi, ami, ari = ssa.evaluate(test_labels, pred_sbert_b)
    add_result(results, METHOD_PROTO_SBERT_B, 'closed', nmi, ami, ari)
    log(f'  {METHOD_PROTO_SBERT_B:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    # 消融3: 第一阶段用 SBERT+residual_sa 混合聚类
    mixed_feat = normalize(np.hstack([normalize(test_emb, norm='l2'), normalize(sa_features, norm='l2')]), norm='l2')
    if n_days > 1:
        raw_pred_mixed = ssa.two_stage_hdbscan(day_features, n_days, mixed_feat, skip_merge=True, return_raw=True)
    else:
        raw_pred_mixed = ssa.sub_cluster_hdbscan(mixed_feat, skip_merge=True, return_raw=True)
    pred_mixed = proto_assisted_merge(raw_pred_mixed, test_emb, sa_features, proto_lib)
    nmi, ami, ari = ssa.evaluate(test_labels, pred_mixed)
    add_result(results, METHOD_PROTO_MIXED, 'closed', nmi, ami, ari)
    log(f'  {METHOD_PROTO_MIXED:<65} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    return results


# ============================================================
#  main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['Event2012', 'Event2018', 'all'], default='all')
    parser.add_argument('--mode', choices=['open_set', 'closed_set', 'both'], default='open_set')
    parser.add_argument('--only_memory_anchor_merge', action='store_true')
    args = parser.parse_args()

    closed_columns_2012 = [
        'event_id', 'tweet_id', 'text', 'user_id', 'created_at',
        'user_loc', 'place_type', 'place_full_name', 'place_country_code', 'hashtags',
        'user_mentions', 'image_urls', 'entities', 'words', 'filtered_words', 'sampled_words'
    ]
    closed_columns_2018 = [
        'tweet_id', 'user_name', 'text', 'time', 'event_id', 'user_mentions',
        'hashtags', 'urls', 'words', 'created_at', 'filtered_words', 'entities', 'sampled_words'
    ]
    open_columns_2012 = [
        'original_index', 'event_id', 'tweet_id', 'text', 'user_id', 'created_at',
        'user_loc', 'place_type', 'place_full_name', 'place_country_code', 'hashtags',
        'user_mentions', 'image_urls', 'entities', 'words', 'filtered_words', 'sampled_words', 'date'
    ]
    open_columns_2018 = [
        'original_index', 'tweet_id', 'user_name', 'text', 'time', 'event_id',
        'user_mentions', 'hashtags', 'urls', 'words', 'created_at', 'filtered_words',
        'entities', 'sampled_words', 'date'
    ]
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    result_suffix = args.dataset if args.dataset != 'all' else 'all'
    only_suffix = '_memory_anchor_merge_only' if args.only_memory_anchor_merge else ''
    result_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f'residual_sa_incremental_{args.mode}_{result_suffix}{only_suffix}_results.txt'
    )
    if args.only_memory_anchor_merge and args.mode != 'open_set':
        raise ValueError('--only_memory_anchor_merge only supports --mode open_set')
    with open(result_path, 'w') as result_file:
        if args.dataset in ('Event2012', 'all'):
            if args.mode in ('closed_set', 'both'):
                run_closed_residual_sa(
                    'Event2012', os.path.join(base, 'data/Event2012/closed_set'), closed_columns_2012,
                    0, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_id', 'entities', result_file
                )
            if args.mode in ('open_set', 'both'):
                open_runner = run_open_memory_anchor_merge_only if args.only_memory_anchor_merge else run_open_residual_sa
                open_runner(
                    'Event2012', os.path.join(base, 'data/Event2012/open_set'), open_columns_2012,
                    1, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_id', 'entities', 21, result_file
                )
        if args.dataset in ('Event2018', 'all'):
            if args.mode in ('closed_set', 'both'):
                run_closed_residual_sa(
                    'Event2018', os.path.join(base, 'data/Event2018/closed_set'), closed_columns_2018,
                    4, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_name', 'entities', result_file
                )
            if args.mode in ('open_set', 'both'):
                open_runner = run_open_memory_anchor_merge_only if args.only_memory_anchor_merge else run_open_residual_sa
                open_runner(
                    'Event2018', os.path.join(base, 'data/Event2018/open_set'), open_columns_2018,
                    5, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_name', 'entities', 16, result_file
                )
    print(f'\n结果已保存至 {result_path}')


if __name__ == '__main__':
    main()
