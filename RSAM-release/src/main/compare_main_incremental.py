import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
try:
    from openai import OpenAI
except Exception:  # Optional when all LLM outputs are already cached.
    OpenAI = None
from sklearn.preprocessing import normalize

import main as ssa
from config import GPT4O_MINI_BASE_URL, GPT4O_MINI_API_KEY, GPT4O_MINI_MODEL
from utils import preprocess_sentence


INCREMENTAL_WINDOW = 3
EMB_TYPE = 'SBERT'
METHOD_MAIN = 'main_block0_gated'
METHOD_INCREMENTAL = f'rolling{INCREMENTAL_WINDOW}_incremental_gated'
METHOD_PREBLOCK3_GATED_CLUSTER_MERGE = f'preblock{INCREMENTAL_WINDOW}_gated_cluster+gated_merge'
METHOD_RESIDUAL_ATTR_NEW = f'preblock{INCREMENTAL_WINDOW}_residual_gated_ce_attr_new'
USER_PROFILE_DECAY = 0.7


def log(msg, file=None):
    print(msg, flush=True)
    if file is not None:
        file.write(msg + '\n')
        file.flush()


def load_block(open_set_dir, block, columns):
    block_dir = os.path.join(open_set_dir, str(block))
    block_npy = os.path.join(block_dir, f'{block}.npy')
    emb_path = os.path.join(block_dir, f'{EMB_TYPE}_embeddings.pkl')
    if not os.path.exists(block_npy) or not os.path.exists(emb_path):
        return None
    arr = np.load(block_npy, allow_pickle=True)
    df = pd.DataFrame(data=arr, columns=columns)
    emb = normalize(ssa.load_embeddings(emb_path), norm='l2')
    return arr, df, emb


def encode_block_semantics(dataset_name, df, text_col, hashtags_col, mentions_col, user_col,
                           entities_col, cache_path, anchor_emb_cache_path, result_file, client):
    texts = np.array([preprocess_sentence(str(s)) for s in df[text_col].values])
    raw_texts = np.array([str(s) for s in df[text_col].values])
    ht_list = df[hashtags_col].values if hashtags_col in df.columns else None
    mt_list = df[mentions_col].values if mentions_col in df.columns else None
    anchors = ssa.extract_anchors_batch(texts, raw_texts, ht_list, mt_list, cache_path, result_file,
                                        llm_client=client, llm_model=GPT4O_MINI_MODEL)
    anchor_emb = ssa.encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache_path)
    attr = ssa.build_attribute_matrix(df, user_col, hashtags_col, entities_col)
    return anchor_emb, attr


def build_hash_features(df, cols, dim=64):
    feats = np.zeros((len(df), dim), dtype=np.float32)
    for i in range(len(df)):
        for col in cols:
            if col not in df.columns:
                continue
            for item in ssa.parse_list_field(df.iloc[i][col]):
                key = f'{col}_{item}'
                feats[i, hash(key) % dim] += 1.0
    return normalize(feats, norm='l2').astype(np.float32)


def build_user_history(open_set_dir, columns, history_blocks, user_col):
    history = {}
    max_block = max(history_blocks) if history_blocks else -1
    for block in history_blocks:
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        _, df, emb = item
        block_gap = max_block - block
        weight = USER_PROFILE_DECAY ** block_gap
        for i, user in enumerate(df[user_col].values):
            uid = str(user).strip()
            if not uid or uid == 'nan':
                continue
            if uid not in history:
                history[uid] = []
            history[uid].append((emb[i], weight))
    return history


def build_attr_new(df, emb, open_set_dir, columns, history_blocks, user_col, hashtags_col, entities_col):
    hash_attr = build_hash_features(df, [hashtags_col, entities_col], dim=64)
    history = build_user_history(open_set_dir, columns, history_blocks, user_col)
    profiles = np.zeros_like(emb, dtype=np.float32)
    counts = np.zeros((len(df), 1), dtype=np.float32)
    available = np.zeros((len(df), 1), dtype=np.float32)
    for i, user in enumerate(df[user_col].values):
        uid = str(user).strip()
        items = history.get(uid, [])
        if not items:
            continue
        vectors = np.vstack([v for v, _ in items])
        weights = np.array([w for _, w in items], dtype=np.float32)
        profiles[i] = np.average(vectors, axis=0, weights=weights)
        counts[i, 0] = np.log1p(len(items))
        available[i, 0] = min(1.0, float(weights.sum()))
    profiles = normalize(profiles, norm='l2').astype(np.float32)
    counts = normalize(counts, norm='l2').astype(np.float32) if counts.max() > 0 else counts
    return np.hstack([hash_attr, profiles, counts, available]).astype(np.float32)


def make_training_data(dataset_name, open_set_dir, columns, train_blocks, event_id_col,
                       text_col, hashtags_col, mentions_col, user_col, entities_col,
                       cache_path, anchor_emb_cache_path, result_file, client):
    dense_parts = []
    anchor_parts = []
    attr_parts = []
    label_parts = []
    for block in train_blocks:
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue
        anchor_emb, attr = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_emb_cache_path, result_file, client
        )
        dense_parts.append(emb)
        anchor_parts.append(anchor_emb)
        attr_parts.append(attr)
        label_parts.append(labels)
    if not dense_parts:
        return None
    return (
        np.vstack(dense_parts),
        np.vstack(anchor_parts),
        np.vstack(attr_parts),
        np.concatenate(label_parts),
    )


def make_training_data_attr_new(dataset_name, open_set_dir, columns, train_blocks, event_id_col,
                                text_col, hashtags_col, mentions_col, user_col, entities_col,
                                cache_path, anchor_emb_cache_path, result_file, client):
    dense_parts = []
    anchor_parts = []
    attr_parts = []
    label_parts = []
    for block in train_blocks:
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue
        anchor_emb, _ = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_emb_cache_path, result_file, client
        )
        history_blocks = list(range(max(0, block - INCREMENTAL_WINDOW), block))
        attr_new = build_attr_new(df, emb, open_set_dir, columns, history_blocks, user_col, hashtags_col, entities_col)
        dense_parts.append(emb)
        anchor_parts.append(anchor_emb)
        attr_parts.append(attr_new)
        label_parts.append(labels)
    if not dense_parts:
        return None
    return (
        np.vstack(dense_parts),
        np.vstack(anchor_parts),
        np.vstack(attr_parts),
        np.concatenate(label_parts),
    )


class ResidualGatedFusion(nn.Module):
    def __init__(self, dense_dim, anchor_dim, attr_dim):
        super().__init__()
        self.dense_dim = dense_dim
        self.anchor_dim = anchor_dim
        self.attr_dim = attr_dim
        self.output_dim = dense_dim
        self.anchor_proj = nn.Linear(anchor_dim, dense_dim)
        self.attr_proj = nn.Linear(attr_dim, dense_dim)
        self.gate = nn.Sequential(
            nn.Linear(dense_dim + anchor_dim + attr_dim, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, 2),
            nn.Sigmoid()
        )
        self.layer_norm = nn.LayerNorm(dense_dim)

    def forward(self, dense_emb, anchor_emb, attr_emb):
        gates = self.gate(torch.cat([dense_emb, anchor_emb, attr_emb], dim=-1))
        anchor_delta = self.anchor_proj(anchor_emb)
        attr_delta = self.attr_proj(attr_emb)
        fused = dense_emb + 0.2 * gates[:, :1] * anchor_delta + 0.1 * gates[:, 1:] * attr_delta
        return F.normalize(self.layer_norm(fused), p=2, dim=-1)


def train_residual_gated_ce(model, X_dense, X_anchor, X_attr, labels, device, epochs=30, lr=1e-3, batch_size=512):
    model.to(device)
    model.train()
    unique_labels = np.unique(labels)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    y = np.array([label_to_idx[lbl] for lbl in labels])
    classifier = nn.Linear(model.output_dim, len(unique_labels)).to(device)
    optimizer = optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_dense, dtype=torch.float32),
        torch.tensor(X_anchor, dtype=torch.float32),
        torch.tensor(X_attr, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        for bd, ba, bat, by in loader:
            bd, ba, bat, by = bd.to(device), ba.to(device), bat.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(classifier(model(bd, ba, bat)), by)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def apply_residual_gated(model, X_dense, X_anchor, X_attr, device, batch_size=1024):
    model.eval()
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(X_dense), batch_size):
            bd = torch.tensor(X_dense[i:i + batch_size], dtype=torch.float32).to(device)
            ba = torch.tensor(X_anchor[i:i + batch_size], dtype=torch.float32).to(device)
            bat = torch.tensor(X_attr[i:i + batch_size], dtype=torch.float32).to(device)
            all_embs.append(model(bd, ba, bat).cpu().numpy())
    return np.concatenate(all_embs, axis=0).astype(np.float32)


def add_result(results, method, block, nmi, ami, ari):
    if method not in results:
        results[method] = []
    results[method].append((block, nmi, ami, ari))


def eval_method(method, features, day_features, n_days, labels, block, results):
    for merge_enabled in (True, False):
        name = f'{method}+{"merge" if merge_enabled else "no_merge"}'
        nmi, ami, ari = ssa.cluster_and_evaluate(
            features, day_features, n_days, labels, merge_enabled=merge_enabled
        )
        add_result(results, name, block, nmi, ami, ari)
    return results[f'{method}+merge'][-1][1:]


def cluster_with_merge_features(cluster_features, merge_features, day_features, n_days, labels):
    if n_days > 1:
        pred = ssa.two_stage_hdbscan(day_features, n_days, cluster_features, skip_merge=True)
    else:
        pred = ssa.sub_cluster_hdbscan(cluster_features, skip_merge=True)
    pred = ssa.merge_overclustered(pred, merge_features)
    return ssa.evaluate(labels, pred)


def combo_inputs(combo, dense, anchor, attr):
    zeros = np.zeros((len(dense), 0), dtype=np.float32)
    if combo == ('dense', 'anchor', 'attr'):
        return dense, anchor, attr
    if combo == ('dense', 'anchor'):
        return dense, anchor, zeros
    if combo == ('dense', 'attr'):
        return dense, attr, zeros
    if combo == ('anchor', 'attr'):
        return anchor, attr, zeros
    raise ValueError(f'Unsupported gated combo: {combo}')


def train_combo_gated(model, combo, train_emb, train_anchor, train_attr, train_labels, device):
    dense_in, anchor_in, attr_in = combo_inputs(combo, train_emb, train_anchor, train_attr)
    if model is None or model.dense_dim != dense_in.shape[1] or model.anchor_dim != anchor_in.shape[1] or model.attr_dim != attr_in.shape[1]:
        model = ssa.GatedThreeWayFusion(
            dense_in.shape[1], anchor_in.shape[1], attr_in.shape[1],
            output_dim=ssa.GATED_OUTPUT_DIM
        )
    return ssa.train_gated_fusion(model, dense_in, anchor_in, attr_in, train_labels, device=device)


def apply_combo_gated(model, combo, emb, anchor_emb, attr, device):
    dense_in, anchor_in, attr_in = combo_inputs(combo, emb, anchor_emb, attr)
    return ssa.apply_gated_fusion(model, dense_in, anchor_in, attr_in, device)


def run_open_incremental(dataset_name, open_set_dir, columns, event_id_col, time_col,
                         text_col, hashtags_col, mentions_col, user_col, entities_col,
                         num_blocks, result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Open-set main block0 vs rolling-{INCREMENTAL_WINDOW} gated: {dataset_name}', result_file)
    log(f'{"="*60}', result_file)
    cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{ssa.ANCHOR_CACHE_TAG}.json')
    anchor_cache = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{ssa.ANCHOR_CACHE_TAG}.pkl')
    client = OpenAI(base_url=GPT4O_MINI_BASE_URL, api_key=GPT4O_MINI_API_KEY)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    block0_data = make_training_data(
        dataset_name, open_set_dir, columns, [0], event_id_col,
        text_col, hashtags_col, mentions_col, user_col, entities_col,
        cache_path, anchor_cache, result_file, client
    )
    if block0_data is None:
        log('  Block0 训练数据不可用，跳过该数据集', result_file)
        return {}
    block0_emb, block0_anchor, block0_attr, block0_labels = block0_data
    base_model = ssa.GatedThreeWayFusion(block0_emb.shape[1], block0_anchor.shape[1], block0_attr.shape[1],
                                         output_dim=ssa.GATED_OUTPUT_DIM)
    log(f'  训练 main baseline gated: train_blocks=[0], samples={len(block0_labels)}', result_file)
    base_model = ssa.train_gated_fusion(base_model, block0_emb, block0_anchor,
                                        block0_attr, block0_labels, device=device)

    incremental_model = None
    residual_attr_new_model = None
    combo_models = {}
    results = {}
    for block in range(1, num_blocks + 1):
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue
        anchor_emb, attr = encode_block_semantics(
            dataset_name, df, text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        day_features, n_days = ssa.extract_day_features(df[time_col])

        base_features = ssa.apply_gated_fusion(base_model, emb, anchor_emb, attr, device)
        base_nmi, base_ami, base_ari = ssa.cluster_and_evaluate(
            base_features, day_features, n_days, labels, merge_enabled=True
        )
        add_result(results, METHOD_MAIN, block, base_nmi, base_ami, base_ari)

        eval_method('ablation:sbert', emb, day_features, n_days, labels, block, results)
        sbert_anchor = np.hstack([normalize(emb, norm='l2'), normalize(anchor_emb, norm='l2')]).astype(np.float32)
        sbert_attr = np.hstack([normalize(emb, norm='l2'), normalize(attr, norm='l2')]).astype(np.float32)
        anchor_attr = np.hstack([normalize(anchor_emb, norm='l2'), normalize(attr, norm='l2')]).astype(np.float32)
        sbert_anchor_attr = np.hstack([
            normalize(emb, norm='l2'),
            normalize(anchor_emb, norm='l2'),
            normalize(attr, norm='l2'),
        ]).astype(np.float32)
        raw_ablation_features = {
            ('dense', 'anchor'): ('ablation:sbert+anchor', sbert_anchor),
            ('dense', 'attr'): ('ablation:sbert+attr', sbert_attr),
            ('anchor', 'attr'): ('ablation:anchor+attr', anchor_attr),
            ('dense', 'anchor', 'attr'): ('ablation:sbert+anchor+attr', sbert_anchor_attr),
        }
        for _, (method_name, raw_features) in raw_ablation_features.items():
            nmi, ami, ari = ssa.cluster_and_evaluate(
                raw_features, day_features, n_days, labels, merge_enabled=False
            )
            add_result(results, f'{method_name}+no_merge', block, nmi, ami, ari)

        train_start = max(0, block - INCREMENTAL_WINDOW)
        train_blocks = list(range(train_start, block))
        train_data = make_training_data(
            dataset_name, open_set_dir, columns, train_blocks, event_id_col,
            text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        if train_data is None:
            log(f'  Block M{block}: 无可用前序训练数据, 跳过', result_file)
            continue
        train_emb, train_anchor, train_attr, train_labels = train_data
        train_data_attr_new = make_training_data_attr_new(
            dataset_name, open_set_dir, columns, train_blocks, event_id_col,
            text_col, hashtags_col, mentions_col, user_col, entities_col,
            cache_path, anchor_cache, result_file, client
        )
        if incremental_model is None or incremental_model.dense_dim != train_emb.shape[1] or incremental_model.anchor_dim != train_anchor.shape[1] or incremental_model.attr_dim != train_attr.shape[1]:
            incremental_model = ssa.GatedThreeWayFusion(train_emb.shape[1], train_anchor.shape[1], train_attr.shape[1],
                                                        output_dim=ssa.GATED_OUTPUT_DIM)
        log(f'  Block M{block}: 增量训练 gated, train_blocks={train_blocks}, samples={len(train_labels)}', result_file)
        incremental_model = ssa.train_gated_fusion(
            incremental_model, train_emb, train_anchor, train_attr, train_labels, device=device
        )
        inc_features = ssa.apply_gated_fusion(incremental_model, emb, anchor_emb, attr, device)
        inc_nmi, inc_ami, inc_ari = cluster_with_merge_features(
            emb, inc_features, day_features, n_days, labels
        )
        add_result(results, METHOD_INCREMENTAL, block, inc_nmi, inc_ami, inc_ari)
        gated_cluster_nmi, gated_cluster_ami, gated_cluster_ari = ssa.cluster_and_evaluate(
            inc_features, day_features, n_days, labels, merge_enabled=True
        )
        add_result(
            results, METHOD_PREBLOCK3_GATED_CLUSTER_MERGE, block,
            gated_cluster_nmi, gated_cluster_ami, gated_cluster_ari
        )
        if train_data_attr_new is not None:
            train_emb_new, train_anchor_new, train_attr_new, train_labels_new = train_data_attr_new
            if residual_attr_new_model is None or residual_attr_new_model.dense_dim != train_emb_new.shape[1] or residual_attr_new_model.anchor_dim != train_anchor_new.shape[1] or residual_attr_new_model.attr_dim != train_attr_new.shape[1]:
                residual_attr_new_model = ResidualGatedFusion(
                    train_emb_new.shape[1], train_anchor_new.shape[1], train_attr_new.shape[1]
                )
            log(f'  Block M{block}: 训练 residual gated attr_new, train_blocks={train_blocks}, samples={len(train_labels_new)}', result_file)
            residual_attr_new_model = train_residual_gated_ce(
                residual_attr_new_model, train_emb_new, train_anchor_new, train_attr_new, train_labels_new, device=device
            )
            attr_new = build_attr_new(
                df, emb, open_set_dir, columns, train_blocks, user_col, hashtags_col, entities_col
            )
            residual_features = apply_residual_gated(
                residual_attr_new_model, emb, anchor_emb, attr_new, device
            )
            res_nmi, res_ami, res_ari = cluster_with_merge_features(
                emb, residual_features, day_features, n_days, labels
            )
            add_result(results, METHOD_RESIDUAL_ATTR_NEW, block, res_nmi, res_ami, res_ari)
        for combo, (method_name, _) in raw_ablation_features.items():
            combo_models[combo] = train_combo_gated(
                combo_models.get(combo), combo, train_emb, train_anchor, train_attr, train_labels, device
            )
            gated_features = apply_combo_gated(combo_models[combo], combo, emb, anchor_emb, attr, device)
            nmi, ami, ari = ssa.cluster_and_evaluate(
                gated_features, day_features, n_days, labels, merge_enabled=True
            )
            add_result(results, f'{method_name}+merge', block, nmi, ami, ari)

        log(f'\n  Block M{block} ({len(df)} samples, {len(set(labels))} events, {n_days} days)', result_file)
        log(f'  main_block0_gated              NMI:{base_nmi:.4f}  AMI:{base_ami:.4f}  ARI:{base_ari:.4f}', result_file)
        log(f'  rolling{INCREMENTAL_WINDOW}_incremental_gated   NMI:{inc_nmi:.4f}  AMI:{inc_ami:.4f}  ARI:{inc_ari:.4f}', result_file)
        for method in sorted(results.keys()):
            if method in (METHOD_MAIN, METHOD_INCREMENTAL):
                continue
            latest = results[method][-1]
            if latest[0] == block:
                log(f'  {method:<34} NMI:{latest[1]:.4f}  AMI:{latest[2]:.4f}  ARI:{latest[3]:.4f}', result_file)
    for method, method_results in results.items():
        if method_results:
            avg = [np.mean([r[i] for r in method_results]) for i in (1, 2, 3)]
            log(f'\n  Avg {dataset_name} {method}: NMI:{avg[0]:.4f}  AMI:{avg[1]:.4f}  ARI:{avg[2]:.4f}', result_file)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['Event2012', 'Event2018', 'all'], default='all')
    args = parser.parse_args()
    open_columns_2012 = [
        'original_index', 'event_id', 'tweet_id', 'text', 'user_id', 'created_at',
        'user_loc', 'place_type', 'place_full_name', 'place_country_code', 'hashtags',
        'user_mentions', 'image_urls', 'entities', 'words', 'filtered_words',
        'sampled_words', 'date'
    ]
    open_columns_2018 = [
        'original_index', 'tweet_id', 'user_name', 'text', 'time', 'event_id',
        'user_mentions', 'hashtags', 'urls', 'words', 'created_at', 'filtered_words',
        'entities', 'sampled_words', 'date'
    ]
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    result_suffix = args.dataset if args.dataset != 'all' else 'all'
    result_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f'main_incremental_{result_suffix}_results.txt'
    )
    with open(result_path, 'w') as result_file:
        if args.dataset in ('Event2012', 'all'):
            run_open_incremental('Event2012', os.path.join(base, 'data/Event2012/open_set'), open_columns_2012,
                                 1, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_id', 'entities', 21, result_file)
        if args.dataset in ('Event2018', 'all'):
            run_open_incremental('Event2018', os.path.join(base, 'data/Event2018/open_set'), open_columns_2018,
                                 5, 'created_at', 'text', 'hashtags', 'user_mentions', 'user_name', 'entities', 16, result_file)
    print(f'\n结果已保存至 {result_path}')


if __name__ == '__main__':
    main()
