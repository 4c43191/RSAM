import os
import sys
import argparse
import hashlib
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import normalize

import main as ssa
from utils import preprocess_sentence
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

METHOD_MAIN = f'preblock{INCREMENTAL_WINDOW}_sbert_cluster+residual_sa_merge'
LLM_ANCHOR_TAGS = ('gpt4omini', 'llama3', 'qwen')


def _load_json_anchor_cache(cache_path):
    if not os.path.exists(cache_path):
        return {}
    return ssa.load_anchor_cache(cache_path)


def _cache_key(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def encode_block_semantics_from_cache(dataset_name, df, text_col, hashtags_col, mentions_col,
                                      anchor_json_path, anchor_emb_cache_path, result_file):
    texts = np.array([preprocess_sentence(str(s)) for s in df[text_col].values])
    ht_list = df[hashtags_col].values if hashtags_col in df.columns else None
    mt_list = df[mentions_col].values if mentions_col in df.columns else None
    cache = _load_json_anchor_cache(anchor_json_path)
    anchors = []
    hit = 0
    old_hit = 0
    for i, text in enumerate(texts):
        key = _cache_key(text)
        value = cache.get(key)
        if value is None:
            ht = str(ht_list[i]) if ht_list is not None else ''
            mt = str(mt_list[i]) if mt_list is not None else ''
            old_key = hashlib.md5(f'{text}||{ht}||{mt}'.encode('utf-8')).hexdigest()
            value = cache.get(old_key)
            if value is not None:
                old_hit += 1
        if value is None:
            value = []
        else:
            hit += 1
        anchors.append(value)
    log(f'  anchor cache {os.path.basename(anchor_json_path)}: hit {hit}/{len(texts)}, old_key_hit={old_hit}, missing={len(texts)-hit}', result_file)
    anchor_emb = ssa.encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache_path)
    return anchor_emb


def make_sa_train_data_with_anchor_tag(dataset_name, open_set_dir, columns, train_blocks, event_id_col,
                                       text_col, hashtags_col, mentions_col, anchor_json_path,
                                       anchor_emb_cache_path, result_file):
    all_emb, all_anchor, all_labels = [], [], []
    for block in train_blocks:
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(set(labels)) < 2:
            continue
        anchor_emb = encode_block_semantics_from_cache(
            dataset_name, df, text_col, hashtags_col, mentions_col,
            anchor_json_path, anchor_emb_cache_path, result_file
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


def run_open_main_for_anchor_tag(dataset_name, open_set_dir, columns, event_id_col, time_col,
                                 text_col, hashtags_col, mentions_col, num_blocks,
                                 anchor_tag, result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Open-set main scheme with anchor LLM: {dataset_name} / {anchor_tag}', result_file)
    log(f'  Method: {METHOD_MAIN}', result_file)
    log(f'{"="*60}', result_file)

    anchor_json_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{anchor_tag}.json')
    anchor_emb_cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{anchor_tag}.pkl')
    if not os.path.exists(anchor_json_path):
        log(f'  [ERROR] anchor cache not found: {anchor_json_path}', result_file)
        return {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sa_model = None
    results = {}
    method_name = f'{METHOD_MAIN}:{anchor_tag}'

    for block in range(1, num_blocks + 1):
        item = load_block(open_set_dir, block, columns)
        if item is None:
            continue
        arr, df, emb = item
        labels = arr[:, event_id_col]
        if len(df) < 2 or len(set(labels)) < 2:
            continue

        train_blocks = list(range(max(0, block - INCREMENTAL_WINDOW), block))
        train_data = make_sa_train_data_with_anchor_tag(
            dataset_name, open_set_dir, columns, train_blocks, event_id_col,
            text_col, hashtags_col, mentions_col, anchor_json_path,
            anchor_emb_cache_path, result_file
        )
        if train_data is None:
            log(f'  Block M{block}: 无可用前序训练数据, 跳过', result_file)
            continue

        train_emb, train_anchor, train_labels = train_data
        log(f'  Block M{block}: train Residual(sbert+anchor), train_blocks={train_blocks}, samples={len(train_labels)}', result_file)
        sa_model = train_sa_model(sa_model, train_emb, train_anchor, train_labels, device)

        anchor_emb = encode_block_semantics_from_cache(
            dataset_name, df, text_col, hashtags_col, mentions_col,
            anchor_json_path, anchor_emb_cache_path, result_file
        )
        sa_features = apply_sa_model(sa_model, emb, anchor_emb, device)
        day_features, n_days = ssa.extract_day_features(df[time_col])
        nmi, ami, ari = cluster_with_merge_features(emb, sa_features, day_features, n_days, labels)
        add_result(results, method_name, block, nmi, ami, ari)

        log(f'\n  Block M{block} ({len(df)} samples, {len(set(labels))} events, {n_days} days)', result_file)
        log(f'  {method_name:<75} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)

    if results.get(method_name):
        avg = [np.mean([r[i] for r in results[method_name]]) for i in (1, 2, 3)]
        log(f'\n  Avg {dataset_name} {method_name}: NMI:{avg[0]:.4f}  AMI:{avg[1]:.4f}  ARI:{avg[2]:.4f}', result_file)
    return results


def run_closed_main_for_anchor_tag(dataset_name, closed_set_dir, columns, event_id_col, time_col,
                                   text_col, hashtags_col, mentions_col, anchor_tag, result_file):
    log(f'\n{"="*60}', result_file)
    log(f'  Closed-set main scheme with anchor LLM: {dataset_name} / {anchor_tag}', result_file)
    log(f'  Method: {METHOD_MAIN}', result_file)
    log(f'{"="*60}', result_file)

    data_path = os.path.join(closed_set_dir, 'data.npy')
    split_path = os.path.join(closed_set_dir, 'split_indices.pkl')
    emb_path = os.path.join(closed_set_dir, f'{EMB_TYPE}_embeddings.pkl')
    anchor_json_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchors_{anchor_tag}.json')
    anchor_emb_cache_path = os.path.join(ssa.CACHE_DIR, f'{dataset_name}_anchor_emb_{anchor_tag}.pkl')
    if not os.path.exists(data_path) or not os.path.exists(split_path) or not os.path.exists(emb_path):
        log(f'  [ERROR] closed-set 数据或 embedding 缺失: {closed_set_dir}', result_file)
        return {}
    if not os.path.exists(anchor_json_path):
        log(f'  [ERROR] anchor cache not found: {anchor_json_path}', result_file)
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

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_anchor = encode_block_semantics_from_cache(
        dataset_name, train_df, text_col, hashtags_col, mentions_col,
        anchor_json_path, anchor_emb_cache_path, result_file
    )
    test_anchor = encode_block_semantics_from_cache(
        dataset_name, test_df, text_col, hashtags_col, mentions_col,
        anchor_json_path, anchor_emb_cache_path, result_file
    )
    log(f'  train Residual(sbert+anchor), train_samples={len(train_labels)}, test_samples={len(test_labels)}', result_file)
    sa_model = train_sa_model(None, train_emb, train_anchor, train_labels, device)
    sa_features = apply_sa_model(sa_model, test_emb, test_anchor, device)
    day_features, n_days = ssa.extract_day_features(test_df[time_col])
    nmi, ami, ari = cluster_with_merge_features(test_emb, sa_features, day_features, n_days, test_labels)

    results = {}
    method_name = f'{METHOD_MAIN}:{anchor_tag}'
    add_result(results, method_name, 'closed', nmi, ami, ari)
    log(f'\n  Closed test ({len(test_df)} samples, {len(set(test_labels))} events, {n_days} days)', result_file)
    log(f'  {method_name:<75} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['Event2012', 'Event2018', 'all'], default='all')
    parser.add_argument('--mode', choices=['open_set', 'closed_set', 'both'], default='open_set')
    parser.add_argument('--anchor_tags', nargs='+', default=list(LLM_ANCHOR_TAGS), choices=list(LLM_ANCHOR_TAGS))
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
    tag_suffix = '-'.join(args.anchor_tags)
    result_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f'residual_sa_anchor_llms_{args.mode}_{result_suffix}_{tag_suffix}_results.txt'
    )

    with open(result_path, 'w') as result_file:
        log(f'Anchor tags: {", ".join(args.anchor_tags)}', result_file)
        for anchor_tag in args.anchor_tags:
            if args.dataset in ('Event2012', 'all'):
                if args.mode in ('closed_set', 'both'):
                    run_closed_main_for_anchor_tag(
                        'Event2012', os.path.join(base, 'data/Event2012/closed_set'), closed_columns_2012,
                        0, 'created_at', 'text', 'hashtags', 'user_mentions', anchor_tag, result_file
                    )
                if args.mode in ('open_set', 'both'):
                    run_open_main_for_anchor_tag(
                        'Event2012', os.path.join(base, 'data/Event2012/open_set'), open_columns_2012,
                        1, 'created_at', 'text', 'hashtags', 'user_mentions', 21, anchor_tag, result_file
                    )
            if args.dataset in ('Event2018', 'all'):
                if args.mode in ('closed_set', 'both'):
                    run_closed_main_for_anchor_tag(
                        'Event2018', os.path.join(base, 'data/Event2018/closed_set'), closed_columns_2018,
                        4, 'created_at', 'text', 'hashtags', 'user_mentions', anchor_tag, result_file
                    )
                if args.mode in ('open_set', 'both'):
                    run_open_main_for_anchor_tag(
                        'Event2018', os.path.join(base, 'data/Event2018/open_set'), open_columns_2018,
                        5, 'created_at', 'text', 'hashtags', 'user_mentions', 16, anchor_tag, result_file
                    )
    print(f'\n结果已保存至 {result_path}')


if __name__ == '__main__':
    main()
