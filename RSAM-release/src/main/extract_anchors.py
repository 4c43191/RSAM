"""
Pre-extract LLM semantic anchors for SSA experiments.

Usage:
  cd src/main/
  python extract_anchors.py --dataset Event2012
  python extract_anchors.py --dataset Event2018
  python extract_anchors.py --dataset all
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '../..'))

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, SCRIPT_DIR)

from utils import preprocess_sentence
from main import (
    CACHE_DIR,
    extract_anchors_batch,
    encode_anchors_sbert,
    log,
)
from config import (
    QWEN_CHAT_BASE_URL, QWEN_CHAT_API_KEY, QWEN_CHAT_MODEL,
    LLAMA3_BASE_URL, LLAMA3_API_KEY, LLAMA3_MODEL,
    GPT4O_MINI_BASE_URL, GPT4O_MINI_API_KEY, GPT4O_MINI_MODEL,
)

MODEL_CONFIGS = {
    'qwen': {
        'base_url': QWEN_CHAT_BASE_URL,
        'api_key': QWEN_CHAT_API_KEY,
        'model': QWEN_CHAT_MODEL,
        'cache_tag': 'qwen',
    },
    'llama3': {
        'base_url': LLAMA3_BASE_URL,
        'api_key': LLAMA3_API_KEY,
        'model': LLAMA3_MODEL,
        'cache_tag': 'llama3',
    },
    'gpt4omini': {
        'base_url': GPT4O_MINI_BASE_URL,
        'api_key': GPT4O_MINI_API_KEY,
        'model': GPT4O_MINI_MODEL,
        'cache_tag': 'gpt4omini',
    },
}


DATASET_CONFIGS = {
    'Event2012': {
        'closed_set_dir': os.path.join(PROJECT_ROOT, 'data/Event2012/closed_set'),
        'open_set_dir': os.path.join(PROJECT_ROOT, 'data/Event2012/open_set'),
        'num_blocks': 21,
        'closed_columns': [
            'event_id', 'tweet_id', 'text', 'user_id', 'created_at', 'user_loc',
            'place_type', 'place_full_name', 'place_country_code', 'hashtags',
            'user_mentions', 'image_urls', 'entities', 'words', 'filtered_words',
            'sampled_words',
        ],
        'open_columns': [
            'original_index', 'event_id', 'tweet_id', 'text', 'user_id', 'created_at',
            'user_loc', 'place_type', 'place_full_name', 'place_country_code', 'hashtags',
            'user_mentions', 'image_urls', 'entities', 'words', 'filtered_words',
            'sampled_words', 'date',
        ],
        'text_col': 'text',
        'hashtags_col': 'hashtags',
        'mentions_col': 'user_mentions',
    },
    'Event2018': {
        'closed_set_dir': os.path.join(PROJECT_ROOT, 'data/Event2018/closed_set'),
        'open_set_dir': os.path.join(PROJECT_ROOT, 'data/Event2018/open_set'),
        'num_blocks': 16,
        'closed_columns': [
            'tweet_id', 'user_name', 'text', 'time', 'event_id', 'user_mentions',
            'hashtags', 'urls', 'words', 'created_at', 'filtered_words', 'entities',
            'sampled_words',
        ],
        'open_columns': [
            'original_index', 'tweet_id', 'user_name', 'text', 'time', 'event_id',
            'user_mentions', 'hashtags', 'urls', 'words', 'created_at', 'filtered_words',
            'entities', 'sampled_words', 'date',
        ],
        'text_col': 'text',
        'hashtags_col': 'hashtags',
        'mentions_col': 'user_mentions',
    },
}


def load_dataframe(npy_path, columns):
    arr = np.load(npy_path, allow_pickle=True)
    return pd.DataFrame(data=arr, columns=columns)


def collect_dataset_frames(dataset_name, config, include_closed=True, include_open=True):
    frames = []
    if include_closed:
        closed_npy = os.path.join(config['closed_set_dir'], 'data.npy')
        if os.path.exists(closed_npy):
            frames.append(('closed_set', load_dataframe(closed_npy, config['closed_columns'])))
    if include_open:
        for block in range(0, config['num_blocks'] + 1):
            block_npy = os.path.join(config['open_set_dir'], str(block), f'{block}.npy')
            if os.path.exists(block_npy):
                frames.append((f'open_set/M{block}', load_dataframe(block_npy, config['open_columns'])))
    return frames


def extract_for_dataset(dataset_name, include_closed=True, include_open=True, build_embedding_cache=True, result_file=None, model='qwen'):
    config = DATASET_CONFIGS[dataset_name]
    frames = collect_dataset_frames(dataset_name, config, include_closed, include_open)
    if not frames:
        log(f'[{dataset_name}] 未找到可处理数据。', result_file)
        return

    text_col = config['text_col']
    hashtags_col = config['hashtags_col']
    mentions_col = config['mentions_col']
    model_cfg = MODEL_CONFIGS[model]
    cache_tag = model_cfg['cache_tag']
    cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchors_{cache_tag}.json')
    anchor_emb_cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchor_emb_{cache_tag}.pkl')
    llm_client = OpenAI(base_url=model_cfg['base_url'], api_key=model_cfg['api_key'])
    llm_model = model_cfg['model']
    log(f'  LLM 模型: {llm_model}  缓存: {cache_path}', result_file)

    all_texts = []
    all_raw_texts = []
    all_hashtags = []
    all_mentions = []

    log(f'\n{"=" * 60}', result_file)
    log(f'预提取锚点: {dataset_name}', result_file)
    log(f'{"=" * 60}', result_file)

    for split_name, df in frames:
        n = len(df)
        log(f'  收集 {split_name}: {n} 条', result_file)
        all_texts.extend(preprocess_sentence(str(s)) for s in df[text_col].values)
        all_raw_texts.extend(str(s) for s in df[text_col].values)
        if hashtags_col in df.columns:
            all_hashtags.extend(df[hashtags_col].values)
        else:
            all_hashtags.extend([''] * n)
        if mentions_col in df.columns:
            all_mentions.extend(df[mentions_col].values)
        else:
            all_mentions.extend([''] * n)

    # 按预处理文本去重 (closed_set 和 open_set 可能包含相同推文)
    import hashlib
    seen_keys = set()
    dedup_texts, dedup_raw, dedup_ht, dedup_mt = [], [], [], []
    n_total = len(all_texts)
    for t, r, h, m in zip(all_texts, all_raw_texts, all_hashtags, all_mentions):
        key = hashlib.md5(t.encode('utf-8')).hexdigest()
        if key not in seen_keys:
            seen_keys.add(key)
            dedup_texts.append(t)
            dedup_raw.append(r)
            dedup_ht.append(h)
            dedup_mt.append(m)
    n_dedup = len(dedup_texts)
    if n_dedup < n_total:
        log(f'  去重: {n_total} → {n_dedup} 条 (去除 {n_total - n_dedup} 条重复)', result_file)

    all_texts = np.array(dedup_texts)
    all_raw_texts = np.array(dedup_raw)
    all_hashtags = np.array(dedup_ht, dtype=object)
    all_mentions = np.array(dedup_mt, dtype=object)

    log(f'  总计: {len(all_texts)} 条（去重后），缓存文件: {cache_path}', result_file)
    anchors = extract_anchors_batch(
        all_texts,
        all_raw_texts,
        all_hashtags,
        all_mentions,
        cache_path,
        result_file,
        llm_client=llm_client,
        llm_model=llm_model,
    )

    if build_embedding_cache:
        log(f'  构建/补全锚点 SBERT 向量缓存...', result_file)
        encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache_path)
        log(f'  锚点 SBERT 向量缓存完成: {anchor_emb_cache_path}', result_file)

    log(f'[{dataset_name}] 完成。', result_file)


def parse_args():
    parser = argparse.ArgumentParser(description='Pre-extract LLM anchors for SSA main experiments.')
    parser.add_argument('--dataset', choices=['Event2012', 'Event2018', 'all'], default='all', nargs='?', const='all')
    parser.add_argument('--model', choices=['qwen', 'llama3', 'gpt4omini'], default='qwen')
    parser.add_argument('--closed-only', action='store_true')
    parser.add_argument('--open-only', action='store_true')
    parser.add_argument('--skip-emb-cache', action='store_true')
    parser.add_argument('--log-file', default=os.path.join(SCRIPT_DIR, 'anchor_extraction.log'))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.closed_only and args.open_only:
        raise ValueError('--closed-only and --open-only cannot be used together')

    include_closed = not args.open_only
    include_open = not args.closed_only
    datasets = ['Event2012', 'Event2018'] if args.dataset == 'all' else [args.dataset]

    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, 'w', encoding='utf-8') as result_file:
        for dataset_name in datasets:
            extract_for_dataset(
                dataset_name,
                include_closed=include_closed,
                include_open=include_open,
                build_embedding_cache=not args.skip_emb_cache,
                result_file=result_file,
                model=args.model,
            )
    print(f'\n锚点预提取日志已保存至 {args.log_file}')


if __name__ == '__main__':
    main()
