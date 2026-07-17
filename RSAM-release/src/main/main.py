"""
SSA + Hyperbolic + Gated Cross-Attention Fusion + HDBSCAN

方案核心:
  1. LLM 结构化语义锚点提取 (替代 TF-IDF 关键词)
  2. 双曲空间投影 (HyperbolicEncoder)
  3. 门控交叉注意力融合: 用稠密嵌入门控锚点稀疏特征
  4. 三路融合: 门控融合输出 + 属性特征 → 时间分簇 + HDBSCAN

对比实验:
  - hyper+3way+gated+hdbscan (完整方案)
  - hyper+gated+hdbscan (去掉属性/3way)
  - hyper+3way+hdbscan (去掉门控, 简单拼接)

Usage:
  cd src/main/
  python main.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import numpy as np
import pickle
import json
import re
import hashlib
import time
import pandas as pd
import threading
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.cluster import normalized_mutual_info_score, adjusted_mutual_info_score, adjusted_rand_score
from scipy.sparse import lil_matrix
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # Optional for cached experiments that do not encode text.
    SentenceTransformer = None
import hdbscan
import torch
import torch.nn as nn
import torch.optim as optim
try:
    from openai import OpenAI
except Exception:  # Optional when all LLM outputs are already cached.
    OpenAI = None
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import preprocess_sentence
from config import (
    LLAMA3_BASE_URL, LLAMA3_API_KEY, LLAMA3_MODEL,
    GPT4O_MINI_BASE_URL, GPT4O_MINI_API_KEY, GPT4O_MINI_MODEL,
)
from data_utils import load_split_indices
try:
    import umap
except Exception:  # Optional for cached experiments that do not use UMAP.
    umap = None

# ============================================================
#  超参数
# ============================================================
ANCHOR_CACHE_TAG = 'gpt4omini'   # 锚点缓存标签 (切换 LLM 时修改此处)
LLM_MAX_WORKERS = 64      # LLM 并发线程数
LLM_MAX_RETRIES = 3       # LLM 调用最大重试次数
GATED_OUTPUT_DIM = 256    # 门控融合输出维度
ATTR_DIM = 64             # 属性特征维度
UMAP_DIM = 64             # UMAP 双曲空间输出维度
# 三路融合权重
ALPHA3 = 0.5
BETA3 = 0.3
GAMMA3 = 0.2
# 合并参数 (Top-K / τ)
MERGE_K = 2
MERGE_TAU = 0.78

# ============================================================
#  缓存路径
# ============================================================
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')


# ============================================================
#  工具函数
# ============================================================

def load_embeddings(path):
    with open(path, 'rb') as f:
        embeddings = pickle.load(f)
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.numpy()
    return np.array(embeddings, dtype=np.float32)


def evaluate(labels_true, labels_pred):
    nmi = normalized_mutual_info_score(labels_true, labels_pred)
    ami = adjusted_mutual_info_score(labels_true, labels_pred)
    ari = adjusted_rand_score(labels_true, labels_pred)
    return nmi, ami, ari


def log(msg, file=None):
    print(msg, flush=True)
    if file:
        file.write(msg + '\n')
        file.flush()


def make_cache_key(text, hashtags=None, mentions=None):
    """为每条推文生成唯一缓存 key (仅基于文本的 MD5, 避免 hashtags/mentions 格式差异导致缓存失效)"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def load_anchor_cache(cache_path):
    """加载锚点缓存文件"""
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_anchor_cache(cache_path, cache_dict):
    """保存锚点缓存文件 (原子写入: 先写临时文件再重命名, 防止 Ctrl+C 损坏)"""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = cache_path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(cache_dict, f, ensure_ascii=False, indent=1)
    os.replace(tmp_path, cache_path)


# ============================================================
#  Stage 1: LLM 结构化语义锚点提取 (三阶段单次调用)
# ============================================================

ANCHOR_EXTRACTION_PROMPT = """You are an expert in Social Event Detection. Your task is to extract structured semantic anchors from a tweet to uniquely identify the specific real-world event it discusses.

### Three-Phase Extraction Process:

**Phase 1 - Primitive Identification**: Identify ALL semantically discriminative primitives from the tweet:
- Named entities (persons, locations, organizations)
- Core actions/event phrases (e.g., "files released", "5-point-plan", "suicide bombing")
- Key modifiers that distinguish similar events (e.g., "secret", "federal", "once-secret")

**Phase 2 - Semantic Consistency Verification**: ONLY keep primitives that can be directly traced back to the input text, hashtags, or mentions. Do NOT hallucinate or infer entities not present in the input. This is a CLOSED extraction - no external knowledge injection.

**Phase 3 - Normalization & Deduplication**:
- Lowercase and hyphenate multi-word phrases (e.g., "Boy Scouts" -> "boy-scouts")
- Merge synonyms (e.g., "five point plan" / "5 point plan" -> "5-point-plan")
- Remove redundant substrings (e.g., keep "perversion-files" over "perversion")
- Remove pure stopwords, emoticons, and non-informative tokens

### Input:
Text: {text}
Hashtags: {hashtags}
Mentions: {mentions}

### Output:
Return ONLY a JSON list of normalized anchor strings. Return [] if the tweet is pure noise/chatter with no event content.
Examples:
["romney", "5-point-plan", "debate"]
["boy-scouts", "perversion-files", "released"]
[]"""


def _safe_format_prompt(text, hashtags, mentions):
    """安全构造 prompt, 避免 text 中的 {/} 导致 format 崩溃"""
    return ANCHOR_EXTRACTION_PROMPT.format(
        text=text.replace('{', '{{').replace('}', '}}'),
        hashtags=str(hashtags).replace('{', '{{').replace('}', '}}') if hashtags else "None",
        mentions=str(mentions).replace('{', '{{').replace('}', '}}') if mentions else "None"
    )


def extract_anchors_single(text, hashtags, mentions, client, model=None):
    """对单条推文调用 LLM 提取语义锚点"""
    _model = model if model is not None else LLAMA3_MODEL
    prompt = _safe_format_prompt(text, hashtags, mentions)
    for attempt in range(LLM_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )
            content = response.choices[0].message.content.strip()
            # 处理 think 标签
            if '</think>' in content:
                content = content.split('</think>')[-1].strip()
            # 去除 markdown code fence
            content = re.sub(r'```(?:json)?\s*', '', content)
            content = content.strip('`').strip()
            # 提取 JSON 列表
            json_match = re.search(r'\[.*?\]', content, re.DOTALL)
            if json_match:
                anchors = json.loads(json_match.group())
                if isinstance(anchors, list):
                    return [str(a).lower().strip() for a in anchors if isinstance(a, str) and a.strip()]
            return []
        except Exception as e:
            if attempt < LLM_MAX_RETRIES - 1:
                time.sleep(1)
            else:
                return []
    return []


def extract_anchors_batch(texts, raw_texts, hashtags_list, mentions_list,
                          cache_path, log_file=None, llm_client=None, llm_model=None):
    """
    批量提取语义锚点, 支持缓存复用。
    texts: 预处理后的文本 (用于缓存 key, 与 SBERT 对齐)
    raw_texts: 原始文本 (喂给 LLM, 信息更完整)
    返回: list of list of str (每条推文的锚点列表)
    """
    n = len(texts)
    cache = load_anchor_cache(cache_path)
    log(f'  锚点缓存: 已有 {len(cache)} 条, 共需 {n} 条', log_file)

    # 找出需要调用 LLM 的样本 (双 key 兼容: 先查新 key, 再查旧 key)
    results = [None] * n
    todo_indices = []
    migrated = 0
    for i in range(n):
        new_key = make_cache_key(texts[i])
        if new_key in cache:
            results[i] = cache[new_key]
        else:
            # 兼容旧缓存: 旧 key = MD5(text||hashtags||mentions)
            ht = str(hashtags_list[i]) if hashtags_list is not None else ""
            mt = str(mentions_list[i]) if mentions_list is not None else ""
            old_key = hashlib.md5(f"{texts[i]}||{ht}||{mt}".encode('utf-8')).hexdigest()
            if old_key in cache:
                results[i] = cache[old_key]
                cache[new_key] = cache[old_key]  # 迁移到新 key
                migrated += 1
            else:
                todo_indices.append(i)
    if migrated > 0:
        log(f'  缓存迁移: {migrated} 条旧 key → 新 key', log_file)

    log(f'  缓存命中 {n - len(todo_indices)}/{n}, 需新提取 {len(todo_indices)} 条', log_file)

    if not todo_indices:
        return results

    _client = llm_client if llm_client is not None else OpenAI(base_url=LLAMA3_BASE_URL, api_key=LLAMA3_API_KEY)
    lock = threading.Lock()
    completed = [0]  # 用列表包装以便在闭包中修改
    save_interval = 200

    def process_one(idx):
        ht = str(hashtags_list[idx]) if hashtags_list is not None else ""
        mt = str(mentions_list[idx]) if mentions_list is not None else ""
        # 用原始文本喂 LLM, 信息更完整
        llm_text = raw_texts[idx] if raw_texts is not None else texts[idx]
        anchors = extract_anchors_single(llm_text, ht, mt, _client, model=llm_model)
        return idx, anchors, make_cache_key(texts[idx])

    with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as executor:
        futures = {executor.submit(process_one, idx): idx for idx in todo_indices}
        for future in as_completed(futures):
            idx, anchors, key = future.result()
            results[idx] = anchors
            with lock:
                cache[key] = anchors
                completed[0] += 1
                cnt = completed[0]
            if cnt % 100 == 0:
                log(f'    LLM 提取进度: {cnt}/{len(todo_indices)}', log_file)
            if cnt % save_interval == 0:
                with lock:
                    save_anchor_cache(cache_path, cache)

    # 最终保存
    save_anchor_cache(cache_path, cache)
    log(f'  锚点提取完成, 缓存已更新 ({len(cache)} 条)', log_file)

    # 确保没有 None
    for i in range(n):
        if results[i] is None:
            results[i] = []

    return results


# ============================================================
#  锚点词 SBERT 向量化 + 缓存
# ============================================================

# 每个数据集对应的 SBERT 模型 (与 preprocess 一致)
DATASET_SBERT_MODEL = {
    'Event2012': 'all-MiniLM-L6-v2',
    'Event2018': 'distiluse-base-multilingual-cased-v1',
}

# 全局 SBERT 模型缓存 (延迟加载)
_sbert_model_cache = {}

def get_sbert_model(dataset_name):
    model_name = DATASET_SBERT_MODEL.get(dataset_name, 'all-MiniLM-L6-v2')
    if model_name not in _sbert_model_cache:
        if SentenceTransformer is None:
            from sentence_transformers import SentenceTransformer as _SentenceTransformer
        else:
            _SentenceTransformer = SentenceTransformer
        _sbert_model_cache[model_name] = _SentenceTransformer(model_name, device='cpu')
    return _sbert_model_cache[model_name], model_name


def encode_anchors_sbert(anchor_lists, dataset_name, cache_path=None):
    """
    将锚点词列表拼接成文本, 用 SBERT 编码为稠密向量。
    支持缓存: 缓存文件为 .pkl, key=MD5(拼接文本), value=向量。
    返回: (n, emb_dim) np.float32 矩阵
    """
    model_name = DATASET_SBERT_MODEL.get(dataset_name, 'all-MiniLM-L6-v2')
    if cache_path:
        root, ext = os.path.splitext(cache_path)
        cache_path = f'{root}_{model_name.replace("/", "_")}{ext}'
    n = len(anchor_lists)

    # 加载向量缓存
    emb_cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            emb_cache = pickle.load(f)

    # 拼接锚点文本
    anchor_texts = []
    for anchors in anchor_lists:
        text = " ".join(anchors) if anchors else "[empty]"
        anchor_texts.append(text)

    # 找出未缓存的
    results = [None] * n
    todo_indices = []
    for i, text in enumerate(anchor_texts):
        key = hashlib.md5(text.encode('utf-8')).hexdigest()
        if key in emb_cache:
            results[i] = emb_cache[key]
        else:
            todo_indices.append(i)

    # 批量编码未缓存的
    if todo_indices:
        model, _ = get_sbert_model(dataset_name)
        todo_texts = [anchor_texts[i] for i in todo_indices]
        embeddings = model.encode(todo_texts, batch_size=256, show_progress_bar=False,
                                   normalize_embeddings=True)
        for j, idx in enumerate(todo_indices):
            key = hashlib.md5(anchor_texts[idx].encode('utf-8')).hexdigest()
            emb_cache[key] = embeddings[j]
            results[idx] = embeddings[j]

        # 保存缓存 (原子写入)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp_path = cache_path + '.tmp'
            with open(tmp_path, 'wb') as f:
                pickle.dump(emb_cache, f)
            os.replace(tmp_path, cache_path)

    return normalize(np.array(results, dtype=np.float32), norm='l2')


# ============================================================
#  门控交叉注意力三路融合模块
# ============================================================

class GatedThreeWayFusion(nn.Module):
    """
    三路门控交叉注意力融合模块

    用稠密嵌入 (双曲投影) 作为全局语义信号,
    分别对锚点特征和属性特征生成门控权重,
    三路特征全部参与门控 + 投影融合。

    输入: projected_emb (dense_dim), anchor_emb (anchor_dim), attr (attr_dim)
    输出: fused (output_dim)
    """
    def __init__(self, dense_dim, anchor_dim, attr_dim, output_dim=None):
        super(GatedThreeWayFusion, self).__init__()
        self.dense_dim = dense_dim
        self.anchor_dim = anchor_dim
        self.attr_dim = attr_dim
        total_dim = dense_dim + anchor_dim + attr_dim

        # 锚点门控: 用全部三路拼接来计算锚点各维度的重要性
        self.gate_anchor = nn.Sequential(
            nn.Linear(total_dim, anchor_dim),
            nn.Sigmoid()
        )
        # 属性门控 (attr_dim > 0 时才创建)
        self.gate_attr = None
        if attr_dim > 0:
            self.gate_attr = nn.Sequential(
                nn.Linear(total_dim, attr_dim),
                nn.Sigmoid()
            )

        # 融合投影
        self.output_dim = output_dim if output_dim else total_dim
        self.out_proj = nn.Linear(total_dim, self.output_dim)
        self.layer_norm = nn.LayerNorm(self.output_dim)

    def forward(self, dense_emb, anchor_emb, attr_emb):
        # attr_emb 可能为空 (dim=0), 此时退化为两路门控
        parts = [dense_emb, anchor_emb]
        if self.attr_dim > 0:
            parts.append(attr_emb)
        combined = torch.cat(parts, dim=-1)
        # 门控
        g_anchor = self.gate_anchor(combined)
        gated_anchor = anchor_emb * g_anchor
        final_parts = [dense_emb, gated_anchor]
        if self.attr_dim > 0 and self.gate_attr is not None:
            g_attr = self.gate_attr(combined)
            gated_attr = attr_emb * g_attr
            final_parts.append(gated_attr)
        final = torch.cat(final_parts, dim=-1)
        output = self.layer_norm(self.out_proj(final))
        return output


def train_gated_fusion(fusion_model, X_dense, X_anchor, X_attr, labels,
                       device, epochs=30, lr=1e-3, batch_size=512):
    """用分类目标训练三路门控融合模块。"""
    fusion_model.to(device)
    fusion_model.train()

    unique_labels = np.unique(labels)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    y = np.array([label_to_idx[lbl] for lbl in labels])
    n_classes = len(unique_labels)

    classifier = nn.Linear(fusion_model.output_dim, n_classes).to(device)
    all_params = list(fusion_model.parameters()) + list(classifier.parameters())
    optimizer = optim.Adam(all_params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    t_dense = torch.tensor(X_dense, dtype=torch.float32)
    t_anchor = torch.tensor(X_anchor, dtype=torch.float32)
    t_attr = torch.tensor(X_attr, dtype=torch.float32)
    t_y = torch.tensor(y, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(t_dense, t_anchor, t_attr, t_y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        for bd, ba, bat, by in loader:
            bd, ba, bat, by = bd.to(device), ba.to(device), bat.to(device), by.to(device)
            optimizer.zero_grad()
            fused = fusion_model(bd, ba, bat)
            logits = classifier(fused)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    fusion_model.eval()
    return fusion_model


def apply_gated_fusion(fusion_model, X_dense, X_anchor, X_attr, device, batch_size=1024):
    """用训练好的三路门控融合模块批量提取融合特征。"""
    fusion_model.eval()
    t_dense = torch.tensor(X_dense, dtype=torch.float32)
    t_anchor = torch.tensor(X_anchor, dtype=torch.float32)
    t_attr = torch.tensor(X_attr, dtype=torch.float32)
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(t_dense), batch_size):
            bd = t_dense[i:i+batch_size].to(device)
            ba = t_anchor[i:i+batch_size].to(device)
            bat = t_attr[i:i+batch_size].to(device)
            out = fusion_model(bd, ba, bat)
            all_embs.append(out.cpu().numpy())
    return np.concatenate(all_embs, axis=0).astype(np.float32)


# ============================================================
#  属性特征构建
# ============================================================

def parse_list_field(val):
    """将属性列的值解析为字符串列表。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, list):
        results = []
        for v in val:
            if isinstance(v, (tuple, list)):
                results.append(str(v[0]).strip())
            elif v:
                results.append(str(v).strip())
        return results
    s = str(val).strip()
    if s in ('', '[]', 'nan', 'None'):
        return []
    s = s.strip('[]')
    items = [x.strip().strip("'\"") for x in s.split(',')]
    return [x for x in items if x]


def build_attribute_matrix(df, user_col, hashtags_col, entities_col, n_components=ATTR_DIM):
    """
    构建属性矩阵: 用户ID + Hashtag + 命名实体 → SVD 降维 → L2归一化
    """
    N = len(df)
    attr_to_idx = {}
    idx_counter = 0
    all_attrs = []

    for i in range(N):
        row_attrs = []
        uid = str(df.iloc[i][user_col]).strip()
        if uid and uid != 'nan':
            attr_key = f'user_{uid}'
            row_attrs.append(attr_key)
            if attr_key not in attr_to_idx:
                attr_to_idx[attr_key] = idx_counter
                idx_counter += 1
        hashtags = parse_list_field(df.iloc[i][hashtags_col])
        for h in hashtags:
            attr_key = f'ht_{h}'
            row_attrs.append(attr_key)
            if attr_key not in attr_to_idx:
                attr_to_idx[attr_key] = idx_counter
                idx_counter += 1
        entities = parse_list_field(df.iloc[i][entities_col])
        for e in entities:
            attr_key = f'ent_{e}'
            row_attrs.append(attr_key)
            if attr_key not in attr_to_idx:
                attr_to_idx[attr_key] = idx_counter
                idx_counter += 1
        all_attrs.append(row_attrs)

    n_attrs = idx_counter
    if n_attrs == 0:
        return np.zeros((N, n_components), dtype=np.float32)

    C = lil_matrix((N, n_attrs), dtype=np.float32)
    for i, row_attrs in enumerate(all_attrs):
        for attr_key in row_attrs:
            C[i, attr_to_idx[attr_key]] = 1.0
    C = C.tocsr()

    actual_components = min(n_components, n_attrs - 1, N - 1)
    if actual_components <= 0:
        return np.zeros((N, n_components), dtype=np.float32)
    svd = TruncatedSVD(n_components=actual_components, random_state=42)
    attr_emb = svd.fit_transform(C)
    return normalize(attr_emb, norm='l2').astype(np.float32)


# ============================================================
#  时间分簇 + HDBSCAN 聚类
# ============================================================

def extract_day_features(created_at_values):
    """将 created_at 转换为日级别数值特征。"""
    timestamps = pd.to_datetime(created_at_values)
    dates = timestamps.dt.date
    distinct_dates = sorted(dates.unique())
    n_days = len(distinct_dates)
    date_to_idx = {d: i for i, d in enumerate(distinct_dates)}
    day_indices = np.array([date_to_idx[d] for d in dates], dtype=np.float64).reshape(-1, 1)
    return day_indices, n_days


def umap_hyperbolic(embeddings, n_components=UMAP_DIM):
    """用 UMAP 映射到双曲空间, 再转换到 Poincaré Ball 使欧氏距离近似有效。"""
    if umap is None:
        import umap as _umap
    else:
        _umap = umap
    reducer = _umap.UMAP(
        n_components=n_components,
        output_metric='hyperboloid',
        random_state=42,
    )
    hyp_emb = reducer.fit_transform(embeddings)
    # hyperboloid (n+1 维) → Poincaré Ball (n 维)
    # 第 0 维是时间维 t, 后续 n 维是空间维 x
    # 映射公式: p = x / (1 + t)
    t = hyp_emb[:, :1]          # (N, 1)
    x = hyp_emb[:, 1:]          # (N, n_components)
    poincare = x / (1.0 + t)
    return poincare.astype(np.float32)


def temporal_grouping(day_features, n_days):
    """按时间特征将数据分成 n_days 个时间组 (非事件聚类)。"""
    n = len(day_features)
    if n_days >= n:
        return np.arange(n)
    km = KMeans(n_clusters=n_days, random_state=42, n_init=10)
    return km.fit_predict(day_features)


def merge_overclustered(labels, embeddings, k=MERGE_K, tau_min=MERGE_TAU):
    """后处理: Top-K + τ_min 合并过分割子簇。"""
    from sklearn.metrics.pairwise import cosine_similarity
    unique_labels = sorted(set(labels) - {-1})
    n_clusters = len(unique_labels)
    if n_clusters <= 1:
        return labels
    centroids = np.array([embeddings[labels == lbl].mean(axis=0) for lbl in unique_labels])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    centroids_norm = centroids / norms
    sim_matrix = cosine_similarity(centroids_norm)
    np.fill_diagonal(sim_matrix, -np.inf)
    actual_k = min(k, n_clusters - 1)
    topk_indices = np.argsort(sim_matrix, axis=1)[:, -actual_k:]
    topk_sets = [set(topk_indices[i]) for i in range(n_clusters)]
    edge_set = set()
    for i in range(n_clusters):
        for j in topk_sets[i]:
            pair = (min(i, j), max(i, j))
            if pair not in edge_set and sim_matrix[pair[0], pair[1]] >= tau_min:
                edge_set.add(pair)
    # Union-Find 合并
    parent = list(range(n_clusters))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    for i, j in edge_set:
        union(i, j)
    # 重新映射标签
    root_to_new = {}
    new_labels = labels.copy()
    for idx, lbl in enumerate(unique_labels):
        root = find(idx)
        if root not in root_to_new:
            root_to_new[root] = len(root_to_new)
        new_labels[labels == lbl] = root_to_new[root]
    n_before = n_clusters
    n_after = len(root_to_new)
    if n_before != n_after:
        print(f'    [Merge] {n_before} -> {n_after} clusters (top-{k}, τ>={tau_min})')
    return new_labels


MERGE_LLM_PROMPT = """You are summarizing a cluster of tweets about the same event.
Given the following representative tweets from one cluster, generate ONE strict and precise summary phrase (5-15 words) that captures the specific event they describe.
Do NOT add any information not present in the tweets. Output ONLY the summary phrase, nothing else.

Tweets:
{tweets}

Summary:"""


def merge_llm(labels, embeddings, raw_texts, dataset_name, merge_threshold=0.8):
    """后处理: 用 LLM 摘要 + SBERT 余弦相似度合并过分割子簇。
    对每个簇取 3 个最靠近质心的样本, 喂 LLM 生成精确摘要,
    再用 SBERT 编码摘要向量计算簇间余弦相似度, Union-Find 合并。
    """
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.metrics.pairwise import euclidean_distances

    unique_labels = sorted(set(labels) - {-1})
    if len(unique_labels) <= 1:
        return labels

    # 每个簇: 计算 centroid, 找最近的 3 个样本
    client = OpenAI(base_url=LLAMA3_BASE_URL, api_key=LLAMA3_API_KEY)
    model, _ = get_sbert_model(dataset_name)
    cluster_summaries = []

    for lbl in unique_labels:
        mask = labels == lbl
        cluster_emb = embeddings[mask]
        cluster_texts = raw_texts[mask] if isinstance(raw_texts, np.ndarray) else [raw_texts[i] for i, m in enumerate(mask) if m]
        centroid = cluster_emb.mean(axis=0, keepdims=True)
        # 找最近 3 个样本
        dists = euclidean_distances(centroid, cluster_emb)[0]
        k = min(3, len(cluster_emb))
        nearest_idx = np.argsort(dists)[:k]
        rep_texts = [str(cluster_texts[i]) for i in nearest_idx]
        # LLM 摘要
        tweets_str = "\n".join([f"- {t[:200]}" for t in rep_texts])
        prompt = MERGE_LLM_PROMPT.format(tweets=tweets_str)
        try:
            response = client.chat.completions.create(
                model=LLAMA3_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=50,
                temperature=0.0,
            )
            summary = response.choices[0].message.content.strip()
            if '</think>' in summary:
                summary = summary.split('</think>')[-1].strip()
        except Exception:
            summary = " ".join(rep_texts[0].split()[:10])
        cluster_summaries.append(summary)

    # SBERT 编码所有摘要
    summary_embs = model.encode(cluster_summaries, normalize_embeddings=True)
    sim_matrix = cosine_similarity(summary_embs)

    # Union-Find 合并
    parent = list(range(len(unique_labels)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            if sim_matrix[i, j] >= merge_threshold:
                union(i, j)

    # 重新映射标签
    root_to_new = {}
    new_labels = labels.copy()
    for idx, lbl in enumerate(unique_labels):
        root = find(idx)
        if root not in root_to_new:
            root_to_new[root] = len(root_to_new)
        new_labels[labels == lbl] = root_to_new[root]
    n_before = len(unique_labels)
    n_after = len(root_to_new)
    if n_before != n_after:
        print(f'    [MergeLLM] {n_before} -> {n_after} clusters (threshold={merge_threshold})')
    return new_labels


def sub_cluster_hdbscan(features, skip_merge=False, return_raw=False):
    """自适应 HDBSCAN 子聚类, 噪声点分配到最近簇。
    return_raw=True: 跳过噪声分配，返回原始 HDBSCAN 标签（含 -1 噪声点）
    """
    from sklearn.metrics.pairwise import euclidean_distances
    n = len(features)
    if n <= 1:
        return np.zeros(n, dtype=int)
    # 自适应参数: min_cluster_size = 0.3% 样本量, 下限 5
    min_cluster_size = max(5, int(n * 0.003))
    min_samples = max(3, min_cluster_size // 2)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='leaf'
    )
    labels = clusterer.fit_predict(features)
    n_noise = int((labels == -1).sum())
    n_found = len(set(labels)) - (1 if -1 in labels else 0)
    print(f'    [HDBSCAN] n={n}, min_cs={min_cluster_size}, min_s={min_samples}, '
          f'found={n_found} clusters, noise={n_noise}/{n} ({100*n_noise/n:.1f}%)')
    unique_labels = set(labels)
    unique_labels.discard(-1)
    if len(unique_labels) == 0:
        return np.zeros(n, dtype=int)
    if return_raw:
        return labels
    noise_mask = labels == -1
    if noise_mask.any() and len(unique_labels) > 0:
        label_list = sorted(unique_labels)
        centroids = np.array([features[labels == lbl].mean(axis=0) for lbl in label_list])
        dists = euclidean_distances(features[noise_mask], centroids)
        nearest = dists.argmin(axis=1)
        labels[noise_mask] = np.array(label_list)[nearest]
    # 后处理: 合并过分割子簇
    if not skip_merge:
        labels = merge_overclustered(labels, features)
    return labels


def two_stage_hdbscan(day_features, n_days, fused, skip_merge=False, return_raw=False):
    """时间分簇 + 每个时间簇内 HDBSCAN。
    return_raw=True: 保留噪声点 -1，不做噪声分配
    """
    n = len(day_features)
    temporal_labels = temporal_grouping(day_features, n_days)
    global_labels = np.full(n, -1, dtype=int)
    label_offset = 0
    for t_id in np.unique(temporal_labels):
        indices = np.where(temporal_labels == t_id)[0]
        if len(indices) == 0:
            continue
        sub_labels = sub_cluster_hdbscan(fused[indices], skip_merge=skip_merge, return_raw=return_raw)
        # 对于 return_raw 模式，-1 保持为 -1（不做 offset 偏移）
        if return_raw:
            noise = sub_labels == -1
            sub_labels[~noise] += label_offset
            if (~noise).any():
                label_offset += int(sub_labels[~noise].max()) + 1
        else:
            global_labels[indices] = sub_labels + label_offset
            label_offset += sub_labels.max() + 1 if len(sub_labels) > 0 else 0
            continue
        global_labels[indices] = sub_labels
    return global_labels


# ============================================================
#  三路融合 (无门控, 简单加权拼接)
# ============================================================

def fuse_three_way_simple(projected, anchor_emb, attr_norm,
                          alpha=ALPHA3, beta=BETA3, gamma=GAMMA3):
    """三路加权拼接: [α·projected_norm ; β·anchor_norm ; γ·attr_norm]"""
    proj_norm = normalize(projected, norm='l2')
    anc_norm = normalize(anchor_emb, norm='l2') if anchor_emb.shape[1] > 0 else anchor_emb
    return np.hstack([alpha * proj_norm, beta * anc_norm, gamma * attr_norm]).astype(np.float32)


ABLATION_FEATURES = {
    'dense': 'sbert',
    'anchor': 'anchor',
    'attr': 'attr',
}

ABLATION_COMBOS = [
    ('dense', 'anchor', 'attr'),
    ('dense', 'anchor'),
    ('dense', 'attr'),
    ('anchor', 'attr'),
    ('dense',),
    ('anchor',),
    ('attr',),
    tuple(),
]

MAIN_COMBO = ('dense', 'anchor', 'attr')
MAIN_METHOD_NAME = 'sbert_cluster+3way_merge'


def ablation_method_name(combo, merge_enabled):
    if combo:
        name = '+'.join(ABLATION_FEATURES[x] for x in combo)
    else:
        name = 'time_only'
    suffix = 'merge' if merge_enabled else 'no_merge'
    return f'ablation:{name}+{suffix}'


def build_ablation_feature(combo, dense_emb, anchor_emb, attr_emb, day_features=None):
    parts = []
    if 'dense' in combo:
        parts.append(normalize(dense_emb, norm='l2'))
    if 'anchor' in combo:
        parts.append(normalize(anchor_emb, norm='l2'))
    if 'attr' in combo:
        parts.append(normalize(attr_emb, norm='l2'))
    if not parts:
        if day_features is None:
            raise ValueError('day_features is required for empty ablation combo')
        return normalize(day_features.astype(np.float32), norm='l2')
    return np.hstack(parts).astype(np.float32)


def cluster_and_evaluate(features, day_features, n_days, labels_true, merge_enabled):
    if n_days > 1:
        pred = two_stage_hdbscan(day_features, n_days, features, skip_merge=True)
    else:
        pred = sub_cluster_hdbscan(features, skip_merge=True)
    if merge_enabled:
        pred = merge_overclustered(pred, features)
    return evaluate(labels_true, pred)


# ============================================================
#  Closed-set 评估
# ============================================================

def run_closed_set(dataset_name, closed_set_dir, columns, event_id_col,
                   time_col, text_col='text', user_col='user_id',
                   hashtags_col='hashtags', mentions_col='user_mentions',
                   entities_col='entities', result_file=None):
    log(f'\n{"="*60}', result_file)
    log(f'  Closed-set: {dataset_name}', result_file)
    log(f'{"="*60}', result_file)

    data_path = os.path.join(closed_set_dir, 'data.npy')
    df_np = np.load(data_path, allow_pickle=True)
    df = pd.DataFrame(data=df_np, columns=columns)

    with open(os.path.join(closed_set_dir, 'split_indices.pkl'), 'rb') as f:
        split = pickle.load(f)
    test_idx = split['test']
    train_idx = split['train']

    all_labels = df_np[:, event_id_col]
    labels_true = all_labels[test_idx]
    train_labels = all_labels[train_idx]
    n_classes = len(set(labels_true))

    test_df = df.iloc[test_idx].reset_index(drop=True)
    train_df = df.iloc[train_idx].reset_index(drop=True)
    log(f'测试集: {len(test_df)} 条, {n_classes} 个事件', result_file)

    # 时间特征
    day_features, n_days = extract_day_features(test_df[time_col])
    log(f'测试集覆盖 {n_days} 天 → 时间分组数={n_days}', result_file)

    # LLM 锚点提取
    cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchors_{ANCHOR_CACHE_TAG}.json')
    # 全量文本 (train + test)
    all_texts = np.array([preprocess_sentence(str(s)) for s in df[text_col].values])
    all_raw_texts = np.array([str(s) for s in df[text_col].values])
    ht_list = df[hashtags_col].values if hashtags_col in df.columns else None
    mt_list = df[mentions_col].values if mentions_col in df.columns else None

    _anchor_client = OpenAI(base_url=GPT4O_MINI_BASE_URL, api_key=GPT4O_MINI_API_KEY)
    log(f'  提取 LLM 锚点 (模型: {GPT4O_MINI_MODEL})...', result_file)
    all_anchors = extract_anchors_batch(all_texts, all_raw_texts, ht_list, mt_list,
                                         cache_path, result_file,
                                         llm_client=_anchor_client, llm_model=GPT4O_MINI_MODEL)
    train_anchors = [all_anchors[i] for i in train_idx]
    test_anchors = [all_anchors[i] for i in test_idx]

    # SBERT 编码锚点 → 稠密向量
    anchor_emb_cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchor_emb_{ANCHOR_CACHE_TAG}.pkl')
    log(f'  SBERT 编码锚点...', result_file)
    all_anchor_emb = encode_anchors_sbert(all_anchors, dataset_name, cache_path=anchor_emb_cache_path)
    train_anchor_emb = all_anchor_emb[train_idx]
    test_anchor_emb = all_anchor_emb[test_idx]
    anchor_dim = train_anchor_emb.shape[1]
    log(f'  锚点向量维度: {anchor_dim}', result_file)

    # 属性特征 (train + test)
    train_attr = build_attribute_matrix(train_df, user_col, hashtags_col, entities_col)
    test_attr = build_attribute_matrix(test_df, user_col, hashtags_col, entities_col)
    attr_dim = test_attr.shape[1]
    log(f'  属性特征维度: {attr_dim}', result_file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    embedding_types = ['SBERT']
    results = []

    for emb_type in embedding_types:
        emb_path = os.path.join(closed_set_dir, f'{emb_type}_embeddings.pkl')
        if not os.path.exists(emb_path):
            log(f'[{emb_type}] 未找到, 跳过.', result_file)
            continue
        all_emb = load_embeddings(emb_path)
        test_emb = all_emb[test_idx]
        train_emb = all_emb[train_idx]
        emb_norm = normalize(test_emb, norm='l2')
        train_emb_norm = normalize(train_emb, norm='l2')

        # ---- 主方案: SBERT + 锚点 + 属性三路门控融合 + merge ----
        _sbert_tag = DATASET_SBERT_MODEL.get(dataset_name, 'all-MiniLM-L6-v2').replace('/', '_').replace('-', '_')
        _gated_cache = os.path.join(CACHE_DIR, f'{dataset_name}_gated_{emb_type}_{_sbert_tag}_{ANCHOR_CACHE_TAG}_closed.pt')
        gated_model_raw = GatedThreeWayFusion(test_emb.shape[1], anchor_dim, attr_dim, output_dim=GATED_OUTPUT_DIM)
        if os.path.exists(_gated_cache):
            log(f'  加载门控模型缓存: {os.path.basename(_gated_cache)}', result_file)
            gated_model_raw.load_state_dict(torch.load(_gated_cache, map_location='cpu'))
            gated_model_raw = gated_model_raw.to(device)
            gated_model_raw.eval()
        else:
            log(f'  训练三路门控融合模块...', result_file)
            gated_model_raw = train_gated_fusion(gated_model_raw, train_emb_norm, train_anchor_emb,
                                                   train_attr, train_labels, device=device)
            os.makedirs(CACHE_DIR, exist_ok=True)
            torch.save(gated_model_raw.state_dict(), _gated_cache)
            log(f'  门控模型已缓存: {os.path.basename(_gated_cache)}', result_file)
        main_features = apply_gated_fusion(gated_model_raw, emb_norm, test_anchor_emb,
                                           test_attr, device)
        nmi_main, ami_main, ari_main = cluster_and_evaluate(
            main_features, day_features, n_days, labels_true, merge_enabled=True
        )
        log(f'  {MAIN_METHOD_NAME}:        NMI:{nmi_main:.4f}  AMI:{ami_main:.4f}  ARI:{ari_main:.4f}', result_file)
        results.append((f'{emb_type}({MAIN_METHOD_NAME})', nmi_main, ami_main, ari_main))

        # no_temporal: 不做时间分组，直接全局 HDBSCAN
        nmi_nt, ami_nt, ari_nt = cluster_and_evaluate(
            main_features, day_features, 1, labels_true, merge_enabled=True
        )
        log(f'  {MAIN_METHOD_NAME} (no_temporal): NMI:{nmi_nt:.4f}  AMI:{ami_nt:.4f}  ARI:{ari_nt:.4f}', result_file)
        results.append((f'{emb_type}({MAIN_METHOD_NAME}+no_temporal)', nmi_nt, ami_nt, ari_nt))

        log(f'  运行三路特征完整消融...', result_file)
        for combo in ABLATION_COMBOS:
            features = build_ablation_feature(combo, emb_norm, test_anchor_emb, test_attr, day_features)
            for merge_enabled in (True, False):
                method_name = ablation_method_name(combo, merge_enabled)
                nmi, ami, ari = cluster_and_evaluate(
                    features, day_features, n_days, labels_true, merge_enabled
                )
                log(f'  {method_name:<32} NMI:{nmi:.4f}  AMI:{ami:.4f}  ARI:{ari:.4f}', result_file)
                results.append((f'{emb_type}({method_name})', nmi, ami, ari))

        # no_temporal sbert+merge
        sbert_nt_features = build_ablation_feature(('dense',), emb_norm, test_anchor_emb, test_attr)
        nmi_st, ami_st, ari_st = cluster_and_evaluate(
            sbert_nt_features, day_features, 1, labels_true, merge_enabled=True
        )
        log(f'  ablation:sbert+merge (no_temporal): NMI:{nmi_st:.4f}  AMI:{ami_st:.4f}  ARI:{ari_st:.4f}', result_file)
        results.append((f'{emb_type}(ablation:sbert+merge+no_temporal)', nmi_st, ami_st, ari_st))

    if results:
        log(f'\n{"="*60}', result_file)
        log(f'  {dataset_name} Closed-set 汇总', result_file)
        log(f'{"="*60}', result_file)
        log(f'{"方法":<36} {"NMI":>8} {"AMI":>8} {"ARI":>8}', result_file)
        log('-' * 64, result_file)
        for name, nmi, ami, ari in results:
            log(f'{name:<36} {nmi:>8.4f} {ami:>8.4f} {ari:>8.4f}', result_file)


# ============================================================
#  Open-set 评估
# ============================================================

def run_open_set(dataset_name, open_set_dir, columns, event_id_col,
                 time_col, text_col, hashtags_col, mentions_col,
                 user_col, entities_col, num_blocks, result_file=None):
    log(f'\n{"="*60}', result_file)
    log(f'  Open-set: {dataset_name} (M1~M{num_blocks})', result_file)
    log(f'{"="*60}', result_file)

    cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchors_{ANCHOR_CACHE_TAG}.json')
    anchor_emb_cache_path = os.path.join(CACHE_DIR, f'{dataset_name}_anchor_emb_{ANCHOR_CACHE_TAG}.pkl')
    _anchor_client = OpenAI(base_url=GPT4O_MINI_BASE_URL, api_key=GPT4O_MINI_API_KEY)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    embedding_types = ['SBERT']
    method_names = [MAIN_METHOD_NAME, f'{MAIN_METHOD_NAME}+no_temporal']
    for combo in ABLATION_COMBOS:
        for merge_enabled in (True, False):
            method_names.append(ablation_method_name(combo, merge_enabled))
    method_names.append('ablation:sbert+merge+no_temporal')
    all_results = {}
    for e in embedding_types:
        for m in method_names:
            all_results[f'{e}({m})'] = []

    # Block 0: 训练三路门控融合模块
    gated_models = {}

    block0_dir = os.path.join(open_set_dir, '0')
    block0_npy = os.path.join(block0_dir, '0.npy')
    if os.path.exists(block0_npy):
        block0_np = np.load(block0_npy, allow_pickle=True)
        block0_df = pd.DataFrame(data=block0_np, columns=columns)
        block0_labels = block0_np[:, event_id_col]

        b0_texts = np.array([preprocess_sentence(str(s)) for s in block0_df[text_col].values])
        b0_raw = np.array([str(s) for s in block0_df[text_col].values])
        b0_ht = block0_df[hashtags_col].values if hashtags_col in block0_df.columns else None
        b0_mt = block0_df[mentions_col].values if mentions_col in block0_df.columns else None
        b0_anchors = extract_anchors_batch(b0_texts, b0_raw, b0_ht, b0_mt, cache_path, result_file,
                                              llm_client=_anchor_client, llm_model=GPT4O_MINI_MODEL)
        b0_anchor_emb = encode_anchors_sbert(b0_anchors, dataset_name, cache_path=anchor_emb_cache_path)
        b0_anchor_dim = b0_anchor_emb.shape[1]

        b0_attr = build_attribute_matrix(block0_df, user_col, hashtags_col, entities_col)
        b0_attr_dim = b0_attr.shape[1]

        for emb_type in embedding_types:
            emb_path = os.path.join(block0_dir, f'{emb_type}_embeddings.pkl')
            if not os.path.exists(emb_path):
                continue
            block0_emb = load_embeddings(emb_path)
            emb0_norm = normalize(block0_emb, norm='l2')

            _sbert_tag = DATASET_SBERT_MODEL.get(dataset_name, 'all-MiniLM-L6-v2').replace('/', '_').replace('-', '_')
            _gated_cache = os.path.join(CACHE_DIR, f'{dataset_name}_gated_{emb_type}_{_sbert_tag}_{ANCHOR_CACHE_TAG}_openblock0.pt')
            gm_3way = GatedThreeWayFusion(block0_emb.shape[1], b0_anchor_dim, b0_attr_dim, output_dim=GATED_OUTPUT_DIM)
            if os.path.exists(_gated_cache):
                log(f'  Block 0: 加载门控模型缓存: {os.path.basename(_gated_cache)}', result_file)
                gm_3way.load_state_dict(torch.load(_gated_cache, map_location='cpu'))
                gm_3way = gm_3way.to(device)
                gm_3way.eval()
            else:
                log(f'  Block 0: 训练三路门控融合 ({len(block0_labels)} samples)...', result_file)
                gm_3way = train_gated_fusion(gm_3way, emb0_norm, b0_anchor_emb,
                                              b0_attr, block0_labels, device=device)
                os.makedirs(CACHE_DIR, exist_ok=True)
                torch.save(gm_3way.state_dict(), _gated_cache)
                log(f'  Block 0: 门控模型已缓存: {os.path.basename(_gated_cache)}', result_file)
            gated_models[emb_type] = gm_3way
            log(f'  Block 0: 训练三路门控融合完成', result_file)

    for block in range(1, num_blocks + 1):
        block_dir = os.path.join(open_set_dir, str(block))
        block_npy = os.path.join(block_dir, f'{block}.npy')
        if not os.path.exists(block_npy):
            continue

        df_np = np.load(block_npy, allow_pickle=True)
        df = pd.DataFrame(data=df_np, columns=columns)
        labels_true = df_np[:, event_id_col]
        n_events = len(set(labels_true))
        n_samples = len(df)

        if n_samples < 2 or n_events < 2:
            continue

        # 时间特征
        day_features, n_days_block = extract_day_features(df[time_col])

        # 锚点
        texts = np.array([preprocess_sentence(str(s)) for s in df[text_col].values])
        raw_texts = np.array([str(s) for s in df[text_col].values])
        ht_list = df[hashtags_col].values if hashtags_col in df.columns else None
        mt_list = df[mentions_col].values if mentions_col in df.columns else None
        anchors = extract_anchors_batch(texts, raw_texts, ht_list, mt_list, cache_path, result_file,
                                          llm_client=_anchor_client, llm_model=GPT4O_MINI_MODEL)
        anchor_emb = encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache_path)

        # 属性特征
        attr_norm = build_attribute_matrix(df, user_col, hashtags_col, entities_col)

        for emb_type in embedding_types:
            emb_path = os.path.join(block_dir, f'{emb_type}_embeddings.pkl')
            if not os.path.exists(emb_path):
                continue
            emb = load_embeddings(emb_path)
            emb_norm = normalize(emb, norm='l2')

            # ---- 主方案: SBERT + 锚点 + 属性三路门控融合 + merge ----
            if emb_type in gated_models:
                main_features = apply_gated_fusion(gated_models[emb_type], emb_norm, anchor_emb,
                                                   attr_norm, device)
                nmi_main, ami_main, ari_main = cluster_and_evaluate(
                    main_features, day_features, n_days_block, labels_true, merge_enabled=True
                )
                all_results[f'{emb_type}({MAIN_METHOD_NAME})'].append((block, nmi_main, ami_main, ari_main))

                nmi_nt, ami_nt, ari_nt = cluster_and_evaluate(
                    main_features, day_features, 1, labels_true, merge_enabled=True
                )
                all_results[f'{emb_type}({MAIN_METHOD_NAME}+no_temporal)'].append((block, nmi_nt, ami_nt, ari_nt))

            for combo in ABLATION_COMBOS:
                features = build_ablation_feature(combo, emb_norm, anchor_emb, attr_norm, day_features)
                for merge_enabled in (True, False):
                    method_name = ablation_method_name(combo, merge_enabled)
                    nmi, ami, ari = cluster_and_evaluate(
                        features, day_features, n_days_block, labels_true, merge_enabled
                    )
                    all_results[f'{emb_type}({method_name})'].append((block, nmi, ami, ari))

            # no_temporal sbert+merge
            sbert_nt_feats = build_ablation_feature(('dense',), emb_norm, anchor_emb, attr_norm)
            nmi_st, ami_st, ari_st = cluster_and_evaluate(
                sbert_nt_feats, day_features, 1, labels_true, merge_enabled=True
            )
            all_results[f'{emb_type}(ablation:sbert+merge+no_temporal)'].append((block, nmi_st, ami_st, ari_st))

        # 每个 block 即时输出
        log(f'\n  Block M{block} ({n_samples} samples, {n_events} events, {n_days_block} days):', result_file)
        log(f'  {"方法":<36} {"NMI":>8} {"AMI":>8} {"ARI":>8}', result_file)
        log(f'  {"-"*62}', result_file)
        for method_key, method_list in all_results.items():
            for entry in method_list:
                if entry[0] == block:
                    log(f'  {method_key:<36} {entry[1]:>8.4f} {entry[2]:>8.4f} {entry[3]:>8.4f}', result_file)
                    break

    # 逐 block 详情
    method_order = []
    for e in embedding_types:
        method_order += [f'{e}({m})' for m in method_names]
    for method in method_order:
        block_results = all_results.get(method, [])
        if not block_results:
            continue
        block_results.sort(key=lambda x: x[0])
        log(f'\n--- {dataset_name} Open-set {method} ---', result_file)
        log(f'{"Block":<8} {"NMI":>8} {"AMI":>8} {"ARI":>8}', result_file)
        log('-' * 36, result_file)
        for blk, nmi, ami, ari in block_results:
            log(f'M{blk:<7} {nmi:>8.4f} {ami:>8.4f} {ari:>8.4f}', result_file)
        avg = [np.mean([r[i] for r in block_results]) for i in (1, 2, 3)]
        log(f'{"Avg":<8} {avg[0]:>8.4f} {avg[1]:>8.4f} {avg[2]:>8.4f}', result_file)

    # 汇总
    log(f'\n{"="*60}', result_file)
    log(f'  {dataset_name} Open-set 平均汇总', result_file)
    log(f'{"="*60}', result_file)
    log(f'{"方法":<36} {"NMI":>8} {"AMI":>8} {"ARI":>8}', result_file)
    log('-' * 64, result_file)
    for method in method_order:
        r = all_results.get(method, [])
        if not r:
            continue
        avg = [np.mean([x[i] for x in r]) for i in (1, 2, 3)]
        log(f'{method:<36} {avg[0]:>8.4f} {avg[1]:>8.4f} {avg[2]:>8.4f}', result_file)


# ============================================================
#  主入口
# ============================================================

if __name__ == '__main__':
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'SSA_results.txt')
    result_file = open(result_path, 'w')

    # ============ Event2012 ============
    columns_2012 = [
        "event_id", "tweet_id", "text", "user_id", "created_at", "user_loc",
        "place_type", "place_full_name", "place_country_code", "hashtags",
        "user_mentions", "image_urls", "entities", "words", "filtered_words",
        "sampled_words"
    ]
    open_columns_2012 = [
        "original_index", "event_id", "tweet_id", "text", "user_id", "created_at",
        "user_loc", "place_type", "place_full_name", "place_country_code", "hashtags",
        "user_mentions", "image_urls", "entities", "words", "filtered_words",
        "sampled_words", "date"
    ]

    # ============ Event2018 ============
    columns_2018 = [
        "tweet_id", "user_name", "text", "time", "event_id", "user_mentions",
        "hashtags", "urls", "words", "created_at", "filtered_words", "entities",
        "sampled_words"
    ]
    open_columns_2018 = [
        "original_index", "tweet_id", "user_name", "text", "time", "event_id",
        "user_mentions", "hashtags", "urls", "words", "created_at", "filtered_words",
        "entities", "sampled_words", "date"
    ]

    run_closed_set(
        dataset_name='Event2018',
        closed_set_dir='../../data/Event2018/closed_set',
        columns=columns_2018,
        event_id_col=4,
        time_col='created_at',
        text_col='text',
        user_col='user_name',
        hashtags_col='hashtags',
        mentions_col='user_mentions',
        entities_col='entities',
        result_file=result_file
    )
    run_open_set(
        dataset_name='Event2012',
        open_set_dir='../../data/Event2012/open_set',
        columns=open_columns_2012,
        event_id_col=1,
        time_col='created_at',
        text_col='text',
        hashtags_col='hashtags',
        mentions_col='user_mentions',
        user_col='user_id',
        entities_col='entities',
        num_blocks=21,
        result_file=result_file
    )
    run_closed_set(
        dataset_name='Event2012',
        closed_set_dir='../../data/Event2012/closed_set',
        columns=columns_2012,
        event_id_col=0,
        time_col='created_at',
        text_col='text',
        user_col='user_id',
        hashtags_col='hashtags',
        mentions_col='user_mentions',
        entities_col='entities',
        result_file=result_file
    )
    run_open_set(
        dataset_name='Event2018',
        open_set_dir='../../data/Event2018/open_set',
        columns=open_columns_2018,
        event_id_col=5,
        time_col='created_at',
        text_col='text',
        hashtags_col='hashtags',
        mentions_col='user_mentions',
        user_col='user_name',
        entities_col='entities',
        num_blocks=16,
        result_file=result_file
    )

    result_file.close()
    print(f'\n结果已保存至 {result_path}')
