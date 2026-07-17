"""Joint multi-metric experiment for the RSAM rebuttal.

One run reuses every loaded block and semantic-anchor cache to answer several
reviewer concerns together:

* supervision dependence: cold-start and 10/25/50/100% label budgets;
* Event Memory contribution: Full vs. no-memory under the same representation;
* robustness: multiple seeds, mean/std, and paired bootstrap intervals;
* cached-pipeline efficiency: training, fusion, clustering, and merge time;
* automatic anchor diagnostics: coverage, count, duplication, and grounding;
* prototype-constraint diagnostics: blocked merges and same-majority errors.

The script does not rerun paper baselines. Their values are parsed from
paper/manuscript.tex and attached to the output for comparison.

Not covered by this joint experiment: missing-baseline reproduction, threshold
sweeps, uncached LLM API latency/cost, human anchor evaluation, field-level
anchor ablations, and online alert/delay metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import numpy as np
import torch
try:
    from openai import OpenAI
except Exception:  # Optional when all LLM outputs are already cached.
    OpenAI = None
from sklearn.preprocessing import normalize

import main as ssa
import compare_residual_sa_incremental as rsam
from compare_coldstart_residual_sa import (
    DATASET_CONFIG,
    _cache_has_all_anchors,
    apply_fusion,
    parse_manuscript_open_set_table,
    parse_seed_list,
    set_seed,
    train_unsupervised_residual_sa,
)
from compare_main_incremental import (
    ResidualGatedFusion,
    load_block,
    train_residual_gated_ce,
)


VARIANT_SBERT = "SBERT semantic-vector merge"
VARIANT_COLD = "Cold-start unsupervised Residual-SA"
VARIANT_NO_MEMORY = "Supervised Residual-SA, no memory"
VARIANT_FULL = "Full RSAM"
METRICS = ("NMI", "AMI", "ARI")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_call(device: torch.device, function, *args, **kwargs):
    sync_device(device)
    start = time.perf_counter()
    value = function(*args, **kwargs)
    sync_device(device)
    return value, time.perf_counter() - start


def parse_fractions(value: str) -> List[float]:
    fractions = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        number = float(item)
        if number > 1:
            number /= 100.0
        if not 0 < number <= 1:
            raise argparse.ArgumentTypeError("label budgets must be in (0,1] or percentages in (0,100]")
        fractions.append(number)
    if not fractions:
        raise argparse.ArgumentTypeError("at least one positive label budget is required")
    return sorted(set(fractions))


def budget_name(fraction: float) -> str:
    return f"{100 * fraction:g}%"


def stratified_subsample(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction >= 1.0:
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    labels = np.asarray(labels)
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        count = max(1, int(round(len(indices) * fraction)))
        count = min(count, len(indices))
        selected.extend(rng.choice(indices, size=count, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def train_supervised_model(
    model: Optional[ResidualGatedFusion],
    dense: np.ndarray,
    anchor: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int,
) -> ResidualGatedFusion:
    zeros = np.zeros((len(dense), 0), dtype=np.float32)
    if model is None or model.dense_dim != dense.shape[1] or model.anchor_dim != anchor.shape[1]:
        model = ResidualGatedFusion(dense.shape[1], anchor.shape[1], 0)
    return train_residual_gated_ce(
        model,
        dense,
        anchor,
        zeros,
        labels,
        device=device,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
    )


def apply_supervised_model(
    model: ResidualGatedFusion,
    dense: np.ndarray,
    anchor: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    return apply_fusion(model, dense, anchor, device, batch_size)


def normalize_source_text(value: str) -> str:
    value = value.lower().replace("_", " ").replace("-", " ")
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))


def anchor_statistics(df, anchors: Sequence[Sequence[str]], cfg: Dict) -> Dict[str, float]:
    counts = np.asarray([len(items) for items in anchors], dtype=np.float64)
    nonempty = counts > 0
    duplicate_total = 0
    anchor_total = 0
    grounded_total = 0
    unique_anchors = set()

    for row_index, items in enumerate(anchors):
        row = df.iloc[row_index]
        source_parts = [str(row[cfg["text_col"]])]
        for column in (cfg["hashtags_col"], cfg["mentions_col"], cfg["entities_col"]):
            if column in df.columns:
                source_parts.append(str(row[column]))
        source = normalize_source_text(" ".join(source_parts))
        source_tokens = set(source.split())
        normalized_items = [normalize_source_text(str(item)) for item in items if str(item).strip()]
        duplicate_total += len(normalized_items) - len(set(normalized_items))
        for item in normalized_items:
            anchor_total += 1
            unique_anchors.add(item)
            tokens = [token for token in item.split() if token]
            if item and (item in source or (tokens and all(token in source_tokens for token in tokens))):
                grounded_total += 1

    return {
        "messages": int(len(anchors)),
        "anchor_total": int(anchor_total),
        "nonempty_messages": int(nonempty.sum()),
        "empty_messages": int((~nonempty).sum()),
        "coverage": float(nonempty.mean()) if len(counts) else 0.0,
        "mean_anchors": float(counts.mean()) if len(counts) else 0.0,
        "median_anchors": float(np.median(counts)) if len(counts) else 0.0,
        "p95_anchors": float(np.percentile(counts, 95)) if len(counts) else 0.0,
        "duplicate_rate": float(duplicate_total / max(anchor_total, 1)),
        "lexical_grounding_rate": float(grounded_total / max(anchor_total, 1)),
        "unique_anchor_ratio": float(len(unique_anchors) / max(anchor_total, 1)),
    }


def merge_anchor_stats(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    messages = sum(row["messages"] for row in rows)
    anchor_total = sum(row["anchor_total"] for row in rows)
    nonempty = sum(row["nonempty_messages"] for row in rows)
    empty = sum(row["empty_messages"] for row in rows)
    return {
        "messages": int(messages),
        "anchor_total": int(anchor_total),
        "coverage": float(nonempty / max(messages, 1)),
        "empty_rate": float(empty / max(messages, 1)),
        "mean_anchors": float(anchor_total / max(messages, 1)),
        "mean_block_median_anchors": float(np.mean([row["median_anchors"] for row in rows])),
        "mean_block_p95_anchors": float(np.mean([row["p95_anchors"] for row in rows])),
        "duplicate_rate": float(np.average(
            [row["duplicate_rate"] for row in rows],
            weights=[max(row["anchor_total"], 1) for row in rows],
        )),
        "lexical_grounding_rate": float(np.average(
            [row["lexical_grounding_rate"] for row in rows],
            weights=[max(row["anchor_total"], 1) for row in rows],
        )),
        "mean_block_unique_anchor_ratio": float(np.mean([row["unique_anchor_ratio"] for row in rows])),
    }


def load_dataset_blocks(dataset_name: str, args, result_file) -> Tuple[Dict[int, Dict], List[Dict]]:
    cfg = DATASET_CONFIG[dataset_name]
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    open_dir = os.path.join(project_root, "data", dataset_name, "open_set")
    cache_path = os.path.join(ssa.CACHE_DIR, f"{dataset_name}_anchors_{rsam.ANCHOR_LLM_TAG}.json")
    anchor_emb_cache = os.path.join(ssa.CACHE_DIR, f"{dataset_name}_anchor_emb_{rsam.ANCHOR_LLM_TAG}.pkl")
    client = (
        OpenAI(base_url=rsam.LLAMA3_BASE_URL, api_key=rsam.LLAMA3_API_KEY)
        if OpenAI is not None else None
    )
    max_block = min(cfg["num_blocks"], args.max_blocks or cfg["num_blocks"])
    blocks: Dict[int, Dict] = {}
    anchor_rows = []

    for block in range(0, max_block + 1):
        item = load_block(open_dir, block, cfg["columns"])
        if item is None:
            continue
        arr, df, dense = item
        if not args.allow_api:
            complete, missing = _cache_has_all_anchors(
                df, cfg["text_col"], cfg["hashtags_col"], cfg["mentions_col"], cache_path
            )
            if not complete:
                raise RuntimeError(
                    f"{dataset_name} M{block} misses {missing} anchor-cache entries; use --allow-api"
                )

        start = time.perf_counter()
        raw_texts = np.asarray([str(value) for value in df[cfg["text_col"]].values])
        processed = np.asarray([ssa.preprocess_sentence(str(value)) for value in raw_texts])
        hashtags = df[cfg["hashtags_col"]].values if cfg["hashtags_col"] in df.columns else None
        mentions = df[cfg["mentions_col"]].values if cfg["mentions_col"] in df.columns else None
        anchors = ssa.extract_anchors_batch(
            processed,
            raw_texts,
            hashtags,
            mentions,
            cache_path,
            result_file,
            llm_client=client,
            llm_model=rsam.LLAMA3_MODEL,
        )
        anchor = ssa.encode_anchors_sbert(anchors, dataset_name, cache_path=anchor_emb_cache)
        anchor_seconds = time.perf_counter() - start
        labels = np.asarray(arr[:, cfg["event_id_col"]])
        day_features, n_days = ssa.extract_day_features(df[cfg["time_col"]])
        blocks[block] = {
            "df": df,
            "dense": np.asarray(dense, dtype=np.float32),
            "anchor": np.asarray(anchor, dtype=np.float32),
            "anchors": anchors,
            "labels": labels,
            "day_features": day_features,
            "n_days": n_days,
            "anchor_cache_seconds": anchor_seconds,
        }
        if block > 0:
            stats = anchor_statistics(df, anchors, cfg)
            stats["block"] = block
            stats["cache_seconds"] = anchor_seconds
            anchor_rows.append(stats)
    return blocks, anchor_rows


def metric_dict(values: Tuple[float, float, float]) -> Dict[str, float]:
    return {metric: float(value) for metric, value in zip(METRICS, values)}


def merge_and_evaluate(base_pred: np.ndarray, merge_features: np.ndarray,
                       labels: np.ndarray) -> Tuple[float, float, float]:
    """Reuse fixed SBERT-HDBSCAN candidates and vary only the merge space."""
    prediction = ssa.merge_overclustered(base_pred.copy(), merge_features)
    return ssa.evaluate(labels, prediction)


def append_record(records: List[Dict], dataset: str, block: int, seed: int,
                  variant: str, budget: str, scores, **extra) -> None:
    row = {
        "dataset": dataset,
        "block": block,
        "seed": seed,
        "variant": variant,
        "label_budget": budget,
        **metric_dict(scores),
        **extra,
    }
    records.append(row)


def aggregate_variant(records: Sequence[Dict], variant: str, budget: str) -> Dict:
    selected = [row for row in records if row["variant"] == variant and row["label_budget"] == budget]
    if not selected:
        return {}
    seeds = sorted(set(row["seed"] for row in selected))
    seed_means = []
    for seed in seeds:
        seed_rows = [row for row in selected if row["seed"] == seed]
        seed_means.append([np.mean([row[m] for row in seed_rows]) for m in METRICS])
    array = np.asarray(seed_means, dtype=np.float64)
    return {
        "variant": variant,
        "label_budget": budget,
        "n_seeds": len(seeds),
        "n_records": len(selected),
        "mean": {m: float(array[:, i].mean()) for i, m in enumerate(METRICS)},
        "std": {m: float(array[:, i].std()) for i, m in enumerate(METRICS)},
        "mean_train_seconds_per_block": float(np.mean([row.get("train_seconds", 0.0) for row in selected])),
        "mean_inference_seconds_per_block": float(np.mean([row.get("inference_seconds", 0.0) for row in selected])),
        "mean_cluster_seconds_per_block": float(np.mean([row.get("cluster_seconds", 0.0) for row in selected])),
        "mean_labeled_messages": float(np.mean([row.get("n_labeled", 0) for row in selected])),
    }


def paired_bootstrap(records: Sequence[Dict], left: Tuple[str, str], right: Tuple[str, str],
                     iterations: int, seed: int = 2026) -> Dict:
    def indexed(variant_budget):
        variant, budget = variant_budget
        return {
            (row["block"], row["seed"]): row
            for row in records
            if row["variant"] == variant and row["label_budget"] == budget
        }

    left_rows, right_rows = indexed(left), indexed(right)
    keys = sorted(set(left_rows) & set(right_rows))
    if not keys:
        return {}
    rng = np.random.default_rng(seed)
    output = {}
    for metric in METRICS:
        differences = np.asarray([left_rows[key][metric] - right_rows[key][metric] for key in keys])
        samples = rng.choice(differences, size=(iterations, len(differences)), replace=True).mean(axis=1)
        output[metric] = {
            "mean_difference": float(differences.mean()),
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)),
            "n_pairs": len(differences),
        }
    return output


def run_dataset(dataset_name: str, args, result_file) -> Dict:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    blocks, anchor_rows = load_dataset_blocks(dataset_name, args, result_file)
    eval_blocks = sorted(block for block in blocks if block > 0)
    records: List[Dict] = []
    diagnostics: List[Dict] = []
    supervised_models: Dict[Tuple[int, float], Optional[ResidualGatedFusion]] = {
        (seed, fraction): None for seed in args.seeds for fraction in args.label_budgets
    }

    for block in eval_blocks:
        current = blocks[block]
        dense = current["dense"]
        anchor = current["anchor"]
        labels = current["labels"]
        day_features = current["day_features"]
        n_days = current["n_days"]

        base_start = time.perf_counter()
        if n_days > 1:
            base_pred = ssa.two_stage_hdbscan(day_features, n_days, dense, skip_merge=True)
        else:
            base_pred = ssa.sub_cluster_hdbscan(dense, skip_merge=True)
        base_cluster_seconds = time.perf_counter() - base_start
        (sbert_scores, sbert_merge_seconds) = timed_call(
            device, merge_and_evaluate, base_pred, dense, labels
        )
        sbert_seconds = base_cluster_seconds + sbert_merge_seconds
        for seed in args.seeds:
            append_record(
                records, dataset_name, block, seed, VARIANT_SBERT, "0%", sbert_scores,
                train_seconds=0.0, inference_seconds=0.0,
                cluster_seconds=sbert_seconds, n_labeled=0,
            )

        raw_start = time.perf_counter()
        if n_days > 1:
            raw_pred = ssa.two_stage_hdbscan(day_features, n_days, dense, skip_merge=True, return_raw=True)
        else:
            raw_pred = ssa.sub_cluster_hdbscan(dense, skip_merge=True, return_raw=True)
        raw_cluster_seconds = time.perf_counter() - raw_start

        history_ids = [candidate for candidate in range(max(0, block - args.window), block) if candidate in blocks]
        history_dense = np.vstack([blocks[index]["dense"] for index in history_ids]).astype(np.float32)
        history_anchor = np.vstack([blocks[index]["anchor"] for index in history_ids]).astype(np.float32)
        history_labels = np.concatenate([blocks[index]["labels"] for index in history_ids])

        for seed in args.seeds:
            set_seed(seed)
            (cold_training, cold_train_seconds) = timed_call(
                device,
                train_unsupervised_residual_sa,
                dense,
                anchor,
                device,
                args.cold_epochs,
                args.batch_size,
                args.lr,
                args.temperature,
                args.geometry_weight,
                args.consistency_weight,
                args.noise_std,
                args.anchor_dropout,
            )
            cold_model, cold_losses = cold_training
            cold_features, cold_inference_seconds = timed_call(
                device, apply_fusion, cold_model, dense, anchor, device, args.inference_batch_size
            )
            cold_scores, cold_merge_seconds = timed_call(
                device, merge_and_evaluate, base_pred, cold_features, labels
            )
            cold_cluster_seconds = base_cluster_seconds + cold_merge_seconds
            append_record(
                records, dataset_name, block, seed, VARIANT_COLD, "0%", cold_scores,
                train_seconds=cold_train_seconds,
                inference_seconds=cold_inference_seconds,
                cluster_seconds=cold_cluster_seconds,
                n_labeled=0,
                final_loss=float(cold_losses[-1]),
            )

            for fraction in args.label_budgets:
                sample_seed = seed * 100000 + block * 1000 + int(round(fraction * 100))
                sample_indices = stratified_subsample(history_labels, fraction, sample_seed)
                sampled_dense = history_dense[sample_indices]
                sampled_anchor = history_anchor[sample_indices]
                sampled_labels = history_labels[sample_indices]
                key = (seed, fraction)
                (model, train_seconds) = timed_call(
                    device,
                    train_supervised_model,
                    supervised_models[key],
                    sampled_dense,
                    sampled_anchor,
                    sampled_labels,
                    device,
                    args.supervised_epochs,
                    args.lr,
                    args.batch_size,
                )
                supervised_models[key] = model
                residual_features, inference_seconds = timed_call(
                    device,
                    apply_supervised_model,
                    model,
                    dense,
                    anchor,
                    device,
                    args.inference_batch_size,
                )

                no_memory_scores, no_memory_merge_seconds = timed_call(
                    device, merge_and_evaluate, base_pred, residual_features, labels
                )
                no_memory_seconds = base_cluster_seconds + no_memory_merge_seconds
                budget = budget_name(fraction)
                append_record(
                    records, dataset_name, block, seed, VARIANT_NO_MEMORY, budget,
                    no_memory_scores,
                    train_seconds=train_seconds,
                    inference_seconds=inference_seconds,
                    cluster_seconds=no_memory_seconds,
                    n_labeled=len(sample_indices),
                    available_history_labels=len(history_labels),
                )

                proto_lib = rsam.EventPrototypeLibrary(window=args.window)
                proto_lib.update(normalize(sampled_dense, norm="l2"), sampled_labels, block - 1)
                (full_output, full_seconds) = timed_call(
                    device,
                    rsam.proto_assisted_merge,
                    raw_pred,
                    dense,
                    residual_features,
                    proto_lib,
                    rsam.PROTO_TAU,
                    rsam.TAU_NOISE,
                    rsam.STD_TAU,
                    False,
                    None,
                    False,
                    labels,
                    True,
                )
                full_pred, diag = full_output
                full_scores = ssa.evaluate(labels, full_pred)
                append_record(
                    records, dataset_name, block, seed, VARIANT_FULL, budget,
                    full_scores,
                    train_seconds=train_seconds,
                    inference_seconds=inference_seconds,
                    cluster_seconds=raw_cluster_seconds + full_seconds,
                    n_labeled=len(sample_indices),
                    available_history_labels=len(history_labels),
                )
                diagnostics.append({
                    "dataset": dataset_name,
                    "block": block,
                    "seed": seed,
                    "label_budget": budget,
                    **diag,
                })

        print(f"{dataset_name} M{block} completed", flush=True)

    aggregates = {}
    for variant, budgets in (
        (VARIANT_SBERT, ["0%"]),
        (VARIANT_COLD, ["0%"]),
        (VARIANT_NO_MEMORY, [budget_name(f) for f in args.label_budgets]),
        (VARIANT_FULL, [budget_name(f) for f in args.label_budgets]),
    ):
        for budget in budgets:
            result = aggregate_variant(records, variant, budget)
            if result:
                aggregates[f"{variant} | {budget}"] = result

    full_budget = budget_name(max(args.label_budgets))
    diag_selected = [row for row in diagnostics if row["label_budget"] == full_budget]
    blocked = sum(row["stage_b_blocked"] for row in diag_selected)
    blocked_same = sum(row["stage_b_blocked_same_majority"] for row in diag_selected)
    stage_b_candidates = sum(row["stage_b_candidates"] for row in diag_selected)
    proto_diagnostics = {
        "label_budget": full_budget,
        "stage_b_candidates": int(stage_b_candidates),
        "stage_b_blocked": int(blocked),
        "stage_b_blocked_same_majority": int(blocked_same),
        "stage_b_blocked_different_majority": int(sum(
            row["stage_b_blocked_different_majority"] for row in diag_selected
        )),
        "blocked_same_majority_rate": float(blocked_same / max(blocked, 1)),
        "blocked_candidate_rate": float(blocked / max(stage_b_candidates, 1)),
        "same_majority_candidate_rate": float(blocked_same / max(stage_b_candidates, 1)),
        "noise_total": int(sum(row["noise_total"] for row in diag_selected)),
        "noise_proto_rescued": int(sum(row["noise_proto_rescued"] for row in diag_selected)),
        "proto_matched_clusters": int(sum(row["proto_matched_clusters"] for row in diag_selected)),
        "proto_unmatched_clusters": int(sum(row["proto_unmatched_clusters"] for row in diag_selected)),
    }

    return {
        "dataset": dataset_name,
        "records": records,
        "aggregates": aggregates,
        "anchor_quality": merge_anchor_stats(anchor_rows),
        "anchor_blocks": anchor_rows,
        "prototype_constraint": proto_diagnostics,
        "paired_bootstrap": {
            "full_vs_cold": paired_bootstrap(
                records, (VARIANT_FULL, full_budget), (VARIANT_COLD, "0%"), args.bootstrap_iterations
            ),
            "full_vs_no_memory": paired_bootstrap(
                records, (VARIANT_FULL, full_budget), (VARIANT_NO_MEMORY, full_budget),
                args.bootstrap_iterations,
            ),
            "cold_vs_sbert": paired_bootstrap(
                records, (VARIANT_COLD, "0%"), (VARIANT_SBERT, "0%"), args.bootstrap_iterations
            ),
        },
        "cached_anchor_seconds_per_block": float(np.mean([row["cache_seconds"] for row in anchor_rows])),
    }


def write_summary(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("RSAM joint rebuttal experiment\n")
        handle.write("=" * 80 + "\n\n")
        handle.write("Reviewer concerns covered by this single experiment:\n")
        handle.write("1. Cold-start and label-budget dependence.\n")
        handle.write("2. Event Memory marginal contribution.\n")
        handle.write("3. Multi-seed robustness and paired bootstrap confidence intervals.\n")
        handle.write("4. Cached-pipeline training/inference/clustering efficiency.\n")
        handle.write("5. Automatic Anchor coverage/grounding diagnostics.\n")
        handle.write("6. Prototype-constraint blocked-merge error proxy.\n\n")

        for dataset, result in payload["datasets"].items():
            handle.write(f"[{dataset}]\n")
            for name, aggregate in result["aggregates"].items():
                mean, std = aggregate["mean"], aggregate["std"]
                handle.write(
                    f"{name}: NMI={mean['NMI']:.4f}±{std['NMI']:.4f}, "
                    f"AMI={mean['AMI']:.4f}±{std['AMI']:.4f}, "
                    f"ARI={mean['ARI']:.4f}±{std['ARI']:.4f}; "
                    f"train={aggregate['mean_train_seconds_per_block']:.3f}s, "
                    f"infer={aggregate['mean_inference_seconds_per_block']:.3f}s, "
                    f"cluster/merge={aggregate['mean_cluster_seconds_per_block']:.3f}s\n"
                )
            anchor = result["anchor_quality"]
            handle.write(
                f"Anchor: coverage={anchor['coverage']:.4f}, empty_rate={anchor['empty_rate']:.4f}, "
                f"mean_count={anchor['mean_anchors']:.2f}, grounding={anchor['lexical_grounding_rate']:.4f}, "
                f"duplicate_rate={anchor['duplicate_rate']:.4f}\n"
            )
            proto = result["prototype_constraint"]
            handle.write(
                f"Prototype constraint: candidates={proto['stage_b_candidates']}, "
                f"blocked={proto['stage_b_blocked']}, same-majority blocked="
                f"{proto['stage_b_blocked_same_majority']} "
                f"({proto['blocked_same_majority_rate']:.4f} of blocked; "
                f"{proto['same_majority_candidate_rate']:.4f} of all candidates)\n"
            )
            for comparison, metrics in result["paired_bootstrap"].items():
                handle.write(f"Bootstrap {comparison}: ")
                handle.write(", ".join(
                    f"{metric} Δ={values['mean_difference']:+.4f} "
                    f"CI95=[{values['ci95_low']:+.4f},{values['ci95_high']:+.4f}]"
                    for metric, values in metrics.items()
                ))
                handle.write("\n")
            handle.write("\n")

        handle.write("Not resolved by this experiment:\n")
        handle.write("- Missing baseline reproduction and protocol harmonization.\n")
        handle.write("- tau_merge/tau_noise/tau_proto/window sensitivity sweeps.\n")
        handle.write("- Uncached LLM API latency and monetary cost.\n")
        handle.write("- Human Anchor quality and field-level ablations.\n")
        handle.write("- Online alert precision, false alarms, and detection delay.\n")


def build_parser() -> argparse.ArgumentParser:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    parser = argparse.ArgumentParser(description="Run a joint multi-metric RSAM rebuttal experiment")
    parser.add_argument("--dataset", choices=["Event2012", "Event2018", "all"], default="all")
    parser.add_argument("--seeds", type=parse_seed_list, default=parse_seed_list("0,1,2"))
    parser.add_argument("--label-budgets", type=parse_fractions, default=parse_fractions("10,25,50,100"))
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--supervised-epochs", type=int, default=30)
    parser.add_argument("--cold-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--geometry-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--anchor-dropout", type=float, default=0.10)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-blocks", type=int, default=None, help="Debug: only evaluate the first N blocks")
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument(
        "--manuscript", default=os.path.join(project_root, "paper", "manuscript.tex")
    )
    parser.add_argument(
        "--output-prefix",
        default=os.path.join(os.path.dirname(__file__), "rebuttal_joint_experiment"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.window <= 0 or args.supervised_epochs <= 0 or args.cold_epochs <= 0:
        raise ValueError("window and epoch counts must be positive")
    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)
    manuscript = parse_manuscript_open_set_table(args.manuscript)
    selected = [args.dataset] if args.dataset != "all" else ["Event2012", "Event2018"]
    log_path = args.output_prefix + ".log"
    datasets = {}
    with open(log_path, "w", encoding="utf-8") as result_file:
        for dataset in selected:
            datasets[dataset] = run_dataset(dataset, args, result_file)

    payload = {
        "description": "Joint experiment covering supervision, memory, robustness, efficiency, anchors, and prototype constraints",
        "config": vars(args),
        "manuscript_baselines_not_rerun": manuscript,
        "datasets": datasets,
    }
    json_path = args.output_prefix + ".json"
    txt_path = args.output_prefix + ".txt"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    write_summary(txt_path, payload)
    print(f"Log:     {log_path}")
    print(f"JSON:    {json_path}")
    print(f"Summary: {txt_path}")


if __name__ == "__main__":
    main()
