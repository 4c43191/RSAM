"""One-factor-at-a-time RSAM sensitivity experiment for the rebuttal.

This experiment reuses cached semantic anchors and fixed HDBSCAN candidates to
answer the remaining threshold/window questions:

* sensitivity to historical window w;
* sensitivity to tau_merge, tau_proto, and tau_noise;
* multi-seed mean/std and paired-bootstrap deltas from the default setting;
* prototype matching, noise rescue, blocked-merge, and over-blocking proxies;
* cached training/inference/merge runtime for every configuration.

The script intentionally does not claim to measure uncached LLM API latency,
human anchor correctness, online alert precision/false alarms/delay, or missing
baseline performance. Those require different experimental protocols.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import numpy as np
import torch
from sklearn.preprocessing import normalize

import main as ssa
import compare_residual_sa_incremental as rsam
from compare_coldstart_residual_sa import parse_seed_list, set_seed
from compare_main_incremental import ResidualGatedFusion
from run_rebuttal_joint_experiment import (
    DATASET_CONFIG,
    apply_supervised_model,
    load_dataset_blocks,
    train_supervised_model,
)


METRICS = ("NMI", "AMI", "ARI")
DEFAULT_WINDOW = 3
DEFAULT_TAU_MERGE = 0.78
DEFAULT_TAU_PROTO = 0.80
DEFAULT_TAU_NOISE = 0.84


def parse_number_list(value: str, integer: bool = False) -> List:
    output = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        output.append(int(item) if integer else float(item))
    if not output:
        raise argparse.ArgumentTypeError("at least one value is required")
    return sorted(set(output))


def config_id(dimension: str, value) -> str:
    if dimension == "default":
        return "default"
    if dimension == "window":
        return f"window={int(value)}"
    return f"{dimension}={float(value):.4f}"


def make_configs(args) -> List[Dict]:
    configs = [{
        "id": "default",
        "dimension": "default",
        "value": None,
        "window": args.default_window,
        "tau_merge": args.default_tau_merge,
        "tau_proto": args.default_tau_proto,
        "tau_noise": args.default_tau_noise,
    }]

    for window in args.windows:
        if window == args.default_window:
            continue
        configs.append({
            "id": config_id("window", window),
            "dimension": "window",
            "value": window,
            "window": window,
            "tau_merge": args.default_tau_merge,
            "tau_proto": args.default_tau_proto,
            "tau_noise": args.default_tau_noise,
        })

    threshold_specs = (
        ("tau_merge", args.tau_merge_values, args.default_tau_merge),
        ("tau_proto", args.tau_proto_values, args.default_tau_proto),
        ("tau_noise", args.tau_noise_values, args.default_tau_noise),
    )
    for dimension, values, default in threshold_specs:
        for value in values:
            if np.isclose(value, default):
                continue
            cfg = {
                "id": config_id(dimension, value),
                "dimension": dimension,
                "value": value,
                "window": args.default_window,
                "tau_merge": args.default_tau_merge,
                "tau_proto": args.default_tau_proto,
                "tau_noise": args.default_tau_noise,
            }
            cfg[dimension] = value
            configs.append(cfg)
    return configs


def raw_candidates(blocks: Dict[int, Dict]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
    predictions = {}
    seconds = {}
    for block in sorted(index for index in blocks if index > 0):
        current = blocks[block]
        start = time.perf_counter()
        if current["n_days"] > 1:
            pred = ssa.two_stage_hdbscan(
                current["day_features"], current["n_days"], current["dense"],
                skip_merge=True, return_raw=True,
            )
        else:
            pred = ssa.sub_cluster_hdbscan(
                current["dense"], skip_merge=True, return_raw=True,
            )
        predictions[block] = pred
        seconds[block] = time.perf_counter() - start
    return predictions, seconds


def history_data(blocks: Dict[int, Dict], block: int, window: int):
    history_ids = [
        index for index in range(max(0, block - window), block)
        if index in blocks
    ]
    if not history_ids:
        return None
    dense = np.vstack([blocks[index]["dense"] for index in history_ids]).astype(np.float32)
    anchor = np.vstack([blocks[index]["anchor"] for index in history_ids]).astype(np.float32)
    labels = np.concatenate([blocks[index]["labels"] for index in history_ids])
    return history_ids, dense, anchor, labels


def configs_for_window(configs: Sequence[Dict], window: int, default_window: int) -> List[Dict]:
    if window == default_window:
        return [cfg for cfg in configs if cfg["window"] == default_window]
    return [cfg for cfg in configs if cfg["dimension"] == "window" and cfg["window"] == window]


def append_record(records: List[Dict], dataset: str, block: int, seed: int,
                  cfg: Dict, scores, diag: Dict, train_seconds: float,
                  inference_seconds: float, merge_seconds: float,
                  raw_cluster_seconds: float, history_ids: Sequence[int],
                  n_history_messages: int) -> None:
    records.append({
        "dataset": dataset,
        "block": block,
        "seed": seed,
        "config_id": cfg["id"],
        "dimension": cfg["dimension"],
        "value": cfg["value"],
        "window": cfg["window"],
        "tau_merge": cfg["tau_merge"],
        "tau_proto": cfg["tau_proto"],
        "tau_noise": cfg["tau_noise"],
        "NMI": float(scores[0]),
        "AMI": float(scores[1]),
        "ARI": float(scores[2]),
        "train_seconds": float(train_seconds),
        "inference_seconds": float(inference_seconds),
        "merge_seconds": float(merge_seconds),
        "raw_cluster_seconds": float(raw_cluster_seconds),
        "history_blocks": list(history_ids),
        "n_history_messages": int(n_history_messages),
        **diag,
    })


def aggregate_config(records: Sequence[Dict], cfg: Dict) -> Dict:
    selected = [row for row in records if row["config_id"] == cfg["id"]]
    seeds = sorted(set(row["seed"] for row in selected))
    seed_metric_means = []
    for seed in seeds:
        rows = [row for row in selected if row["seed"] == seed]
        seed_metric_means.append([
            np.mean([row[metric] for row in rows]) for metric in METRICS
        ])
    array = np.asarray(seed_metric_means, dtype=np.float64)

    candidates = sum(row["stage_b_candidates"] for row in selected)
    blocked = sum(row["stage_b_blocked"] for row in selected)
    blocked_same = sum(row["stage_b_blocked_same_majority"] for row in selected)
    blocked_finally_separated = sum(
        row["stage_b_blocked_finally_separated"] for row in selected
    )
    blocked_same_finally_separated = sum(
        row["stage_b_blocked_same_majority_finally_separated"] for row in selected
    )
    blocked_different_finally_separated = sum(
        row["stage_b_blocked_different_majority_finally_separated"]
        for row in selected
    )
    noise_total = sum(row["noise_total"] for row in selected)
    noise_rescued = sum(row["noise_proto_rescued"] for row in selected)
    matched = sum(row["proto_matched_clusters"] for row in selected)
    unmatched = sum(row["proto_unmatched_clusters"] for row in selected)

    return {
        **cfg,
        "n_seeds": len(seeds),
        "n_records": len(selected),
        "mean": {metric: float(array[:, i].mean()) for i, metric in enumerate(METRICS)},
        "std": {metric: float(array[:, i].std()) for i, metric in enumerate(METRICS)},
        "mean_train_seconds_per_block": float(np.mean([row["train_seconds"] for row in selected])),
        "mean_inference_seconds_per_block": float(np.mean([row["inference_seconds"] for row in selected])),
        "mean_merge_seconds_per_block": float(np.mean([row["merge_seconds"] for row in selected])),
        "stage_b_candidates": int(candidates),
        "stage_b_blocked": int(blocked),
        "stage_b_blocked_same_majority": int(blocked_same),
        "stage_b_blocked_finally_separated": int(blocked_finally_separated),
        "stage_b_blocked_same_majority_finally_separated": int(
            blocked_same_finally_separated
        ),
        "stage_b_blocked_different_majority_finally_separated": int(
            blocked_different_finally_separated
        ),
        "blocked_candidate_rate": float(blocked / max(candidates, 1)),
        "same_majority_candidate_rate": float(blocked_same / max(candidates, 1)),
        "same_majority_blocked_rate": float(blocked_same / max(blocked, 1)),
        "same_majority_finally_separated_rate": float(
            blocked_same_finally_separated / max(blocked, 1)
        ),
        "mean_no_constraint": {
            metric: float(np.mean([
                row[f"no_constraint_{metric}"] for row in selected
                if row[f"no_constraint_{metric}"] is not None
            ]))
            for metric in METRICS
        },
        "noise_total": int(noise_total),
        "noise_proto_rescued": int(noise_rescued),
        "noise_rescue_rate": float(noise_rescued / max(noise_total, 1)),
        "proto_matched_clusters": int(matched),
        "proto_unmatched_clusters": int(unmatched),
        "proto_match_rate": float(matched / max(matched + unmatched, 1)),
    }


def paired_bootstrap_delta(records: Sequence[Dict], config: str, iterations: int,
                           seed: int = 2026) -> Dict:
    default_rows = {
        (row["block"], row["seed"]): row
        for row in records if row["config_id"] == "default"
    }
    current_rows = {
        (row["block"], row["seed"]): row
        for row in records if row["config_id"] == config
    }
    keys = sorted(set(default_rows) & set(current_rows))
    if not keys:
        return {}
    rng = np.random.default_rng(seed)
    output = {}
    for metric in METRICS:
        differences = np.asarray([
            current_rows[key][metric] - default_rows[key][metric] for key in keys
        ], dtype=np.float64)
        samples = rng.choice(
            differences, size=(iterations, len(differences)), replace=True
        ).mean(axis=1)
        output[metric] = {
            "mean_difference": float(differences.mean()),
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)),
            "n_pairs": len(differences),
        }
    return output


def run_dataset(dataset_name: str, args, configs: Sequence[Dict], result_file) -> Dict:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    blocks, _ = load_dataset_blocks(dataset_name, args, result_file)
    raw_pred, raw_seconds = raw_candidates(blocks)
    records: List[Dict] = []
    windows = sorted(set(cfg["window"] for cfg in configs))

    for window in windows:
        active_configs = configs_for_window(configs, window, args.default_window)
        if not active_configs:
            continue
        for seed in args.seeds:
            set_seed(seed * 1000 + window)
            model: Optional[ResidualGatedFusion] = None
            for block in sorted(raw_pred):
                history = history_data(blocks, block, window)
                if history is None:
                    continue
                history_ids, history_dense, history_anchor, history_labels = history
                start = time.perf_counter()
                model = train_supervised_model(
                    model,
                    history_dense,
                    history_anchor,
                    history_labels,
                    device,
                    args.supervised_epochs,
                    args.lr,
                    args.batch_size,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_seconds = time.perf_counter() - start

                current = blocks[block]
                start = time.perf_counter()
                residual = apply_supervised_model(
                    model, current["dense"], current["anchor"], device,
                    args.inference_batch_size,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                inference_seconds = time.perf_counter() - start

                proto_lib = rsam.EventPrototypeLibrary(window=window)
                proto_lib.update(
                    normalize(history_dense, norm="l2"), history_labels, block - 1
                )
                for cfg in active_configs:
                    start = time.perf_counter()
                    pred, diag = rsam.proto_assisted_merge(
                        raw_pred[block],
                        current["dense"],
                        residual,
                        proto_lib,
                        tau_proto=cfg["tau_proto"],
                        tau_noise=cfg["tau_noise"],
                        tau_std=cfg["tau_merge"],
                        true_labels=current["labels"],
                        return_diagnostics=True,
                    )
                    merge_seconds = time.perf_counter() - start
                    scores = ssa.evaluate(current["labels"], pred)
                    append_record(
                        records, dataset_name, block, seed, cfg, scores, diag,
                        train_seconds, inference_seconds, merge_seconds,
                        raw_seconds[block], history_ids, len(history_labels),
                    )
                print(
                    f"{dataset_name} window={window} seed={seed} M{block} completed",
                    flush=True,
                )

    aggregates = {cfg["id"]: aggregate_config(records, cfg) for cfg in configs}
    bootstrap = {
        cfg["id"]: paired_bootstrap_delta(
            records, cfg["id"], args.bootstrap_iterations,
            seed=args.bootstrap_seed + index,
        )
        for index, cfg in enumerate(configs)
        if cfg["id"] != "default"
    }

    ranges = {}
    for dimension in ("window", "tau_merge", "tau_proto", "tau_noise"):
        ids = ["default"] + [
            cfg["id"] for cfg in configs if cfg["dimension"] == dimension
        ]
        rows = [aggregates[item] for item in ids if item in aggregates]
        ranges[dimension] = {
            metric: {
                "min": float(min(row["mean"][metric] for row in rows)),
                "max": float(max(row["mean"][metric] for row in rows)),
                "range": float(
                    max(row["mean"][metric] for row in rows)
                    - min(row["mean"][metric] for row in rows)
                ),
            }
            for metric in METRICS
        }

    return {
        "dataset": dataset_name,
        "records": records,
        "aggregates": aggregates,
        "paired_bootstrap_vs_default": bootstrap,
        "sensitivity_ranges": ranges,
    }


def display_value(row: Dict) -> str:
    if row["dimension"] == "default":
        return "default"
    if row["dimension"] == "window":
        return str(int(row["value"]))
    return f"{row['value']:.2f}"


def table_rows(result: Dict, configs: Sequence[Dict], dimension: str) -> List[Dict]:
    selected = [result["aggregates"]["default"]]
    selected.extend(
        result["aggregates"][cfg["id"]]
        for cfg in configs if cfg["dimension"] == dimension
    )
    return selected


def write_markdown(path: str, payload: Dict, configs: Sequence[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# RSAM sensitivity tables for OpenReview\n\n")
        handle.write(
            "> One-factor-at-a-time sensitivity. All results are mean ± standard "
            "deviation over seed-level block averages. Anchor generation is cached.\n\n"
        )
        for dataset, result in payload["datasets"].items():
            handle.write(f"## {dataset}\n\n")
            for dimension in ("window", "tau_merge", "tau_proto", "tau_noise"):
                handle.write(f"### Sensitivity to `{dimension}`\n\n")
                handle.write(
                    "| Value | ARI with constraint | ARI without constraint | "
                    "Constraint ΔARI | Direct blocked | Same-majority direct | "
                    "Finally separated | Same-majority finally separated |\n"
                )
                handle.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
                for row in table_rows(result, configs, dimension):
                    constraint_delta = (
                        row["mean"]["ARI"] - row["mean_no_constraint"]["ARI"]
                    )
                    handle.write(
                        f"| {display_value(row)} | "
                        f"{row['mean']['ARI']:.4f} ± {row['std']['ARI']:.4f} | "
                        f"{row['mean_no_constraint']['ARI']:.4f} | "
                        f"{constraint_delta:+.4f} | "
                        f"{row['stage_b_blocked']} | "
                        f"{row['stage_b_blocked_same_majority']} | "
                        f"{row['stage_b_blocked_finally_separated']} | "
                        f"{row['stage_b_blocked_same_majority_finally_separated']} |\n"
                    )
                metric_ranges = result["sensitivity_ranges"][dimension]
                handle.write(
                    f"\nObserved ranges: NMI={metric_ranges['NMI']['range']:.4f}, "
                    f"AMI={metric_ranges['AMI']['range']:.4f}, "
                    f"ARI={metric_ranges['ARI']['range']:.4f}.\n\n"
                )

        handle.write("## What this experiment still does not answer\n\n")
        handle.write("- Uncached per-message LLM latency, throughput, and monetary cost.\n")
        handle.write("- Human anchor correctness, failure cases, and field-level ablations.\n")
        handle.write("- Online alert precision, false-alarm rate, and detection delay.\n")
        handle.write("- Missing-baseline reproduction under a harmonized protocol.\n")


def write_text(path: str, payload: Dict, configs: Sequence[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("RSAM rebuttal hyperparameter sensitivity\n")
        handle.write("=" * 80 + "\n\n")
        for dataset, result in payload["datasets"].items():
            handle.write(f"[{dataset}]\n")
            for cfg in configs:
                row = result["aggregates"][cfg["id"]]
                handle.write(
                    f"{cfg['id']}: NMI={row['mean']['NMI']:.4f}±{row['std']['NMI']:.4f}, "
                    f"AMI={row['mean']['AMI']:.4f}±{row['std']['AMI']:.4f}, "
                    f"ARI={row['mean']['ARI']:.4f}±{row['std']['ARI']:.4f}; "
                    f"proto_match={row['proto_match_rate']:.4f}, "
                    f"noise_rescue={row['noise_rescue_rate']:.4f}, "
                    f"blocked/all={row['blocked_candidate_rate']:.6f}, "
                    f"potential_overblock/all={row['same_majority_candidate_rate']:.6f}; "
                    f"finally_separated={row['stage_b_blocked_finally_separated']}, "
                    f"same_majority_finally_separated="
                    f"{row['stage_b_blocked_same_majority_finally_separated']}, "
                    f"no_constraint_ARI={row['mean_no_constraint']['ARI']:.4f}; "
                    f"train={row['mean_train_seconds_per_block']:.3f}s, "
                    f"infer={row['mean_inference_seconds_per_block']:.3f}s, "
                    f"merge={row['mean_merge_seconds_per_block']:.3f}s\n"
                )
            handle.write("Ranges:\n")
            for dimension, metrics in result["sensitivity_ranges"].items():
                handle.write(
                    f"  {dimension}: "
                    + ", ".join(
                        f"{metric} range={values['range']:.4f}"
                        for metric, values in metrics.items()
                    )
                    + "\n"
                )
            handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RSAM rebuttal sensitivity sweeps")
    parser.add_argument("--dataset", choices=["Event2012", "Event2018", "all"], default="all")
    parser.add_argument("--seeds", type=parse_seed_list, default=parse_seed_list("0,1,2"))
    parser.add_argument(
        "--windows", type=lambda x: parse_number_list(x, integer=True),
        default=parse_number_list("1,2,3,5", integer=True),
    )
    parser.add_argument(
        "--tau-merge-values", type=parse_number_list,
        default=parse_number_list("0.72,0.75,0.78,0.81,0.84"),
    )
    parser.add_argument(
        "--tau-proto-values", type=parse_number_list,
        default=parse_number_list("0.74,0.77,0.80,0.83,0.86"),
    )
    parser.add_argument(
        "--tau-noise-values", type=parse_number_list,
        default=parse_number_list("0.78,0.81,0.84,0.87,0.90"),
    )
    parser.add_argument("--default-window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--default-tau-merge", type=float, default=DEFAULT_TAU_MERGE)
    parser.add_argument("--default-tau-proto", type=float, default=DEFAULT_TAU_PROTO)
    parser.add_argument("--default-tau-noise", type=float, default=DEFAULT_TAU_NOISE)
    parser.add_argument("--supervised-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-blocks", type=int, default=None, help="Debug: evaluate only first N blocks")
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument(
        "--output-prefix",
        default=os.path.join(os.path.dirname(__file__), "rebuttal_sensitivity_experiment"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.default_window not in args.windows:
        args.windows.append(args.default_window)
        args.windows = sorted(set(args.windows))
    if min(args.windows) <= 0:
        raise ValueError("window values must be positive")
    configs = make_configs(args)
    selected = [args.dataset] if args.dataset != "all" else ["Event2012", "Event2018"]
    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)
    datasets = {}
    log_path = args.output_prefix + ".log"
    with open(log_path, "w", encoding="utf-8") as result_file:
        for dataset in selected:
            datasets[dataset] = run_dataset(dataset, args, configs, result_file)

    payload = {
        "description": "One-factor-at-a-time RSAM window and threshold sensitivity",
        "config": vars(args),
        "sweep_configs": configs,
        "datasets": datasets,
    }
    json_path = args.output_prefix + ".json"
    txt_path = args.output_prefix + ".txt"
    md_path = args.output_prefix + ".md"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    write_text(txt_path, payload, configs)
    write_markdown(md_path, payload, configs)
    print(f"Log:      {log_path}")
    print(f"JSON:     {json_path}")
    print(f"Summary:  {txt_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
