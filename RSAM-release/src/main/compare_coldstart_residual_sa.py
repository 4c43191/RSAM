"""Cold-start evaluation for RSAM without historical labels.

This script provides a strict label-free open-set variant for the rebuttal:

1. It does not load any previous block or event label for training.
2. It does not construct Event Memory.
3. For each current block, it trains a fresh ResidualGatedFusion model with an
   unsupervised cross-modal contrastive objective on SBERT and semantic-anchor
   embeddings from that block.
4. It uses the same SBERT-HDBSCAN candidate generation and Residual-SA merging
   rule as the supervised method.
5. Existing baseline and full-RSAM numbers are parsed directly from
   paper/manuscript.tex; baseline experiments are not rerun.

Example:
    python compare_coldstart_residual_sa.py --dataset all --seeds 0,1,2

The script writes JSON, TXT, and LaTeX comparison files under src/main unless
--output-prefix is specified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import numpy as np
import torch
import torch.nn.functional as F
try:
    from openai import OpenAI
except Exception:  # Optional when all LLM outputs are already cached.
    OpenAI = None
from sklearn.preprocessing import normalize

import main as ssa
import compare_residual_sa_incremental as supervised_rsam
from compare_main_incremental import (
    ResidualGatedFusion,
    cluster_with_merge_features,
    load_block,
    log,
)
from utils import preprocess_sentence


METHOD_COLDSTART = "RSAM Cold-start (unsupervised, no memory)"

OPEN_COLUMNS_2012 = [
    "original_index", "event_id", "tweet_id", "text", "user_id", "created_at",
    "user_loc", "place_type", "place_full_name", "place_country_code", "hashtags",
    "user_mentions", "image_urls", "entities", "words", "filtered_words",
    "sampled_words", "date",
]
OPEN_COLUMNS_2018 = [
    "original_index", "tweet_id", "user_name", "text", "time", "event_id",
    "user_mentions", "hashtags", "urls", "words", "created_at", "filtered_words",
    "entities", "sampled_words", "date",
]

DATASET_CONFIG = {
    "Event2012": {
        "columns": OPEN_COLUMNS_2012,
        "event_id_col": 1,
        "time_col": "created_at",
        "text_col": "text",
        "hashtags_col": "hashtags",
        "mentions_col": "user_mentions",
        "user_col": "user_id",
        "entities_col": "entities",
        "num_blocks": 21,
    },
    "Event2018": {
        "columns": OPEN_COLUMNS_2018,
        "event_id_col": 5,
        "time_col": "created_at",
        "text_col": "text",
        "hashtags_col": "hashtags",
        "mentions_col": "user_mentions",
        "user_col": "user_name",
        "entities_col": "entities",
        "num_blocks": 16,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_seed_list(value: str) -> List[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds must contain at least one integer")
    return seeds


def _strip_latex(text: str) -> str:
    value = text.strip()
    value = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^{}]*\}", "", value)
    previous = None
    while previous != value:
        previous = value
        value = re.sub(r"\\(?:textbf|underline|textit|small)\{([^{}]*)\}", r"\1", value)
    value = value.replace("{", "").replace("}", "")
    return value.strip()


def _parse_metric(cell: str) -> Optional[float]:
    cleaned = _strip_latex(cell)
    if cleaned in {"--", "---", "N/A", "NA"}:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group(0)) if match else None


def parse_manuscript_open_set_table(manuscript_path: str) -> Dict[str, Dict[str, List[Optional[float]]]]:
    """Parse Table tab:openset_avg from manuscript.tex."""
    with open(manuscript_path, "r", encoding="utf-8") as handle:
        content = handle.read()

    label = r"\label{tab:openset_avg}"
    label_pos = content.find(label)
    if label_pos < 0:
        raise ValueError(f"Cannot find {label} in {manuscript_path}")
    table_start = content.rfind(r"\begin{table", 0, label_pos)
    table_end = content.find(r"\end{table", label_pos)
    if table_start < 0 or table_end < 0:
        raise ValueError("Cannot locate the full open-set table")

    table_text = content[table_start:table_end]
    parsed: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for raw_line in table_text.splitlines():
        line = raw_line.strip()
        if "&" not in line or not line.endswith(r"\\"):
            continue
        cells = [cell.strip() for cell in line[:-2].split("&")]
        if len(cells) != 7:
            continue
        method = _strip_latex(cells[0])
        if method in {"Metric", "Promotion", "Improvement"} or "multirow" in method:
            continue
        values = [_parse_metric(cell) for cell in cells[1:]]
        if not any(value is not None for value in values):
            continue
        parsed[method] = {
            "Event2012": values[:3],
            "Event2018": values[3:],
        }

    if "RSAM (Ours)" not in parsed:
        raise ValueError("Parsed table does not contain RSAM (Ours)")
    return parsed


def _cache_has_all_anchors(
    df,
    text_col: str,
    hashtags_col: str,
    mentions_col: str,
    cache_path: str,
) -> Tuple[bool, int]:
    """Check both current and legacy cache keys without modifying the cache."""
    cache = ssa.load_anchor_cache(cache_path)
    missing = 0
    for _, row in df.iterrows():
        text = preprocess_sentence(str(row[text_col]))
        new_key = ssa.make_cache_key(text)
        if new_key in cache:
            continue
        hashtags = str(row[hashtags_col]) if hashtags_col in df.columns else ""
        mentions = str(row[mentions_col]) if mentions_col in df.columns else ""
        old_key = hashlib.md5(f"{text}||{hashtags}||{mentions}".encode("utf-8")).hexdigest()
        if old_key not in cache:
            missing += 1
    return missing == 0, missing


def symmetric_info_nce(z: torch.Tensor, target: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = z @ target.T / temperature
    labels = torch.arange(len(z), device=z.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )


def _augment_view(x: torch.Tensor, noise_std: float, dropout: float) -> torch.Tensor:
    augmented = x
    if noise_std > 0:
        augmented = augmented + noise_std * torch.randn_like(augmented)
    if dropout > 0:
        keep = (torch.rand((len(x), 1), device=x.device) >= dropout).to(x.dtype)
        augmented = augmented * keep
    return F.normalize(augmented, p=2, dim=-1)


def train_unsupervised_residual_sa(
    dense: np.ndarray,
    anchor: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    geometry_weight: float,
    consistency_weight: float,
    noise_std: float,
    anchor_dropout: float,
) -> Tuple[ResidualGatedFusion, List[float]]:
    """Train a fresh label-free residual gate on one current block.

    The contrastive term matches each fused message to its own semantic anchor.
    Geometry preservation keeps the fused pairwise similarity matrix close to
    the original SBERT geometry, while consistency makes two stochastic views
    of the same message agree.
    """
    dense = normalize(np.asarray(dense, dtype=np.float32), norm="l2")
    anchor = normalize(np.asarray(anchor, dtype=np.float32), norm="l2")
    model = ResidualGatedFusion(dense.shape[1], anchor.shape[1], 0).to(device)

    # attr_dim=0 still creates a bias-only Linear layer in PyTorch. Disable it
    # so this variant contains only SBERT and semantic-anchor information.
    with torch.no_grad():
        model.attr_proj.weight.zero_()
        model.attr_proj.bias.zero_()
    for parameter in model.attr_proj.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
    )
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(dense),
        torch.from_numpy(anchor),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
    )

    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        sample_count = 0
        for batch_dense, batch_anchor in loader:
            batch_dense = batch_dense.to(device)
            batch_anchor = batch_anchor.to(device)
            zeros = torch.zeros((len(batch_dense), 0), dtype=batch_dense.dtype, device=device)

            dense_view1 = _augment_view(batch_dense, noise_std, 0.0)
            dense_view2 = _augment_view(batch_dense, noise_std, 0.0)
            anchor_view1 = _augment_view(batch_anchor, noise_std, anchor_dropout)
            anchor_view2 = _augment_view(batch_anchor, noise_std, anchor_dropout)

            z1 = model(dense_view1, anchor_view1, zeros)
            z2 = model(dense_view2, anchor_view2, zeros)

            if batch_anchor.shape[1] == z1.shape[1]:
                anchor_target = F.normalize(batch_anchor, p=2, dim=-1)
            else:
                # Current datasets use matching SBERT dimensions. This fallback
                # keeps the script usable if a different anchor encoder is used.
                anchor_target = F.normalize(model.anchor_proj(batch_anchor).detach(), p=2, dim=-1)

            contrastive = 0.5 * (
                symmetric_info_nce(z1, anchor_target, temperature)
                + symmetric_info_nce(z2, anchor_target, temperature)
            )
            consistency = 1.0 - F.cosine_similarity(z1, z2, dim=-1).mean()
            dense_sim = batch_dense @ batch_dense.T
            fused_sim = 0.5 * (z1 @ z1.T + z2 @ z2.T)
            geometry = F.mse_loss(fused_sim, dense_sim)
            loss = contrastive + consistency_weight * consistency + geometry_weight * geometry

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * len(batch_dense)
            sample_count += len(batch_dense)
        losses.append(epoch_loss / max(sample_count, 1))

    model.eval()
    return model, losses


def apply_fusion(
    model: ResidualGatedFusion,
    dense: np.ndarray,
    anchor: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dense), batch_size):
            batch_dense = torch.tensor(dense[start:start + batch_size], dtype=torch.float32, device=device)
            batch_anchor = torch.tensor(anchor[start:start + batch_size], dtype=torch.float32, device=device)
            zeros = torch.zeros((len(batch_dense), 0), dtype=torch.float32, device=device)
            outputs.append(model(batch_dense, batch_anchor, zeros).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def evaluate_dataset(dataset_name: str, args, result_file) -> Dict:
    cfg = DATASET_CONFIG[dataset_name]
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    open_set_dir = os.path.join(project_root, "data", dataset_name, "open_set")
    cache_path = os.path.join(ssa.CACHE_DIR, f"{dataset_name}_anchors_{supervised_rsam.ANCHOR_LLM_TAG}.json")
    anchor_cache = os.path.join(
        ssa.CACHE_DIR,
        f"{dataset_name}_anchor_emb_{supervised_rsam.ANCHOR_LLM_TAG}.pkl",
    )
    client = OpenAI(
        base_url=supervised_rsam.LLAMA3_BASE_URL,
        api_key=supervised_rsam.LLAMA3_API_KEY,
    )
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    num_blocks = min(cfg["num_blocks"], args.max_blocks or cfg["num_blocks"])

    log("\n" + "=" * 76, result_file)
    log(f"Cold-start RSAM: {dataset_name}; device={device}; blocks=M1..M{num_blocks}", result_file)
    log("No historical labels, no event memory, fresh unsupervised model per block", result_file)
    log("=" * 76, result_file)

    per_seed: Dict[int, List[Dict]] = {seed: [] for seed in args.seeds}
    for block in range(1, num_blocks + 1):
        item = load_block(open_set_dir, block, cfg["columns"])
        if item is None:
            log(f"M{block}: missing data or SBERT embeddings; skipped", result_file)
            continue
        arr, df, dense = item
        labels = arr[:, cfg["event_id_col"]]

        if not args.allow_api:
            complete, missing = _cache_has_all_anchors(
                df,
                cfg["text_col"],
                cfg["hashtags_col"],
                cfg["mentions_col"],
                cache_path,
            )
            if not complete:
                raise RuntimeError(
                    f"{dataset_name} M{block} is missing {missing} anchor-cache entries. "
                    "Rerun with --allow-api to generate them."
                )

        anchor, _ = supervised_rsam.encode_block_semantics(
            dataset_name,
            df,
            cfg["text_col"],
            cfg["hashtags_col"],
            cfg["mentions_col"],
            cfg["user_col"],
            cfg["entities_col"],
            cache_path,
            anchor_cache,
            result_file,
            client,
        )
        day_features, n_days = ssa.extract_day_features(df[cfg["time_col"]])

        block_scores = []
        for seed in args.seeds:
            set_seed(seed)
            model, losses = train_unsupervised_residual_sa(
                dense,
                anchor,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                temperature=args.temperature,
                geometry_weight=args.geometry_weight,
                consistency_weight=args.consistency_weight,
                noise_std=args.noise_std,
                anchor_dropout=args.anchor_dropout,
            )
            residual_features = apply_fusion(
                model,
                dense,
                anchor,
                device=device,
                batch_size=args.inference_batch_size,
            )
            nmi, ami, ari = cluster_with_merge_features(
                dense,
                residual_features,
                day_features,
                n_days,
                labels,
            )
            score = {
                "block": block,
                "seed": seed,
                "NMI": float(nmi),
                "AMI": float(ami),
                "ARI": float(ari),
                "final_loss": float(losses[-1]),
            }
            per_seed[seed].append(score)
            block_scores.append([nmi, ami, ari])

        block_array = np.asarray(block_scores, dtype=np.float64)
        mean = block_array.mean(axis=0)
        std = block_array.std(axis=0)
        log(
            f"M{block:<2} n={len(df):<5} events={len(set(labels)):<3} "
            f"NMI={mean[0]:.4f}±{std[0]:.4f} "
            f"AMI={mean[1]:.4f}±{std[1]:.4f} "
            f"ARI={mean[2]:.4f}±{std[2]:.4f}",
            result_file,
        )

    seed_averages = []
    for seed in args.seeds:
        rows = per_seed[seed]
        if not rows:
            continue
        seed_averages.append([
            np.mean([row[metric] for row in rows])
            for metric in ("NMI", "AMI", "ARI")
        ])
    if not seed_averages:
        raise RuntimeError(f"No blocks were evaluated for {dataset_name}")

    seed_array = np.asarray(seed_averages, dtype=np.float64)
    overall_mean = seed_array.mean(axis=0)
    overall_std = seed_array.std(axis=0)
    log(
        f"Average {dataset_name}: "
        f"NMI={overall_mean[0]:.4f}±{overall_std[0]:.4f} "
        f"AMI={overall_mean[1]:.4f}±{overall_std[1]:.4f} "
        f"ARI={overall_mean[2]:.4f}±{overall_std[2]:.4f}",
        result_file,
    )
    return {
        "method": METHOD_COLDSTART,
        "dataset": dataset_name,
        "num_blocks": len(per_seed[args.seeds[0]]),
        "seeds": args.seeds,
        "per_seed": {str(seed): rows for seed, rows in per_seed.items()},
        "mean": {
            "NMI": float(overall_mean[0]),
            "AMI": float(overall_mean[1]),
            "ARI": float(overall_mean[2]),
        },
        "std": {
            "NMI": float(overall_std[0]),
            "AMI": float(overall_std[1]),
            "ARI": float(overall_std[2]),
        },
    }


def format_metric(value: Optional[float]) -> str:
    return "--" if value is None else f"{value:.4f}"


def write_comparison_txt(
    path: str,
    manuscript_rows: Dict[str, Dict[str, List[Optional[float]]]],
    cold_results: Dict[str, Dict],
) -> None:
    methods = list(manuscript_rows.keys())
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Open-set cold-start comparison\n")
        handle.write("Existing methods are read from paper/manuscript.tex and are not rerun.\n\n")
        handle.write(
            f"{'Method':<48} {'E12 NMI':>9} {'E12 AMI':>9} {'E12 ARI':>9} "
            f"{'E18 NMI':>9} {'E18 AMI':>9} {'E18 ARI':>9}\n"
        )
        handle.write("-" * 108 + "\n")
        for method in methods:
            e12 = manuscript_rows[method]["Event2012"]
            e18 = manuscript_rows[method]["Event2018"]
            values = e12 + e18
            handle.write(f"{method:<48}" + "".join(f" {format_metric(v):>9}" for v in values) + "\n")

        cold_values: List[Optional[float]] = []
        for dataset in ("Event2012", "Event2018"):
            if dataset in cold_results:
                cold_values.extend(cold_results[dataset]["mean"][metric] for metric in ("NMI", "AMI", "ARI"))
            else:
                cold_values.extend([None, None, None])
        handle.write(f"{METHOD_COLDSTART:<48}" + "".join(f" {format_metric(v):>9}" for v in cold_values) + "\n")

        handle.write("\nCold-start standard deviations across seeds:\n")
        for dataset, result in cold_results.items():
            std = result["std"]
            handle.write(
                f"{dataset}: NMI={std['NMI']:.4f}, AMI={std['AMI']:.4f}, ARI={std['ARI']:.4f}\n"
            )

        full = manuscript_rows["RSAM (Ours)"]
        handle.write("\nCold-start minus Full RSAM (negative means degradation):\n")
        for dataset in ("Event2012", "Event2018"):
            if dataset not in cold_results:
                continue
            cold = cold_results[dataset]["mean"]
            full_values = full[dataset]
            gaps = [
                cold[metric] - full_value
                for metric, full_value in zip(("NMI", "AMI", "ARI"), full_values)
            ]
            handle.write(
                f"{dataset}: ΔNMI={gaps[0]:+.4f}, ΔAMI={gaps[1]:+.4f}, ΔARI={gaps[2]:+.4f}\n"
            )


def write_comparison_latex(
    path: str,
    manuscript_rows: Dict[str, Dict[str, List[Optional[float]]]],
    cold_results: Dict[str, Dict],
) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("% Existing rows are parsed from manuscript.tex; only Cold-start RSAM is newly evaluated.\n")
        handle.write("\\begin{table*}[htbp]\n\\centering\n")
        handle.write("\\caption{Cold-start comparison on Open-set datasets.}\n")
        handle.write("\\label{tab:coldstart_comparison}\n")
        handle.write("\\begin{tabular}{l|ccc|ccc}\n\\toprule\n")
        handle.write("\\multirow{2}{*}{Method} & \\multicolumn{3}{c|}{Event2012} & \\multicolumn{3}{c}{Event2018} \\\\\n")
        handle.write("& NMI & AMI & ARI & NMI & AMI & ARI \\\\\n\\midrule\n")
        for method, datasets in manuscript_rows.items():
            values = datasets["Event2012"] + datasets["Event2018"]
            escaped_method = method.replace("&", r"\&")
            handle.write(escaped_method + " & " + " & ".join(format_metric(v) for v in values) + r" \\" + "\n")

        cold_values: List[Optional[float]] = []
        for dataset in ("Event2012", "Event2018"):
            if dataset in cold_results:
                cold_values.extend(cold_results[dataset]["mean"][metric] for metric in ("NMI", "AMI", "ARI"))
            else:
                cold_values.extend([None, None, None])
        handle.write("\\midrule\n")
        handle.write(
            METHOD_COLDSTART + " & " + " & ".join(format_metric(v) for v in cold_values) + r" \\" + "\n"
        )
        handle.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    default_manuscript = os.path.join(project_root, "paper", "manuscript.tex")
    default_output = os.path.join(os.path.dirname(__file__), "coldstart_residual_sa_comparison")

    parser = argparse.ArgumentParser(description="Label-free cold-start RSAM comparison")
    parser.add_argument("--dataset", choices=["Event2012", "Event2018", "all"], default="all")
    parser.add_argument("--seeds", type=parse_seed_list, default=parse_seed_list("0,1,2"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--geometry-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--anchor-dropout", type=float, default=0.10)
    parser.add_argument("--device", default=None, help="For example: cuda, cuda:0, or cpu")
    parser.add_argument("--max-blocks", type=int, default=None, help="Debug option: evaluate only the first N blocks")
    parser.add_argument("--allow-api", action="store_true", help="Allow LLM API calls for missing anchor-cache entries")
    parser.add_argument("--manuscript", default=default_manuscript)
    parser.add_argument("--output-prefix", default=default_output)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch-size must be positive")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")

    manuscript_rows = parse_manuscript_open_set_table(args.manuscript)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)
    log_path = args.output_prefix + ".log"
    cold_results: Dict[str, Dict] = {}

    with open(log_path, "w", encoding="utf-8") as result_file:
        selected = [args.dataset] if args.dataset != "all" else ["Event2012", "Event2018"]
        for dataset_name in selected:
            cold_results[dataset_name] = evaluate_dataset(dataset_name, args, result_file)

    payload = {
        "description": "Strict cold-start RSAM: no historical labels and no Event Memory",
        "config": {
            "seeds": args.seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "temperature": args.temperature,
            "geometry_weight": args.geometry_weight,
            "consistency_weight": args.consistency_weight,
            "noise_std": args.noise_std,
            "anchor_dropout": args.anchor_dropout,
        },
        "manuscript_reference": manuscript_rows,
        "cold_start": cold_results,
        "cold_start_minus_full_rsam": {
            dataset: {
                metric: cold_results[dataset]["mean"][metric]
                - manuscript_rows["RSAM (Ours)"][dataset][index]
                for index, metric in enumerate(("NMI", "AMI", "ARI"))
            }
            for dataset in cold_results
        },
    }
    json_path = args.output_prefix + ".json"
    txt_path = args.output_prefix + ".txt"
    tex_path = args.output_prefix + ".tex"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    write_comparison_txt(txt_path, manuscript_rows, cold_results)
    write_comparison_latex(tex_path, manuscript_rows, cold_results)

    print(f"Detailed log: {log_path}")
    print(f"JSON results: {json_path}")
    print(f"Text table:   {txt_path}")
    print(f"LaTeX table:  {tex_path}")


if __name__ == "__main__":
    main()
