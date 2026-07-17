"""Measure uncached per-message semantic-anchor generation latency."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import main as ssa
from config import (
    GPT4O_MINI_API_KEY,
    GPT4O_MINI_BASE_URL,
    GPT4O_MINI_MODEL,
    QWEN_CHAT_API_KEY,
    QWEN_CHAT_BASE_URL,
    QWEN_CHAT_MODEL,
)
from run_rebuttal_joint_experiment import DATASET_CONFIG


def load_samples(project_root: Path, dataset: str, count: int):
    cfg = DATASET_CONFIG[dataset]
    path = project_root / "data" / dataset / "open_set" / "1" / "1.npy"
    raw = np.load(path, allow_pickle=True)
    df = pd.DataFrame(raw, columns=cfg["columns"])
    if len(df) < count:
        raise ValueError(f"{dataset} contains only {len(df)} messages")
    indices = np.linspace(0, len(df) - 1, num=count, dtype=int)
    output = []
    for index in indices:
        row = df.iloc[int(index)]
        output.append({
            "dataset": dataset,
            "index": int(index),
            "text": str(row[cfg["text_col"]]),
            "hashtags": str(row[cfg["hashtags_col"]]) if cfg["hashtags_col"] in df else "",
            "mentions": str(row[cfg["mentions_col"]]) if cfg["mentions_col"] in df else "",
        })
    return output


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=("qwen", "gpt4o-mini"), default="qwen")
    parser.add_argument("--samples-per-dataset", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--output-prefix",
        default=os.path.join(os.path.dirname(__file__), "anchor_qwen_latency"),
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    samples = []
    for dataset in ("Event2012", "Event2018"):
        samples.extend(load_samples(project_root, dataset, args.samples_per_dataset))

    providers = {
        "qwen": (QWEN_CHAT_BASE_URL, QWEN_CHAT_API_KEY, QWEN_CHAT_MODEL),
        "gpt4o-mini": (GPT4O_MINI_BASE_URL, GPT4O_MINI_API_KEY, GPT4O_MINI_MODEL),
    }
    base_url, api_key, model = providers[args.provider]
    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=args.timeout,
        max_retries=0,
    )
    records = []
    for order, sample in enumerate(samples, start=1):
        start = time.perf_counter()
        error = None
        anchors = []
        try:
            anchors = ssa.extract_anchors_single(
                sample["text"],
                sample["hashtags"],
                sample["mentions"],
                client,
                model=model,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - start
        record = {
            "order": order,
            "dataset": sample["dataset"],
            "source_index": sample["index"],
            "seconds": float(elapsed),
            "anchor_count": len(anchors),
            "anchors": anchors,
            "error": error,
        }
        records.append(record)
        print(
            f"[{order}/{len(samples)}] {sample['dataset']} "
            f"seconds={elapsed:.3f} anchors={len(anchors)}",
            flush=True,
        )

    successful = [row for row in records if row["error"] is None]
    times = [row["seconds"] for row in successful]
    summary = {
        "model": model,
        "request_mode": "sequential uncached requests",
        "sample_count": len(records),
        "successful_count": len(successful),
        "failed_count": len(records) - len(successful),
        "mean_seconds": float(np.mean(times)) if times else None,
        "median_seconds": float(np.median(times)) if times else None,
        "p90_seconds": percentile(times, 90) if times else None,
        "min_seconds": float(np.min(times)) if times else None,
        "max_seconds": float(np.max(times)) if times else None,
    }
    payload = {"summary": summary, "records": records}

    json_path = args.output_prefix + ".json"
    txt_path = args.output_prefix + ".txt"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n\n")
        for row in records:
            handle.write(
                f"{row['order']:02d} {row['dataset']} "
                f"{row['seconds']:.3f}s anchors={row['anchor_count']} "
                f"error={row['error']}\n"
            )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"JSON: {json_path}")
    print(f"TXT:  {txt_path}")


if __name__ == "__main__":
    main()
