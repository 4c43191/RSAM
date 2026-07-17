"""Select reproducible candidates for qualitative semantic-anchor inspection."""

from __future__ import annotations

import json
import os
import re
import sys
from difflib import SequenceMatcher
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import main as ssa
import compare_residual_sa_incremental as rsam
from run_rebuttal_joint_experiment import DATASET_CONFIG


def normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def grounded(anchor, source):
    words = normalize(anchor).split()
    source_words = set(normalize(source).split())
    return bool(words) and all(word in source_words for word in words)


def load_rows(project_root: Path, dataset: str):
    cfg = DATASET_CONFIG[dataset]
    cache_path = Path(ssa.CACHE_DIR) / f"{dataset}_anchors_{rsam.ANCHOR_LLM_TAG}.json"
    cache = ssa.load_anchor_cache(str(cache_path))
    rows = []
    for block in range(cfg["num_blocks"] + 1):
        path = project_root / "data" / dataset / "open_set" / str(block) / f"{block}.npy"
        if not path.exists():
            continue
        raw = np.load(path, allow_pickle=True)
        df = pd.DataFrame(raw, columns=cfg["columns"])
        for local_index, row in df.iterrows():
            text = str(row[cfg["text_col"]])
            processed = ssa.preprocess_sentence(text)
            anchors = cache.get(ssa.make_cache_key(processed), [])
            hashtags = row[cfg["hashtags_col"]] if cfg["hashtags_col"] in df else []
            mentions = row[cfg["mentions_col"]] if cfg["mentions_col"] in df else []
            source = f"{text} {hashtags} {mentions}"
            grounding = [grounded(anchor, source) for anchor in anchors]
            event_col = cfg["event_id_col"]
            event_id = row.iloc[event_col] if isinstance(event_col, int) else row[event_col]
            rows.append({
                "dataset": dataset,
                "block": block,
                "local_index": int(local_index),
                "event_id": str(event_id),
                "text": text,
                "hashtags": str(hashtags),
                "mentions": str(mentions),
                "anchors": anchors,
                "grounded_count": int(sum(grounding)),
                "anchor_count": len(anchors),
                "grounding_ratio": float(sum(grounding) / len(anchors)) if anchors else 0.0,
            })
    return rows


def same_event_pairs(rows, limit=80):
    by_event = defaultdict(list)
    for row in rows:
        if 2 <= row["anchor_count"] <= 6 and row["grounding_ratio"] >= 0.75:
            by_event[row["event_id"]].append(row)
    candidates = []
    for event_id, group in by_event.items():
        group = sorted(group, key=lambda row: (-row["grounding_ratio"], -row["anchor_count"]))[:50]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group[i], group[j]
                shared = sorted(set(left["anchors"]) & set(right["anchors"]))
                if not shared or normalize(left["text"]) == normalize(right["text"]):
                    continue
                text_similarity = SequenceMatcher(
                    None, normalize(left["text"]), normalize(right["text"])
                ).ratio()
                if text_similarity >= 0.9:
                    continue
                candidates.append({
                    "event_id": event_id,
                    "shared_anchors": shared,
                    "left": left,
                    "right": right,
                    "text_similarity": text_similarity,
                    "score": (
                        2.0 * len(shared)
                        + 3.0 * (1.0 - text_similarity)
                        + 0.1 * (left["anchor_count"] + right["anchor_count"])
                    ),
                })
    return sorted(candidates, key=lambda item: -item["score"])[:limit]


def shared_anchor_different_event_pairs(rows, limit=60):
    by_anchor = defaultdict(list)
    for row in rows:
        if 2 <= row["anchor_count"] <= 6 and row["grounding_ratio"] >= 0.75:
            for anchor in set(row["anchors"]):
                by_anchor[anchor].append(row)
    candidates = []
    for anchor, group in by_anchor.items():
        group = group[:50]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group[i], group[j]
                if left["event_id"] == right["event_id"]:
                    continue
                left_unique = sorted(set(left["anchors"]) - {anchor})
                right_unique = sorted(set(right["anchors"]) - {anchor})
                if not left_unique or not right_unique:
                    continue
                candidates.append({
                    "shared_anchor": anchor,
                    "left_unique": left_unique,
                    "right_unique": right_unique,
                    "left": left,
                    "right": right,
                    "score": len(left_unique) + len(right_unique),
                })
    return sorted(candidates, key=lambda item: -item["score"])[:limit]


def individual_candidates(rows, limit=50):
    good = [
        row for row in rows
        if 3 <= row["anchor_count"] <= 6 and row["grounding_ratio"] == 1.0
    ]
    good = sorted(good, key=lambda row: (-row["anchor_count"], len(row["text"])))[:limit]
    failures = [
        row for row in rows
        if (row["anchor_count"] == 0 and len(row["text"]) > 40)
        or (row["anchor_count"] >= 2 and row["grounding_ratio"] <= 0.5)
    ]
    failures = sorted(
        failures,
        key=lambda row: (row["grounding_ratio"], -len(row["text"])),
    )[:limit]
    return good, failures


def main():
    project_root = Path(__file__).resolve().parents[2]
    payload = {}
    for dataset in ("Event2012", "Event2018"):
        rows = load_rows(project_root, dataset)
        good, failures = individual_candidates(rows)
        payload[dataset] = {
            "same_event_pairs": same_event_pairs(rows),
            "shared_anchor_different_event_pairs": shared_anchor_different_event_pairs(rows),
            "individual_grounded_examples": good,
            "failure_candidates": failures,
        }
    output = Path(__file__).with_name("anchor_qualitative_candidates.json")
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(output)


if __name__ == "__main__":
    main()
