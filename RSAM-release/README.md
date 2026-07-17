# RSAM: Open-set Incremental Social Event Detection

This directory is an anonymous, release-oriented copy of the RSAM method and
its evaluation workflows. It contains no dataset files, cached LLM outputs,
model checkpoints, API credentials, private endpoints, absolute workspace
paths, author names, affiliations, or email addresses.

## Method pipeline

RSAM processes temporally ordered message blocks using the following stages:

1. **Sentence representation**: encode each message with the dataset-specific
   Sentence-BERT encoder.
2. **Semantic Anchor extraction**: use a temperature-zero LLM prompt to extract
   input-grounded, normalized event primitives and cache the JSON-list output.
3. **Residual-SA training**: learn a gated residual representation from the
   sentence and Anchor vectors using labels from the preceding temporal window.
4. **Candidate clustering**: generate fine-grained candidate groups with
   HDBSCAN, optionally using temporal grouping for multi-day blocks.
5. **Event Memory**: build rolling historical event prototypes from the
   preceding labeled blocks.
6. **Prototype-assisted merging**: rescue compatible noise points, associate
   candidate groups with historical prototypes, and merge compatible groups in
   the Residual-SA space.
7. **Incremental update and evaluation**: evaluate the current block before its
   labels become available for later historical updates.

## Included code

| File | Purpose |
|---|---|
| `src/main/main.py` | Anchor extraction, encoding, HDBSCAN, temporal grouping, and shared utilities |
| `src/main/compare_main_incremental.py` | Residual gated-fusion model and incremental training helpers |
| `src/main/compare_residual_sa_incremental.py` | Full RSAM, Event Memory, constrained merging, and ablations |
| `src/main/extract_anchors.py` | Reproducible Anchor pre-extraction and embedding-cache construction |
| `src/main/compare_coldstart_residual_sa.py` | Label-free cold-start evaluation |
| `src/main/run_rebuttal_joint_experiment.py` | Label budgets, memory ablation, robustness, timing, and diagnostics |
| `src/main/run_rebuttal_sensitivity_experiment.py` | Window and threshold sensitivity analysis |
| `src/main/compare_residual_sa_anchor_llms.py` | Anchor-LLM comparison workflow |
| `src/main/measure_anchor_llm_latency.py` | Uncached per-message LLM latency measurement |
| `src/main/select_anchor_qualitative_candidates.py` | Reproducible qualitative success/failure candidate selection |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set LLM credentials through environment variables. Never commit a populated
`.env` file. See `.env.example` for the supported variables.

## Data preparation

The datasets and pretrained embeddings are not included. Follow
[`data/README.md`](data/README.md) and place the prepared files under `data/`.
All paths used by the scripts are relative to this release directory.

## Reproduction workflow

Run commands from the release root.

### 1. Extract and cache semantic Anchors

```bash
python src/main/extract_anchors.py --dataset all --model llama3
```

### 2. Run full RSAM

```bash
python src/main/compare_residual_sa_incremental.py \
  --dataset all --mode open_set
```

### 3. Run cold-start evaluation

```bash
python src/main/compare_coldstart_residual_sa.py \
  --dataset all --seeds 0,1,2
```

### 4. Run joint label-budget and robustness analysis

```bash
python src/main/run_rebuttal_joint_experiment.py \
  --dataset all --seeds 0,1,2 --label-budgets 10,25,50,100
```

### 5. Run window and threshold sensitivity analysis

```bash
python src/main/run_rebuttal_sensitivity_experiment.py --dataset all
```

### 6. Measure uncached Anchor latency

```bash
python src/main/measure_anchor_llm_latency.py \
  --provider gpt4o-mini --samples-per-dataset 5
```

### 7. Select qualitative inspection cases

```bash
python src/main/select_anchor_qualitative_candidates.py
```

## Default settings

- Historical window: `w=3`
- Prototype threshold: `tau_proto=0.80`
- Noise-rescue threshold: `tau_noise=0.84`
- Residual merge threshold: `tau_merge=0.78`
- Residual-SA training: 30 epochs, Adam, learning rate `1e-3`
- Sentence encoders:
  - Event2012: `all-MiniLM-L6-v2`
  - Event2018: `distiluse-base-multilingual-cased-v1`

## Privacy and release checklist

Before publishing this directory:

1. Confirm that no `.env`, cache, checkpoint, log, dataset, or generated output
   has been added.
2. Run the sensitive-information scan described in `RELEASE_CHECKLIST.md`.
3. Select and add an explicit open-source license.
4. Verify dataset redistribution terms and link to the original data sources.
