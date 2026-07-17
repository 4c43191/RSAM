# Dataset layout

The datasets are not redistributed in this repository. Obtain Event2012 and
Event2018 from their original sources and preprocess them into the following
layout:

```text
data/
├── Event2012/
│   ├── closed_set/
│   │   ├── data.npy
│   │   ├── SBERT_embeddings.pkl
│   │   └── split_indices.pkl
│   └── open_set/
│       ├── 0/0.npy
│       ├── 0/SBERT_embeddings.pkl
│       └── ...
└── Event2018/
    ├── closed_set/
    └── open_set/
```

For every open-set block `k`, place `k.npy` and `SBERT_embeddings.pkl` under
`open_set/k/`. Event2012 uses blocks M0--M21 and Event2018 uses M0--M16.

The released code expects the same columns used by the original temporal
benchmarks. The exact column lists are defined in
`src/main/compare_coldstart_residual_sa.py` and
`src/main/compare_residual_sa_incremental.py`.
