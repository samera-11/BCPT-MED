# BCPT-Med: Credal Bounded-Consensus Partial Transport for Imbalanced Medical Image Clustering

BCPT-Med is an offline-first framework for clustering imbalanced medical image collections with frozen complementary foundation encoders. It combines a cross-foundation consensus graph, an interval-valued **credal cluster marginal**, reliability-aware **partial optimal transport with rejection**, and manifold-aware anchoring.

The implementation follows the revised paper protocol: semantic labels are excluded from feature extraction, graph construction, optimization and learned-head selection. Labels are used for post-hoc evaluation; the locked configuration was selected using validation balanced accuracy across four cohorts, and public test sets had been examined in earlier development. The number of clusters, K, is assumed known from dataset metadata.

---

## Method overview

[![BCPT-Med methodology overview](figs/BCPT-Med_System_Model.png)](figs/BCPT-Med_System_Model.pdf)

BCPT-Med separates three decisions that are often conflated in imbalanced clustering:

- **Where accepted mass may go.** Independently trained DINOv2, BiomedCLIP and fused EMA teachers produce graph-smoothed prevalence estimates. The aligned source envelope and effective sample support define lower and upper bounds rather than a uniform or prematurely fixed marginal.
- **Which samples may contribute.** Predictive confidence, graph agreement and feature-dropout consistency determine reliability. Entropic partial transport operates within the batch-expanded interval constraints, with an explicit reject column; accepted mass remains in the loss without row renormalization.
- **Which trained partition may be returned.** Spectral augmentation and a shared spherical k-means anchor provide manifold information and decaying retention. The locked protocol reports only the noncollapsed learned EMA head; anchor fallback, anchor blending, selection gate, cross-view distillation and split–merge are disabled.

### End-to-end pipeline

```text
Unlabeled medical images
       ├── Frozen DINOv2 (768-D) ───────┐
       └── Frozen BiomedCLIP (512-D) ──┤
                                       ▼
                      Reciprocal consensus graph (k=20)
                          │                      │
                          ▼                      ▼
                Spectral augmentation     View-specific MLP heads
                          │                      │
                 Shared spherical anchor        │
                          │                      │
                          ▼                      ▼
                       Fused MLP + independent EMA teachers
                                       │
                              Graph-smoothed histograms
                                       ▼
                             Credal marginal [lower, upper]
                                       ▼
                      Interval-constrained partial OT + reject
                                       ▼
                         Student update + EMA teacher update
                                       ▼
                            Strict learned-only EMA argmax
```

---

## Main contributions

- **Cross-foundation credal marginal:** cluster-specific occupancy intervals reflect independently learned source disagreement and effective reliable sample size.
- **Interval-constrained partial transport:** the transport plan selects a feasible marginal and uses reliability-dependent rejection without renormalizing rejected mass into full pseudo-labels.
- **Manifold-aware anchoring:** spectral features and a shared anchor stabilize the learned MLP; strict learned-output validation prevents anchor substitution.
- **Controlled evaluation:** matched frozen features, a locked training budget, component and sensitivity controls, and a sample-disjoint OrganAMNIST confirmation.

---

## Repository layout

```text
BCPT-MED/
├── README.md
├── code/
│   ├── bcpt.py                         # Locked implementation (unchanged research source)
│   ├── BCPT_Med.py                     # Backward-compatible CLI entry point
│   ├── bcpt_remaining_experiments.py    # Ablation, sensitivity, calibration and baselines
│   ├── final_bcpt_generalization.py    # Sample-disjoint OrganAMNIST evaluation
│   └── locked_config.json              # Locked settings + hash of the repository source
├── figs/
│   ├── BCPT-Med_System_Model.pdf       # Revised manuscript system figure
│   └── BCPT-Med_System_Model.png       # README rendering of the same figure
├── data/                              # Paper table CSVs + earlier experiment artifacts
│   ├── locked_test_benchmark.csv
│   ├── heldout_organa.csv
│   ├── credal_diagnostics.csv
│   ├── credal_controls.csv
│   ├── transport_controls.csv
│   ├── anchor_controls.csv
│   ├── ablation.csv
│   ├── sensitivity.csv
│   └── extra_baselines.csv
└── graphs/                            # Figures for the revised locked study
    ├── fig02_benchmark.png           # ACC and BAcc across four test cohorts
    ├── fig03_ablation.png            # Changes from the locked model
    ├── fig04_sensitivity_delta.png   # Eight one-at-a-time sensitivity panels
    ├── fig04_sensitivity.png         # Duplicate of the delta figure
    ├── fig05_credal.png              # Matched marginal controls
    └── figS1_credal_diagnostics.png  # Four-cohort diagnostic summary
```

The plots in [`graphs/`](graphs/) visualize the revised study. The earlier PathMNIST/BloodMNIST five-head scaffold and stress-test CSVs are retained in [`data/`](data/) for provenance; their results are not combined with the locked evaluation below.

---

## Code tour

The revised experiment is implemented in [`code/bcpt.py`](code/bcpt.py). The original entry point, [`code/BCPT_Med.py`](code/BCPT_Med.py), forwards to the updated implementation.

| Code area | Main objects | Role |
|---|---|---|
| Data and encoders | `verify_local_dataset`, `load_medmnist_views`, `extract_encoder_view` | Loads existing 224px archives and frozen encoder features. |
| Multi-view graph | `cosine_knn`, `build_consensus_graph`, `compute_spectral_coordinates`, `build_augmented_features` | Reciprocal consensus connectivity and spectral augmentation. |
| Anchor initialization | `spherical_kmeans_labels`, `initialize_head_from_labels` | Shares the augmented anchor with the corresponding baseline. |
| Credal marginal | `source_prevalence_estimate`, `credal_interval_from_sources` | Native EMA histories, aligned source envelopes and sampling radius. |
| Partial transport | `interval_partial_sinkhorn` | Log-domain bounded partial transport with reject mass and constraint checks. |
| BCPT-Med head | `ClusterHead`, `BCPTConfig`, `train_one_candidate` | Student/EMA teachers and weighted losses. |
| Learned-only reporting | `select_bcpt_head` | Checks noncollapsed finite trained outputs without anchor substitution in the locked protocol. |
| Evaluation | `evaluate_clustering`, `run_transductive_dataset`, `nystrom_extend_spectral` | Hungarian-matched metrics, same-graph controls and inductive extension. |
| Orchestration | `bcpt_remaining_experiments.py`, `final_bcpt_generalization.py` | Matched variant runs and reference-only held-out prediction. |

---

## Installation

A CUDA-capable GPU is recommended. The reported runs used an NVIDIA RTX 4090 and PyTorch 2.1.2+cu121; exact numerical results can vary by environment, graph search backend and pretrained assets. Run all commands below from `code/`.

### 1. Create an environment

```bash
cd code
conda create -n bcpt-med python=3.11 -y
conda activate bcpt-med
```

### 2. Install PyTorch

Install PyTorch and torchvision for your operating system and CUDA configuration. For the recorded CUDA 12.1 setup:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install the remaining dependencies

```bash
pip install "numpy<2" pandas scipy scikit-learn pillow medmnist open_clip_torch timm faiss-cpu
```

The exact non-PyTorch dependency versions from the server were not recorded in the supplied logs. CPU execution is for debugging (`--allow-cpu`), not a replacement for the measured GPU protocol.

### Offline model assets

The implementation never downloads datasets or pretrained models automatically. Place official MedMNIST+ archives and pretrained encoder files in the following locations relative to `code/`:

```text
medmnist_data/
  bloodmnist_224.npz
  dermamnist_224.npz
  organamnist_224.npz
  tissuemnist_224.npz
model_cache/offline/
  dinov2/                         # Official DINOv2 source tree
  dinov2_vitb14_pretrain.pth
  open_clip_config.json           # BiomedCLIP config
  open_clip_pytorch_model.bin     # BiomedCLIP pretrained checkpoint
```

Expected assets are the [official DINOv2](https://github.com/facebookresearch/dinov2) ViT-B/14 and [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) image-tower checkpoint, and the [MedMNIST+](https://medmnist.com/) 224px archives. The code strictly loads visual checkpoint weights and caches extracted features under `bcpt_med_feature_cache/`. FAISS HNSW is used for large cohorts when installed; the fallback is exact chunked cosine search.

---

## Reproduce the locked benchmark

The paper protocol uses four complete official test cohorts, equal view weights, spectral weight 0.35, one MLP candidate, 60 epochs, batch size 512, five outer seeds, and no baseline substitution.

```bash
python -u bcpt.py --mode run \
  --datasets bloodmnist dermamnist tissuemnist organamnist \
  --split test --fused-head mlp --seeds 0,1,2,3,4 \
  --candidates 1 --epochs 60 --batch-size 512 \
  --fusion-mode fixed --dino-weight 0.5 --spectral-weight 0.35 \
  --lambda-xview 0.0 --prediction-mode selected \
  --no-baseline-candidates --no-split-merge \
  --experimental-tag paper_final_locked --results-dir results/final_paper_bcpt
```

The choices are held fixed across cohorts. Do not change them using the reported test ablation scores.

### Additional commands

**Verify numerical invariants:**

```bash
python bcpt.py --mode self-test
python bcpt_remaining_experiments.py --stage self-test
```

**Check offline resources and prepare features:**

```bash
python bcpt.py --mode check
python bcpt.py --mode prepare-features --split test
```

**Component, marginal and one-at-a-time sensitivity experiments:**

```bash
python -u bcpt_remaining_experiments.py --stage ablation --lock locked_config.json
python -u bcpt_remaining_experiments.py --stage calibration --lock locked_config.json
python -u bcpt_remaining_experiments.py --stage sensitivity --lock locked_config.json
```

**Additional frozen-feature baseline comparisons:**

```bash
python -u bcpt_remaining_experiments.py --stage baselines \
  --datasets bloodmnist dermamnist --lock locked_config.json
```

The runner can plan other controls (`--stage plan`), including controlled long-tail conditions. This does **not** mean these controls have been completed under the revised paper configuration. By default the matched control driver covers BloodMNIST, DermaMNIST and OrganAMNIST. The local lock stores the hash of the distributed `bcpt.py` and the reported parameters; the original server lock artifact was not supplied for byte-for-byte hash comparison.

### Sample-disjoint OrganAMNIST confirmation

The exact four recorded development index arrays are required to reproduce the reported held-out split. The reference uses arrays 2 and 3 (12,982 samples); the 8,597 held-out samples are the complement of all four disjoint arrays in the 34,561-image training archive. Supply the original arrays (each 6,491 indices), not randomly regenerated substitutes.

```bash
python -u final_bcpt_generalization.py --lock locked_config.json \
  --out results/final_paper_bcpt/inductive_holdout \
  --development-indices subset_0_indices.npy subset_1_indices.npy \
  subset_2_indices.npy subset_3_indices.npy
```

The original saved development index files are not included in this repository update. The portable driver accepts .npy indices or .npz files with an `indices` array and preserves the measured evaluation protocol. No held-out images enter reference fitting.

### Resume completed seeds

Keep the same source, locked parameters and output directory. The remaining-experiments driver stores job-level records; failed jobs are not substituted with anchors. Use `--retry-failed` only for a separately documented retry and preserve the original evidence.

---

## Output files

| File | Contents |
|---|---|
| `per_seed_results.csv` | Per-seed method metrics. |
| `predictions_and_eval_labels.npz` | Frozen predictions and evaluation-only labels. |
| `seed_diagnostics.json` | Training, selection and marginal diagnostics. |
| `run_manifest.csv` | Job status and failures from matched-control experiments. |
| `suite_config.json` | Locked-source hash and variant configuration. |
| `jobs/` | Per-dataset, condition, variant and seed records. |

Results below come from the revised study, not from recomputation of the earlier repository artifacts. The nine named CSVs in [`data/`](data/) contain the reported summary statistics rather than raw seed-level predictions. The figures provide a visual view of these same values; the tables are retained for exact numerical lookup.

---

## Main clean-set results

All methods use matched frozen DINOv2 ViT-B/14 and BiomedCLIP features and known K. Values are **percent (mean ± sample SD over five seeds)**. SKM denotes spherical k-means on the fused frozen features, SKM-A the spectral-augmented counterpart and shared anchor, and Spectral the same-graph spectral-kNN control. WR is worst-class recall.

### Locked four-cohort comparison

[![Accuracy and balanced accuracy of the four matched methods on BloodMNIST, DermaMNIST, OrganAMNIST and TissueMNIST](graphs/fig02_benchmark.png)](graphs/fig02_benchmark.png)

The paired groups of horizontal bars show overall clustering accuracy and class-balanced accuracy for each method. Labels are five-seed means; error bars show the sample SD. Zero SD for repeated deterministic or shared-anchor predictions does not imply zero population uncertainty.

BCPT-Med raises ACC relative to SKM-A on BloodMNIST (+1.11 pp), DermaMNIST (+1.50 pp) and OrganAMNIST (+0.71 pp); on TissueMNIST it loses 0.35 pp. The stronger unaugmented SKM result on BloodMNIST and graph-only result on OrganAMNIST show why the comparisons include both simpler controls. On DermaMNIST, BCPT-Med has the best ACC of the four methods, but not the best BAcc. The complete six-metric results are listed below.

**Data:** [`locked_test_benchmark.csv`](data/locked_test_benchmark.csv).

### BloodMNIST

| Method | ACC | NMI | ARI | Macro-F1 | BAcc | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SKM | 75.07 ± 0.00 | 64.36 ± 0.00 | 64.13 ± 0.00 | 69.22 ± 0.00 | 70.07 ± 0.00 | 7.38 ± 0.00 |
| SKM-A | 59.49 ± 0.00 | 61.74 ± 0.00 | 51.77 ± 0.00 | 56.82 ± 0.00 | 59.54 ± 0.00 | 4.65 ± 0.00 |
| Spectral | 59.28 ± 0.05 | 61.27 ± 0.05 | 51.44 ± 0.04 | 56.57 ± 0.05 | 59.29 ± 0.04 | 4.65 ± 0.23 |
| BCPT-Med | 60.60 ± 0.19 | 63.71 ± 0.13 | 52.94 ± 0.10 | 57.97 ± 0.14 | 60.87 ± 0.15 | 6.21 ± 0.28 |

BCPT-Med improves ACC over its matched augmented anchor by 1.11 percentage points, but unaugmented SKM remains stronger overall.

### DermaMNIST

| Method | ACC | NMI | ARI | Macro-F1 | BAcc | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SKM | 25.14 ± 0.00 | 11.83 ± 0.00 | 5.86 ± 0.00 | 17.89 ± 0.00 | 29.03 ± 0.00 | 4.35 ± 0.00 |
| SKM-A | 38.20 ± 0.00 | 15.85 ± 0.00 | 13.29 ± 0.00 | 23.00 ± 0.00 | 32.26 ± 0.00 | 21.36 ± 0.00 |
| Spectral | 38.30 ± 0.08 | 16.12 ± 0.06 | 13.08 ± 0.06 | 23.50 ± 0.05 | 35.17 ± 0.05 | 19.42 ± 0.00 |
| BCPT-Med | 39.70 ± 0.31 | 16.52 ± 0.14 | 14.30 ± 0.19 | 23.66 ± 0.19 | 32.06 ± 0.29 | 19.28 ± 1.24 |

BCPT-Med leads these four methods in ACC, NMI, ARI and Macro-F1 on DermaMNIST; spectral-kNN leads in BAcc, and SKM-A leads in WR.

### OrganAMNIST

| Method | ACC | NMI | ARI | Macro-F1 | BAcc | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SKM | 46.30 ± 0.00 | 54.61 ± 0.00 | 38.26 ± 0.00 | 42.65 ± 0.00 | 43.14 ± 0.00 | 0.51 ± 0.00 |
| SKM-A | 52.44 ± 0.00 | 65.34 ± 0.00 | 46.76 ± 0.00 | 46.22 ± 0.00 | 51.25 ± 0.00 | 0.00 ± 0.00 |
| Spectral | 63.36 ± 0.39 | 71.85 ± 0.70 | 52.57 ± 0.92 | 54.43 ± 0.10 | 59.38 ± 0.45 | 0.00 ± 0.00 |
| BCPT-Med | 53.15 ± 0.24 | 66.23 ± 0.30 | 47.66 ± 0.30 | 46.79 ± 0.29 | 51.75 ± 0.18 | 0.00 ± 0.00 |

The learned head improves on its matched anchor, while spectral clustering remains stronger and worst-class recall is zero.

### TissueMNIST

| Method | ACC | NMI | ARI | Macro-F1 | BAcc | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SKM | 30.41 ± 0.00 | 14.32 ± 0.00 | 10.30 ± 0.00 | 25.21 ± 0.00 | 27.73 ± 0.00 | 5.64 ± 0.00 |
| SKM-A | 33.09 ± 0.00 | 16.20 ± 0.00 | 12.84 ± 0.00 | 24.98 ± 0.00 | 28.90 ± 0.00 | 4.79 ± 0.00 |
| Spectral | 33.16 ± 0.04 | 15.45 ± 0.01 | 12.02 ± 0.03 | 23.48 ± 0.05 | 25.03 ± 0.05 | 0.72 ± 0.06 |
| BCPT-Med | 32.74 ± 0.32 | 16.29 ± 0.06 | 12.12 ± 0.38 | 24.87 ± 0.68 | 28.35 ± 2.19 | 3.67 ± 1.59 |

The learned head loses 0.35 ACC points relative to the augmented anchor. This fourth cohort is retained as a counterexample.

---

## Sample-disjoint OrganAMNIST results

The reference model fits only 12,982 unlabeled training images; Nyström extension assigns 8,597 held-out images without refitting. Mean ± sample SD in percent, five seeds.

| Method | ACC | NMI | ARI | Macro-F1 | BAcc | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SKM | 58.19 ± 0.00 | 63.47 ± 0.00 | 49.35 ± 0.00 | 55.70 ± 0.00 | 55.93 ± 0.00 | 0.00 ± 0.00 |
| Spectral (Nyström) | 67.60 ± 0.02 | 71.58 ± 0.04 | 61.87 ± 0.01 | 57.36 ± 0.04 | 60.41 ± 0.03 | 0.00 ± 0.00 |
| SKM-A | 71.48 ± 0.00 | 71.88 ± 0.00 | 65.90 ± 0.00 | 64.84 ± 0.00 | 68.08 ± 0.00 | 0.00 ± 0.00 |
| BCPT-Med | 72.03 ± 0.09 | 73.43 ± 0.14 | 66.71 ± 0.12 | 65.58 ± 0.11 | 69.02 ± 0.09 | 0.00 ± 0.00 |

BCPT-Med improves each of the five global metrics over its matched anchor in all five seeds. Paired mean gains are +0.549 ACC, +1.551 NMI, +0.813 ARI, +0.741 Macro-F1 and +0.938 BAcc percentage points. Worst-class recall remains zero.

---

## Controlled long-tail results

Controlled long-tail comparisons under the locked protocol remain unmeasured. The earlier stress-test summaries in `data/` belong to a different protocol and should not be interpreted as results for the locked model.

---

## Component analysis

### Credal marginal diagnostics

Five-seed means. Width and containment are fractions; L1 is post-hoc marginal error after Hungarian matching.

[![Supplementary credal diagnostics: interval width, effective sample support, containment and marginal L1 error](graphs/figS1_credal_diagnostics.png)](graphs/figS1_credal_diagnostics.png)

The four panels give an overview of the final locked marginal estimates. DermaMNIST has the widest intervals (0.2002) and the largest observed containment fraction (0.7429), whereas TissueMNIST contains only 0.25 of the matched marginal components. BloodMNIST has the largest L1 error despite relatively wide bounds. Interval width and actual marginal accuracy therefore need to be considered separately; the plot does not establish calibrated uncertainty or full marginal containment. Only the available means are shown.

**Data:** [`credal_diagnostics.csv`](data/credal_diagnostics.csv).

| Cohort | Width | n_eff | Containment | L1 error |
| --- | ---: | ---: | ---: | ---: |
| BloodMNIST | 0.1766 | 2583.92 | 0.6250 | 1.0234 |
| DermaMNIST | 0.2002 | 1533.52 | 0.7429 | 0.6680 |
| OrganAMNIST | 0.0628 | 15565.72 | 0.6727 | 0.2444 |
| TissueMNIST | 0.0622 | 11496.87 | 0.2500 | 0.4952 |

### Matched marginal controls

Mean ± sample SD where reported; OrganAMNIST point marginal uses four completed seeds. Containment is an empirical component-wise diagnostic, not confidence-interval coverage.

[![Comparison of the locked credal marginal, point marginal and shared-teacher marginal](graphs/fig05_credal.png)](graphs/fig05_credal.png)

The figure separates the effect of representing prevalence as an interval from the effect of using independent sources:

- **Interval width and containment (a–b).** Point marginals have no interval width, and their measured containment is zero. The locked envelope is broader and contains more semantic marginal components in these runs.
- **Marginal error and source disagreement (c–d).** Shared-teacher estimates have narrower spread, but this is not consistently associated with better prevalence estimates. For example, shared-teacher BloodMNIST has lower L1 error than the locked envelope, even though its containment is lower.

Error bars appear only where a nonzero sample SD is reported; a missing bar does not necessarily mean identical seed outcomes. † marks the OrganAMNIST point control (four completed seeds). Other means use five seeds.

**Data:** [`credal_controls.csv`](data/credal_controls.csv).

| Cohort | Marginal | Width | Containment | L1 error | Spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| BloodMNIST | Locked | 0.1766 ± 0.0019 | 0.6250 ± 0.0000 | 1.0234 ± 0.0616 | 0.1599 ± 0.0022 |
| BloodMNIST | Point | 0.0000 | 0.0000 | 1.0444 ± 0.0648 | 0.1426 ± 0.0022 |
| BloodMNIST | Shared teacher | 0.0267 | 0.2500 | 0.3883 ± 0.0028 | 0.0025 |
| DermaMNIST | Locked | 0.2002 ± 0.0300 | 0.7429 ± 0.1863 | 0.6680 ± 0.2003 | 0.1701 ± 0.0319 |
| DermaMNIST | Point | 0.0000 | 0.0000 | 0.6651 ± 0.2151 | 0.1613 ± 0.0353 |
| DermaMNIST | Shared teacher | 0.0380 ± 0.0001 | 0.0000 | 0.7766 ± 0.0039 | 0.0038 ± 0.0001 |
| OrganAMNIST | Locked | 0.0628 ± 0.0035 | 0.6727 ± 0.0813 | 0.2444 ± 0.0262 | 0.0538 ± 0.0035 |
| OrganAMNIST | Point | 0.0000 | 0.0000 | 0.2194 ± 0.0172 | 0.0430 ± 0.0019 |
| OrganAMNIST | Shared teacher | 0.0090 | 0.0909 | 0.4265 ± 0.0223 | 0.0003 |

### Matched transport controls

ACC / BAcc / WR (%). The OrganAMNIST point-marginal result uses four seeds.

| Variant | BloodMNIST | DermaMNIST | OrganAMNIST |
| --- | ---: | ---: | ---: |
| Locked interval transport | 60.60 / 60.87 / 6.21 | 39.70 / 32.06 / 19.28 | 53.15 / 51.75 / 0.00 |
| Midpoint projection | 58.90 / 58.42 / 0.61 | 40.49 / 32.56 / 18.25 | 53.13 / 51.81 / 0.00 |
| Point marginal | 58.54 / 57.80 / 0.26 | 40.70 / 32.22 / 17.86 | 52.80 / 51.48 / 0.00 |
| Without rejection | 60.58 / 61.20 / 4.92 | 39.56 / 32.39 / 19.00 | 53.44 / 52.06 / 0.00 |
| Constant reject cost | 60.69 / 60.94 / 6.19 | 39.78 / 32.20 / 19.48 | 53.23 / 51.75 / 0.00 |

### Matched input and anchor controls

ACC / BAcc / WR / rare-class recall (%). BloodMNIST without anchor retention uses four completed seeds.

| Variant | BloodMNIST | DermaMNIST | OrganAMNIST |
| --- | ---: | ---: | ---: |
| Locked BCPT-Med | 60.60 / 60.87 / 6.21 / 90.86 | 39.70 / 32.06 / 19.28 / 26.09 | 53.15 / 51.75 / 0.00 / 80.87 |
| Without spectral input | 78.95 / 73.08 / 2.87 / 93.50 | 27.66 / 24.86 / 5.72 / 13.04 | 48.22 / 45.17 / 0.00 / 11.48 |
| Without anchor retention | 59.56 / 61.40 / 2.98 / 90.54 | 43.23 / 31.48 / 14.55 / 26.09 | 54.51 / 52.34 / 0.00 / 82.96 |
| With split–merge | 60.60 / 60.87 / 6.21 / 90.86 | 39.70 / 32.06 / 19.28 / 26.09 | 51.72 / 48.87 / 0.00 / 80.84 |

### Component comparisons

ACC / BAcc / WR (%). † denotes a conditional mean over four successful seeds (BloodMNIST without anchor retention, OrganAMNIST point marginal). Failed runs are not replaced by the anchor. Split–merge is an add-back, not a component in the locked model.

[![Ablation heatmaps of changes in ACC, balanced accuracy and worst-class recall](graphs/fig03_ablation.png)](graphs/fig03_ablation.png)

The heatmaps use one shared color scale: blue cells indicate higher variant means, red cells lower variant means, and near-white cells small or zero changes. Each cell gives the variant mean minus the corresponding cohort's locked mean (percentage points). Positive values therefore favor the control rather than BCPT-Med.

- The point marginal and midpoint controls reduce BloodMNIST ACC and WR, while their DermaMNIST ACC is slightly higher than the locked model's.
- Removing spectral input increases BloodMNIST ACC by 18.35 pp but reduces it by 12.04 pp on DermaMNIST and 4.93 pp on OrganAMNIST; the usefulness of the graph-derived features depends on the cohort.
- Restoring split–merge leaves BloodMNIST and DermaMNIST unchanged in these summaries but lowers OrganAMNIST ACC and BAcc.

The quality-gate add-back was not measured and has no row in this plot. Cells marked † use only the four completed runs, as in the table below.

**Data:** [`ablation.csv`](data/ablation.csv).

| Variant | BloodMNIST | DermaMNIST | OrganAMNIST |
| --- | ---: | ---: | ---: |
| Locked BCPT-Med | 60.60 / 60.87 / 6.21 | 39.70 / 32.06 / 19.28 | 53.15 / 51.75 / 0.00 |
| Point marginal | 58.54 / 57.80 / 0.26 | 40.70 / 32.22 / 17.86 | 52.80 / 51.48 / 0.00 † |
| Shared-teacher interval | 60.39 / 60.83 / 5.41 | 39.79 / 32.07 / 19.03 | 53.24 / 51.82 / 0.00 |
| Midpoint-projected transport | 58.90 / 58.42 / 0.61 | 40.49 / 32.56 / 18.25 | 53.13 / 51.81 / 0.00 |
| Without rejection | 60.58 / 61.20 / 4.92 | 39.56 / 32.39 / 19.00 | 53.44 / 52.06 / 0.00 |
| Constant reject cost | 60.69 / 60.94 / 6.19 | 39.78 / 32.20 / 19.48 | 53.23 / 51.75 / 0.00 |
| Without spectral input | 78.95 / 73.08 / 2.87 | 27.66 / 24.86 / 5.72 | 48.22 / 45.17 / 0.00 |
| Without anchor retention | 59.56 / 61.40 / 2.98 † | 43.23 / 31.48 / 14.55 | 54.51 / 52.34 / 0.00 |
| With split–merge | 60.60 / 60.87 / 6.21 | 39.70 / 32.06 / 19.28 | 51.72 / 48.87 / 0.00 |

Removing spectral input raises BloodMNIST ACC to 78.95%, but reduces DermaMNIST and OrganAMNIST ACC. These test outcomes motivate a future validation-only or label-free representation criterion; they do not justify retuning the locked benchmark.

---

## Hyperparameter sensitivity

ACC (%), mean ± sample SD across five seeds, except † four completed seeds on DermaMNIST and ‡ two on OrganAMNIST. The implementation's default minimum credal radius is 0.02/K; interval-margin variants below correspond to the driver's minimum-radius-fraction settings.

[![One-at-a-time sensitivity of eight hyperparameters relative to the locked ACC](graphs/fig04_sensitivity_delta.png)](graphs/fig04_sensitivity_delta.png)

Each panel varies one setting while keeping the other locked choices fixed. The vertical axis reports the difference between a variant's mean ACC and its cohort's locked mean, in percentage points. The shaded region identifies the reference setting; the error bars are SDs of the original ACC measurements, not of paired changes.

The largest responses occur for neighborhood size and spectral weight: k=30 gives 80.40% ACC on BloodMNIST and 68.49% on OrganAMNIST, and increasing spectral weight to 0.70 gives 63.56% on OrganAMNIST. The smaller changes in prior exponent, teacher half-life, transport regularization, accepted mass and minimum-radius fraction suggest less sensitivity within the tested ranges. These are descriptive test controls, not a new configuration selection.

† DermaMNIST at ε=0.04 uses four completed seeds; ‡ OrganAMNIST at minimum-radius fraction 0.04 uses two. The remaining plotted means use five seeds.

**Data:** [`sensitivity.csv`](data/sensitivity.csv).

| Variant | BloodMNIST | DermaMNIST | OrganAMNIST |
| --- | ---: | ---: | ---: |
| Locked reference | 60.60 ± 0.19 | 39.70 ± 0.31 | 53.15 ± 0.24 |
| k=10 | 66.02 ± 0.16 | 32.89 ± 4.79 | 63.49 ± 0.09 |
| k=30 | 80.40 ± 0.12 | 39.08 ± 0.48 | 68.49 ± 0.08 |
| Spectral dim K−1 | 63.37 ± 0.12 | 39.18 ± 0.26 | 52.66 ± 0.30 |
| Spectral weight 0.15 | 60.02 ± 0.19 | 39.79 ± 0.67 | 54.41 ± 0.31 |
| Spectral weight 0.70 | 63.27 ± 0.07 | 39.61 ± 0.33 | 63.56 ± 0.20 |
| β=0.90 | 61.47 ± 0.45 | 39.65 ± 0.39 | 53.16 ± 0.39 |
| EMA half-life 2 | 61.11 ± 0.25 | 39.39 ± 0.55 | 53.17 ± 0.39 |
| EMA half-life 10 | 60.56 ± 0.32 | 39.89 ± 0.75 | 53.22 ± 0.19 |
| ε=0.04 | 60.65 ± 0.22 | 39.78 ± 0.27 † | 53.19 ± 0.25 |
| ε=0.10 | 60.62 ± 0.17 | 39.72 ± 0.37 | 53.20 ± 0.18 |
| ρ_end=0.85 | 60.71 ± 0.16 | 39.81 ± 0.48 | 53.07 ± 0.21 |
| ρ_end=0.99 | 60.65 ± 0.18 | 39.67 ± 0.36 | 53.21 ± 0.23 |
| Interval margin 0.01 | 60.60 ± 0.19 | 39.70 ± 0.31 | 53.15 ± 0.24 |
| Interval margin 0.04 | 60.60 ± 0.19 | 39.70 ± 0.31 | 53.35 ± 0.29 ‡ |

The locked reference remains unchanged; retuning would require a new validation protocol.

---

## Additional baseline comparisons

Frozen-feature baselines logged under the locked protocol (ACC %, mean ± sample SD, five seeds). SCAN-FS is a controlled feature-space adaptation, not the original end-to-end SCAN pipeline.

| Method | BloodMNIST | DermaMNIST |
| --- | ---: | ---: |
| Spherical k-means | 75.07 ± 0.00 | 25.14 ± 0.00 |
| Euclidean k-means (augmented) | 59.63 ± 0.43 | 38.17 ± 0.08 |
| Diagonal GMM (augmented) | 61.50 ± 4.79 | 30.96 ± 1.12 |
| Minibatch k-means (augmented) | 59.95 ± 1.91 | 38.06 ± 0.32 |
| SCAN-FS (augmented) | 64.96 ± 3.56 | 25.79 ± 0.69 |

---

## Metrics

- **ACC:** one-to-one Hungarian-matched clustering accuracy.
- **NMI:** normalized mutual information; permutation invariant.
- **ARI:** adjusted Rand index; permutation invariant.
- **Macro-F1:** mean class F1 after the same mapping as ACC.
- **Balanced ACC (BAcc):** mean class recall after Hungarian matching.
- **Worst-class recall (WR):** minimum semantic-class recall; rare-class recall uses the least frequent class.
- **Occupied clusters:** predicted cluster IDs with at least one assigned sample. Occupancy does not guarantee semantic class recovery.

Hungarian matching and semantic labels are evaluation-only operations for the clustering fit.

---

## Scope and limitations

In the four-cohort known-K frozen-feature benchmark, BCPT-Med improves ACC over the matched augmented anchor on BloodMNIST, DermaMNIST and OrganAMNIST but not TissueMNIST; several simpler baselines are stronger. These are locked re-evaluations after earlier test inspection. Configuration selection used validation labels, while model fitting is unsupervised.

Credal containment is descriptive rather than calibrated. The holdout confirms within-archive sample-disjoint assignment, not patient-independent or external-site generalization. OrganAMNIST retains zero worst-class recall despite occupied clusters. Quality-gate add-back, controlled long-tail experiments, weak-anchor stress tests, alternative encoders and inductive tests on other cohorts remain unmeasured under this protocol.

---

## Reproducibility notes

- The paper uses 60 epochs, batch size 512, outer seeds 0–4, one MLP candidate and AdamW (learning rate 0.001, weight decay 0.0001).
- DINOv2/BiomedCLIP features are cached and reused; graph k=20, spectral dimension K and spectral weight 0.35 are fixed.
- Anchor seed = 40000 + outer seed; candidate seed = 10007 × outer seed + 17.
- Teacher EMA half-life is five epochs. The accepted transport fraction increases from 0.35 to 0.95.
- The strict learned-only output check does not silently substitute an anchor for a failed trained head.
- With five paired seeds, five same-direction wins are not alone evidence of conventional two-sided p < 0.05 significance.
- The original saved development indices and complete environment lock are required for exact numerical reproduction of the reported held-out experiment.
