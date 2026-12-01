# ProBio-FusePU

**Reproducible genome-to-evidence-proxy prediction using DNABERT-S, canonical 6-mers, and confidence-weighted PU learning.**

This repository releases **only one final prediction ensemble**, reconstructed from the historical exploratory **v12 `KmerQuartet_Cost115__SG`** recipe. It intentionally omits obsolete experiments and alternative-model searches. Training data, paths, and program entry points are organized for GitHub distribution.

> **Scientific scope:** The prediction target is **documented evidence of probiotic-related properties**, operationalized as `real_score >= 1`. The 669 remaining strains are **unlabeled / non-positive evidence cases**, *not* microbiologically verified negative strains. The 426-strain development holdout was viewed repeatedly during earlier model development (v2–v14). Its observed statistics are exploratory and must not be presented as an untouched independent validation result.

## Directory layout

```text
ProBio-FusePU/
├── configuration.py         # relative paths, feature and model settings
├── model.py                 # final 5-component ensemble only
├── features.py              # DNABERT-S & canonical 6-mer feature extraction
├── data_utils.py            # phenotype data, identity and group-safe split
├── metrics.py               # eight metrics; v12 SG threshold selection
├── train.py                 # 3 × 5 OOF, final train fit, model saving
├── test.py                  # evaluate model with training-locked threshold
├── download_model.py        # OPTIONAL explicit DNABERT-S checkpoint download
├── requirement.txt          # pip dependencies (requested filename)
├── requirements.txt         # conventional pip alias, identical contents
├── README.md
├── DATA_SHA256.txt          # checksums for the two unmodified user CSV inputs
├── data/
│   ├── features_data.csv           # provided 1,422-row phenotype/evidence labels
│   ├── features_data_meta.csv      # provided 1,422-row strain metadata
│   ├── sequence/                  # YOU MUST UPLOAD real genome FASTA files
│   └── feature_cache/             # lazily generated genomic features
├── DNABERT-S/                     # YOUR manually supplied DNABERT-S model files
│   ├── README.md                   # where to place config/tokenizer/weights
│   └── .gitkeep                    # makes the directory available in Git
├── cache/oof/                      # lazily generated repeated OOF cache
├── outputs/
│   ├── models/                    # saved trained .joblib bundle
│   └── results/                   # OOF, development scores, plots, manifests
└── tests/
    ├── test_pipeline.py           # dataset/split and synthetic model smoke tests
    └── test_cache.py              # cache hits and checkpoint-invalidation tests
```

All code paths use `Path(__file__).resolve().parent` or are relative to the repository. There are no fixed `C:` / `D:` / `G:` drive paths. The two CSV files were copied **without editing their values**.

## Data and evidence label

| Data item | Provided records |
|---|---:|
| Total strains | **1,422** |
| Distinct species | **174** |
| `Genome_Source=local_rar` | **861** |
| `Genome_Source=ncbi_download` | **561** |
| `Strain_Class=literature_evidenced` | **819** |
| `Strain_Class=presumed_negative_pool` | **603** |
| `real_score >= 1` (P, evidence positive) | **753** |
| `real_score < 1` (U, unlabeled/non-positive) | **669** |
| Development cohort | **426**, 226 P / 200 U (original split) |
| Training cohort | **996**, 527 P / 469 U (original split) |

**Critical paper/source discrepancy:** `features_data.csv` is the **authoritative source for the seven probiotic property columns**: `acid_resistance`, `bile_resistance`, `adhesion`, `antimicrobial`, `immunomodulatory`, `antioxidant`, and `antiproliferative`, plus support columns and `real_score`. The supplied research framework DOCX lists **seven different clinical outcome categories** (AAD, IBS, lactose intolerance, colic/eczema, NEC, acute infectious diarrhea, infection risk). **These two seven-item lists are not interchangeable.** This repository follows the **seven CSV property columns only**, and predicts the supplied `real_score>=1` target. It does not convert or claim the clinical-outcome labels. The original `real_score` is preserved rather than recomputed from seven binary columns; its full evidence-scoring provenance must be disclosed before publication.

**Seven probiotic-related properties in the uploaded CSV (positive-label counts):**

| Exact CSV column | Chinese description | Recorded positive (1) |
|---|---|---:|
| `acid_resistance` | 耐酸特性 | 350 |
| `bile_resistance` | 耐胆盐特性 | 389 |
| `adhesion` | 黏附特性 | 299 |
| `antimicrobial` | 抑菌特性 | 424 |
| `immunomodulatory` | 免疫调节特性 | 249 |
| `antioxidant` | 抗氧化特性 | 106 |
| `antiproliferative` | 抗增殖特性 | 36 |

These are **original CSV values**, not seven separate model outputs. Zero
values should not automatically be interpreted as experimentally proven absence
of a property. Seven corresponding `*_support` columns are retained as supplied,
but **not** fed as predictor features. `real_score` is used as given and is
**not** naively reconstructed from binary phenotype sums.

`Strain_Class` is used for *descriptive provenance analysis only*, not as an input to the genomic classifiers. Nevertheless, a **source-only** classifier attains train ROC-AUC about **0.95**, reflecting strong source-label confounding. This must be acknowledged in any manuscript.

## Installation

Recommended: Python 3.10 or 3.11; adequate RAM and, for embedding, a compatible PyTorch GPU (CPU execution is possible but slow).

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

The `requirement.txt` covers the Python dependencies. **Hardware-specific GPU/CUDA runtime, NVIDIA drivers and some custom DNABERT-S code dependencies can still require platform-dependent setup.** The official Hugging Face DNABERT-S model uses `trust_remote_code=True`; only use code/checkpoints you trust. The model is **not included** in this ZIP (weights are large), and can be obtained from https://huggingface.co/zhihan1996/DNABERT-S. **You upload the complete checkpoint into `DNABERT-S/` yourself; training never downloads it automatically.** Optional explicit download:

```bash
python download_model.py
```

## Genome upload (required for actual training)

Place 1,422 original genomic sequence files under `data/sequence/`, recursively if preferred, such that each metadata `genome_file` value matches an existing `.fna`, `.fa`, `.fasta`, or gzip-compressed equivalent. The original files were **not provided with this task**, so training on actual data will show a clear missing-FASTA error until they are uploaded. No synthetic genomes are supplied in this repository.

Feature construction follows the v12 implementation:

1. Per strain, deterministically select at most **64** nonoverlapping **2,000 bp** windows using strain-ID-seeded sampling; reject windows with excessive ambiguous bases.
2. Encode windows using the official pre-trained **DNABERT-S**; pool token embeddings within windows, L2-normalize window embeddings, then take genome-level **mean / max / standard deviation**: **2,304 features**.
3. Count **reverse-complement-canonical 6-mers** over the full genome: **2,080 features**, transform the frequencies using `log(x + 1e-9)` followed by row-wise CLR centering.
4. Concatenate to an **N × 4,384** matrix. Fold-specific standardizers and block scaling are fit **on training folds only**.
5. Cache per-strain DNABERT-S embeddings under `data/feature_cache/dnabert/`,
   per-strain 6-mer features under `data/feature_cache/kmer/`, and the complete
   joined feature matrix under `data/feature_cache/features_all.npz`.
   **Cache fingerprints include the genome file, extraction settings, and local
   DNABERT-S model metadata (config/tokenizer/custom source/weights).** Updating
   model weights invalidates embeddings and the combined matrix but **reuses
   unchanged 6-mer caches**. Updating a genome invalidates both features for
   that strain. Caches can always be deleted to force re-extraction.
6. Raw train-fold OOF predictions are cached independently in `cache/oof/`.
   OOF keys include the source-code fingerprint, feature matrix, fold indices,
   targets and scikit-learn version. The OOF cache is reused in training but
   **never replaces the final fitted `.joblib` model**. The model is rebuilt and
   verified after each training run.

Important: this source code mirrors the historical v12 handling of multiple FASTA contigs by joining sequences; do not reinterpret 6-mers as strictly contig-aware without changing the corresponding feature-extraction protocol.

## Train and test

From the repository root:

```bash
python train.py
python test.py
```

`train.py` reconstructs the original **assembly-root grouped 70:30 development split**, with a legacy stratified-random split attempted first and group-safe fallback when it crosses assembly groups. It performs **3 × 5 group-aware out-of-fold training** on the 996-strain training portion. Calibration (identity versus OOF-cross-fitted Platt) and the **SG sensitivity-guard decision threshold** are selected using **training labels only**. Five estimators are refit using training data and saved as `outputs/models/ProBio-FusePU_best.joblib`.

`test.py` loads that exact bundle, checks that both CSV input files have not changed, and **does not refit, search models, or retune the threshold**. It exports scores and eight evaluation metrics on the 426-strain **reused development holdout**.

Output files:

| File | Content |
|---|---|
| `outputs/results/01_split_manifest.csv` | Identifiers, provenance, leakage group, train/development membership |
| `outputs/results/02_train_oof_predictions.csv` | Repeated train-only OOF scores, calibrated scores and predictions |
| `outputs/results/03_train_oof_metrics.csv` | Per-repeat eight-metric OOF summary and TP/FP/TN/FN |
| `outputs/results/04_train_threshold_curve.csv` | Exact training OOF threshold diagnostics |
| `outputs/results/05_train_run_manifest.json` | Settings, evidence/source-confounding audit, threshold policy |
| `outputs/models/ProBio-FusePU_best.joblib` | Trained five-estimator ensemble and locked threshold |
| `outputs/results/07_development_predictions.csv` | Predictions on the historical development cohort |
| `outputs/results/08_development_metrics.csv` | Development ROC-AUC, PR-AUC, accuracy, precision, recall, F1, specificity, MCC |
| `outputs/results/09_development_ROC_PR.png` | ROC / PR plots for the one model |

> Check model bundles before `joblib.load`: `joblib` files are Python pickles and must only be loaded from a trusted source.

## Sole published-model definition

Historical fixed five-model probability ensemble:

| Estimator | Genome feature view | Training | Blend weight |
|---|---|---|---:|
| RandomForest (400 trees) | Full 4,384 dims | Supervised evidence proxy | 0.225 |
| ExtraTrees (400 trees) | Full 4,384 dims | Confidence-weighted PU | 0.225 |
| GradientBoosting (200 trees) | Full 4,384 dims | Supervised evidence proxy | 0.150 |
| HistGradientBoosting (250 iterations) | Full 4,384 dims | Confidence-weighted PU | 0.150 |
| ExtraTrees (400 trees) | Canonical 6-mer block | Confidence-weighted PU; P cost ×1.15 | 0.250 |

The original PU confidence heuristic cross-fits a logistic teacher **within the training fold** and assigns non-positive examples weight `0.25 + 0.75 × (1 - p_teacher)^1.5`; evidence positives have weight 1. The k-mer expert multiplies evidence-positive weights by 1.15. The resulting ensemble is **one final prediction framework**, not five alternatives.

## Historical exploratory result (NOT generated by the current ZIP)

The user's previous local v12 run, which compared multiple recipes on the repeatedly examined development split, reported the following **best observed** candidate `KmerQuartet_Cost115__SG`:

| ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Specificity | MCC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7788 | 0.8082 | 0.7277 | 0.7696 | 0.6947 | 0.7302 | 0.7650 | 0.4592 |

This recipe was chosen *after reviewing* the development set and was **not the automatically selected train-OOF winner in v12**. It is packaged here at the user's request as the post-hoc best-observed recipe. **We did not reproduce these metrics using the files provided in the current request**, since raw genomes and pre-trained model files were not included. `train.py` / `test.py` can produce new, version-dependent numbers after the correct files are supplied. Do not guarantee equality with the historical metrics or treat them as independent confirmation. A fresh never-seen cohort is required for a manuscript's confirmatory test.

## Unit tests

```bash
python -m unittest discover -s tests -v
```

Tests verify label/source counts, group split, ensemble probability shape, training-only OOF, and threshold locking on **synthetic feature arrays solely for software testing**. They also verify that genomic feature caches hit on a second run, that updating a DNABERT-S checkpoint invalidates embeddings but not 6-mer features, and that the repeated OOF fold cache avoids retraining unchanged folds. They do not generate or report any synthetic biological-performance claim.

## Publication and responsible interpretation

- The model estimates presence of **documented evidence** for probiotic-related traits; it is not a confirmed classification of true probiotic activity or clinical efficacy.
- The source variable is strongly correlated with the label. Present source-stratified and taxon-aware sensitivity analyses before making strong biological claims.
- The original benchmark was repeatedly inspected; describe it as *development-set performance*.
- The current repository does **not** include the proposed downstream bioinformatics (GO/KEGG/RAST/CAZy/CARD/VFDB) analysis, per user request.
- The dataset was supplied by the project owner. Check genome and original-label licensing/reuse terms before publishing the complete CSVs/genomes to a public GitHub repository.

### Third-party model attribution

- [Official DNABERT-S implementation](https://github.com/MAGICS-LAB/DNABERT_S)
- [DNABERT-S checkpoint (Hugging Face)](https://huggingface.co/zhihan1996/DNABERT-S)

The pretrained weights are **not** redistributed in this ZIP.
