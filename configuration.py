"""Repository-relative configuration for the published ProBio-FusePU model.

The only ensemble is the historical v12 KmerQuartet_Cost115__SG recipe.
The 30% split is a repeatedly viewed DEVELOPMENT cohort.
"""
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
LABEL_FILE = DATA / 'features_data.csv'
META_FILE = DATA / 'features_data_meta.csv'
SEQUENCE_DIR = DATA / 'sequence'
FEATURE_DIR = DATA / 'feature_cache'
CHECKPOINT = ROOT / 'DNABERT-S'
CACHE_DIR = ROOT / 'cache' / 'oof'
MODEL_DIR = ROOT / 'outputs' / 'models'
RESULTS_DIR = ROOT / 'outputs' / 'results'
HF_MODEL_ID = 'zhihan1996/DNABERT-S'
VERSION = 'ProBio-FusePU-research-v1-v12-best-recipe'
TARGET = 'real_score >= 1 (documented-evidence proxy)'
PHENOTYPE_COLUMNS = ('acid_resistance','bile_resistance','adhesion',
                     'antimicrobial','immunomodulatory','antioxidant','antiproliferative')
SEED = 42
BERT_DIM = 2304
KMER_DIM = 2080
FEATURE_DIM = BERT_DIM + KMER_DIM
KMER_SIZE = 6
CHUNK_BP = 2000
MAX_WINDOWS = 64
MAX_TOKENS = 512
EMBED_BATCH = 32
WEIGHT_FLOOR = 0.25
WEIGHT_POWER = 1.5
POSITIVE_COST = 1.15
OOF_REPEATS = 3
OOF_FOLDS = 5
TEST_FRACTION = .30
# The sole predeclared v12 winning ensemble (do NOT optimize on development data).
ENSEMBLE = {
    'RandomForest_supervised_full': .225,
    'ExtraTrees_cwPU_full': .225,
    'GradientBoosting_supervised_full': .15,
    'HistGradientBoosting_cwPU_full': .15,
    'ExtraTrees_cwPU_pos115_kmer': .25,
}
assert abs(sum(ENSEMBLE.values()) - 1.) < 1e-12
GOALS = {'ROC-AUC': .75, 'PR-AUC': .75, 'Accuracy': .70,
         'Precision': .70, 'Recall': .70, 'F1': .70, 'Specificity': .70, 'MCC': .40}


def make_directories():
    for folder in (DATA, SEQUENCE_DIR, FEATURE_DIR, CHECKPOINT,
                   CACHE_DIR, MODEL_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
