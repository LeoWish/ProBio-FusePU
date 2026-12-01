"""Input validation and v12-compatible, assembly-group-safe 70/30 split."""
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from configuration import LABEL_FILE, META_FILE, PHENOTYPE_COLUMNS, SEED, TEST_FRACTION


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(2 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def load_dataset():
    if not LABEL_FILE.is_file() or not META_FILE.is_file():
        raise FileNotFoundError('Missing data/features_data.csv or data/features_data_meta.csv')
    labels = pd.read_csv(LABEL_FILE, dtype={'ID': str})
    meta = pd.read_csv(META_FILE, dtype={'ID': str})
    require_l = {'ID', 'real_score', *PHENOTYPE_COLUMNS}
    require_m = {'ID', 'Species_Taxon', 'Assembly_Accession',
                 'Strain_Class', 'Genome_Source', 'genome_file'}
    for name, df, cols in [('labels', labels, require_l), ('metadata', meta, require_m)]:
        if not cols.issubset(df):
            raise ValueError(f'{name} missing columns: {cols - set(df.columns)}')
        if df.ID.isna().any() or df.ID.duplicated().any():
            raise ValueError(f'{name}: IDs must be unique and non-missing')
    if set(labels.ID) != set(meta.ID):
        raise ValueError('The label and metadata ID sets do not match')
    if labels.real_score.isna().any():
        raise ValueError('real_score contains missing values; do not silently infer labels')
    if (meta.genome_file.isna() | (meta.genome_file.astype(str).str.strip() == '')).any():
        raise ValueError('Missing genome file in metadata')
    df = labels.merge(meta, how='inner', on='ID', validate='one_to_one', sort=False)
    y = (df.real_score.to_numpy() >= 1).astype(np.int8)
    return df, y


def assembly_groups(df):
    """Union GCA/GCF accessions sharing numeric root, as in the original experiment."""
    roots = df.Assembly_Accession.fillna('').astype(str).str.extract(r'(?i)GC[AF]_(\d+)')[0]
    parent = np.arange(len(df))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, raw in enumerate(roots):
        if pd.isna(raw) or str(raw).strip() == '':
            continue
        if raw in seen:
            # Preserve the original v12 union direction for identical GSS labels.
            left, right = find(i), find(seen[raw])
            if left != right:
                parent[right] = left
        else:
            seen[raw] = i
    return np.array([find(i) for i in range(len(df))], dtype=np.int32)


def holdout_split(y, groups):
    """Exactly follows v12: try legacy stratified split; if group overlap, use
    128 candidate GroupShuffleSplit draws balanced on size/prevalence only.
    """
    indices = np.arange(len(y))
    tr, te = train_test_split(indices, test_size=TEST_FRACTION,
                              stratify=y, random_state=SEED)
    if not set(groups[tr]) & set(groups[te]):
        return np.sort(tr), np.sort(te)
    candidates = []
    cv = GroupShuffleSplit(n_splits=128, test_size=TEST_FRACTION, random_state=SEED)
    for a, b in cv.split(indices, y, groups):
        if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
            continue
        penalty = abs(len(b) / len(y) - TEST_FRACTION) + abs(y[b].mean() - y.mean())
        candidates.append((penalty, a, b))
    if not candidates:
        raise RuntimeError('Cannot make two-class group-safe holdout split')
    _, tr, te = min(candidates, key=lambda z: z[0])
    tr, te = np.sort(tr), np.sort(te)
    if set(groups[tr]) & set(groups[te]):
        raise AssertionError('Assembly group leakage')
    return tr, te


def source_diagnostics(df, y, indices):
    from sklearn.metrics import roc_auc_score, average_precision_score
    source = df.Strain_Class.astype(str).eq('literature_evidenced').to_numpy(dtype=int)
    yt = y[indices]
    return {
        'Train_Source_Only_ROC_NOT_GENOMIC': float(roc_auc_score(yt, source[indices])),
        'Train_Source_Only_AP_NOT_GENOMIC': float(average_precision_score(yt, source[indices])),
        'Total_Literature': int(source.sum()),
        'Total_Presumed_Pool': int((source == 0).sum()),
        'Local_RAR': int(df.Genome_Source.eq('local_rar').sum()),
        'NCBI_Download': int(df.Genome_Source.eq('ncbi_download').sum()),
    }
