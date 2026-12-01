"""DNABERT-S (2304) and canonical 6-mer CLR (2080) genome features.

User supplies FASTAs under data/sequence/ and pretrained weights under ./DNABERT-S/.
All caches live under data/feature_cache/ and use relative paths, source-file
metadata, extraction parameters and (for DNABERT) a checkpoint fingerprint.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np

from configuration import (
    SEQUENCE_DIR, FEATURE_DIR, CHECKPOINT, HF_MODEL_ID,
    BERT_DIM, KMER_DIM, FEATURE_DIM, CHUNK_BP, MAX_WINDOWS,
    MAX_TOKENS, EMBED_BATCH, KMER_SIZE, SEED, make_directories,
)

EXTENSIONS = ('.fna.gz', '.fa.gz', '.fasta.gz', '.fna', '.fa', '.fasta')
FEATURE_VERSION = 'ProBio-FusePU-v12-feature-v2-checkpoint-aware'
CLR_PSEUDOCOUNT = 1e-9
CODES = np.full(256, 255, dtype=np.uint8)
for i, c in enumerate(b'ACGTacgt'):
    CODES[c] = i % 4


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, default=str).encode('utf-8')).hexdigest()


def _file_signature(path, base):
    path = Path(path)
    info = path.stat()
    return (path.relative_to(base).as_posix(), info.st_size, info.st_mtime_ns)


def checkpoint_manifest():
    """Fingerprint local HF config, custom code, tokenizers and all weight shards.

    File content is not rehashed on every training run (some checkpoints exceed
    400 MB); size + nanosecond mtime + relative path are part of the key.
    This assumes file metadata is preserved honestly, as with genome signatures.
    """
    if not (CHECKPOINT / 'config.json').is_file():
        raise FileNotFoundError(
            f'Missing DNABERT-S model in {CHECKPOINT}. Manually put the full '
            'Hugging Face checkpoint directly into the root DNABERT-S/ folder '
            '(config.json, tokenizer files, weights, and any custom .py files). '
            'Or run: python download_model.py')
    allowed = {'.json', '.bin', '.safetensors', '.py', '.txt', '.model',
               '.vocab', '.merges', '.tiktoken'}
    files = sorted(p for p in CHECKPOINT.rglob('*')
                   if p.is_file() and p.suffix.lower() in allowed)
    weight_files = [p for p in files if p.suffix.lower() in ('.bin', '.safetensors')]
    if not weight_files:
        raise FileNotFoundError(
            f'No DNABERT-S model weights found in {CHECKPOINT}. '
            'Upload the complete pretrained model before training.')
    return [_file_signature(p, CHECKPOINT) for p in files]


def checkpoint_fingerprint():
    """Fingerprint for detecting manually replaced checkpoint files."""
    return _digest(checkpoint_manifest())


def inventory():
    found = {}
    for p in sorted(SEQUENCE_DIR.rglob('*')):
        if not p.is_file():
            continue
        lower = p.name.lower()
        ext = next((suffix for suffix in EXTENSIONS if lower.endswith(suffix)), None)
        if ext:
            found.setdefault(lower, p)
            found.setdefault(lower[:-len(ext)], p)
    return found


def locate_genomes(df):
    index = inventory()
    paths, missing = [], []
    for row in df.itertuples(index=False):
        name = str(row.genome_file).lower()
        path = index.get(name, index.get(str(row.ID).lower()))
        if path is None:
            missing.append(f'{row.ID}: {row.genome_file}')
        paths.append(path)
    if missing:
        raise FileNotFoundError(
            f'{len(missing)}/{len(df)} genome FASTA files are missing from data/sequence/. '
            f'First examples: {missing[:8]}. Place the original FASTA files there.')
    return paths


def fasta_bytes(path):
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    with opener(path, 'rb') as handle:
        return b''.join(line.strip().upper() for line in handle
                        if line.strip() and not line.startswith(b'>'))


def kmer_map(k=KMER_SIZE):
    x = np.arange(4**k, dtype=np.int64)
    rest, reverse = x.copy(), np.zeros_like(x)
    for _ in range(k):
        reverse = (reverse << 2) | (3 - (rest & 3))
        rest >>= 2
    return np.unique(np.minimum(x, reverse), return_inverse=True)[1]


def kmer_features(seq, mapping):
    result = np.zeros(int(mapping.max()) + 1, np.float32)
    if len(seq) < KMER_SIZE:
        return result
    code = CODES[np.frombuffer(seq, dtype=np.uint8)]
    valid = code < 4
    fixed = code.astype(np.int64)
    fixed[~valid] = 0
    n = len(seq) - KMER_SIZE + 1
    indices = np.zeros(n, np.int64)
    for j in range(KMER_SIZE):
        indices = (indices << 2) | fixed[j:j+n]
    if not valid.all():
        bad = np.r_[0, np.cumsum(~valid)]
        indices = indices[(bad[KMER_SIZE:] - bad[:n]) == 0]
    if len(indices):
        counts = np.bincount(mapping[indices], minlength=len(result))
        result = (counts / counts.sum()).astype(np.float32)
    return result


def genome_windows(seq, sid):
    """Historical deterministic window and ambiguity policy."""
    if len(seq) < 50:
        return []
    if len(seq) < CHUNK_BP:
        return [seq.decode('ascii', 'ignore').upper()]
    starts = np.arange(0, len(seq) - CHUNK_BP + 1, CHUNK_BP)
    random_seed = (zlib.crc32(sid.encode('utf-8')) ^
                   (SEED * 2654435761)) % (2**32)
    rng = np.random.default_rng(random_seed)
    if len(starts) > MAX_WINDOWS:
        starts = np.sort(rng.choice(starts, MAX_WINDOWS, replace=False))
    windows = []
    for start in starts:
        win = seq[int(start):int(start)+CHUNK_BP]
        sampled = win[::max(1, CHUNK_BP//200)]
        if sum(b not in b'ACGT' for b in sampled)/max(1, len(sampled)) <= .05:
            windows.append(win.decode('ascii', 'ignore').upper())
    return windows


def embed_sequence(seq, sid, tokenizer, encoder, device):
    import torch
    windows = genome_windows(seq, sid)
    if not windows:
        raise ValueError(f'No valid DNABERT-S windows for strain {sid}')
    arrays = []
    with torch.inference_mode():
        for offset in range(0, len(windows), EMBED_BATCH):
            batch = tokenizer(windows[offset:offset+EMBED_BATCH], return_tensors='pt',
                              padding=True, truncation=True, max_length=MAX_TOKENS)
            batch = {k: v.to(device) for k, v in batch.items()}
            result = encoder(**batch)
            h = result[0] if isinstance(result, (tuple, list)) else result.last_hidden_state
            attention = batch.get('attention_mask')
            if attention is None:
                vec = h.mean(1)
            else:
                mask = attention.unsqueeze(-1).to(h.dtype)
                vec = (h*mask).sum(1)/mask.sum(1).clamp(min=1e-6)
            arrays.append(vec.float().cpu().numpy())
    pool = np.vstack(arrays)
    pool /= np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-9)
    embedding = np.r_[pool.mean(0), pool.max(0), pool.std(0)].astype(np.float32)
    if embedding.shape != (BERT_DIM,):
        raise ValueError(f'Expected {BERT_DIM} DNABERT-S features, '
                         f'got {embedding.shape}; check checkpoint compatibility.')
    return embedding


def save_npz_atomic(path, **items):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix='.npz', dir=path.parent, prefix='.tmp_')
    os.close(fd)
    try:
        np.savez_compressed(temporary, **items)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _cached_vector(path, dim):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            vector = np.asarray(archive['values'], dtype=np.float32)
        if vector.shape == (dim,) and np.isfinite(vector).all():
            return vector
    except (KeyError, ValueError, OSError, EOFError):
        pass
    return None


def _load_local_encoder():
    """NO implicit network access. Checkpoint must be uploaded or downloaded explicitly."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[DNABERT-S] Loading local model: {CHECKPOINT.relative_to(CHECKPOINT.parent)} '
          f'(device={device})', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT), trust_remote_code=True,
                                              local_files_only=True)
    encoder = AutoModel.from_pretrained(str(CHECKPOINT), trust_remote_code=True,
                                       local_files_only=True).eval().to(device)
    return tokenizer, encoder, device


def features_for_dataset(df):
    """Three cache layers: per-genome kmer, per-genome DNABERT, fused matrix.

    Cache keys incorporate source FASTA size/mtime and algorithm parameters;
    DNABERT keys additionally include checkpoint fingerprint. A new checkpoint
    recomputes embeddings, but can reuse the existing 6-mer feature caches.
    """
    make_directories()
    paths = locate_genomes(df)
    ids = df.ID.astype(str).tolist()
    signatures = [_file_signature(path, SEQUENCE_DIR) for path in paths]
    model_sig = checkpoint_fingerprint()
    source_keys = [_digest({'strain': sid, 'fasta': signature})
                   for sid, signature in zip(ids, signatures)]
    kmer_keys = [_digest({'v': FEATURE_VERSION, 'view': 'kmer', 'source': key,
                          'k': KMER_SIZE}) for key in source_keys]
    embed_keys = [_digest({'v': FEATURE_VERSION, 'view': 'dnabert', 'source': key,
                          'checkpoint': model_sig, 'bp': CHUNK_BP,
                          'windows': MAX_WINDOWS, 'tokens': MAX_TOKENS,
                          'seed': SEED}) for key in source_keys]
    assembled_key = _digest({'v': FEATURE_VERSION, 'order': ids, 'kmer': kmer_keys,
                             'embed': embed_keys, 'clr': CLR_PSEUDOCOUNT})
    assembled_path = FEATURE_DIR / 'features_all.npz'
    if assembled_path.is_file():
        try:
            with np.load(assembled_path, allow_pickle=False) as archive:
                key = str(archive['cache_key'].item())
                shape = tuple(archive['X'].shape)
                if key == assembled_key and shape == (len(ids), FEATURE_DIM):
                    X = np.asarray(archive['X'], dtype=np.float32)
                    if np.isfinite(X).all():
                        print(f'[FEATURE CACHE] FUSED HIT={len(ids)} MISS=0 '
                              f'shape={X.shape}', flush=True)
                        return X
        except (KeyError, ValueError, OSError, EOFError):
            pass
    mapper = kmer_map()
    if int(mapper.max())+1 != KMER_DIM:
        raise AssertionError(f'Canonical k-mer dimension is not {KMER_DIM}')

    bert, kmer = [None]*len(df), [None]*len(df)
    embed_missing, kmer_missing = [], []
    for i in range(len(ids)):
        bert[i] = _cached_vector(FEATURE_DIR/'dnabert'/(embed_keys[i]+'.npz'), BERT_DIM)
        kmer[i] = _cached_vector(FEATURE_DIR/'kmer'/(kmer_keys[i]+'.npz'), KMER_DIM)
        if bert[i] is None:
            embed_missing.append(i)
        if kmer[i] is None:
            kmer_missing.append(i)
    print(f'[DNABERT CACHE] HIT={len(ids)-len(embed_missing)} '
          f'MISS={len(embed_missing)}', flush=True)
    print(f'[KMER CACHE] HIT={len(ids)-len(kmer_missing)} '
          f'MISS={len(kmer_missing)}', flush=True)

    if kmer_missing:
        for i in kmer_missing:
            values = kmer_features(fasta_bytes(paths[i]), mapper)
            kmer[i] = values
            save_npz_atomic(FEATURE_DIR/'kmer'/(kmer_keys[i]+'.npz'), values=values)
        print(f'[KMER CACHE] WROTE={len(kmer_missing)}', flush=True)

    if embed_missing:
        tokenizer, encoder, device = _load_local_encoder()
        try:
            for number, i in enumerate(embed_missing, start=1):
                dna = fasta_bytes(paths[i])
                values = embed_sequence(dna, ids[i], tokenizer, encoder, device)
                bert[i] = values
                save_npz_atomic(FEATURE_DIR/'dnabert'/(embed_keys[i]+'.npz'), values=values)
                if number % 25 == 0 or number == len(embed_missing):
                    print(f'[DNABERT CACHE] ENCODED={number}/{len(embed_missing)}', flush=True)
        finally:
            del tokenizer, encoder
            if device == 'cuda':
                import torch
                torch.cuda.empty_cache()

    k_array = np.stack(kmer)
    clr = np.log(k_array + CLR_PSEUDOCOUNT)
    clr -= clr.mean(axis=1, keepdims=True)
    X = np.hstack([np.stack(bert), clr]).astype(np.float32)
    if X.shape != (len(ids), FEATURE_DIM) or not np.isfinite(X).all():
        raise ValueError('Invalid fused features')
    save_npz_atomic(assembled_path, X=X, cache_key=np.asarray(assembled_key))
    print(f'[FEATURE CACHE] FUSED WRITE shape={X.shape}', flush=True)
    return X
