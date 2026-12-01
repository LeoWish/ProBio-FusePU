"""Cache correctness with tiny synthetic genomes; NO biological performance claims."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
import train


class FeatureCacheTests(unittest.TestCase):
    def test_checkpoint_change_recomputes_only_embeddings(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            sequence = root/'data'/'sequence'
            checkpoint = root/'DNABERT-S'
            cache = root/'data'/'feature_cache'
            sequence.mkdir(parents=True)
            checkpoint.mkdir()
            (checkpoint/'config.json').write_text('{"test":true}', encoding='utf-8')
            weight = checkpoint/'model.safetensors'
            weight.write_bytes(b'dummy-placeholder-weights')
            (sequence/'s1.fna').write_text('>s1\n' + 'ACGT'*525+'\n', encoding='ascii')
            (sequence/'s2.fna').write_text('>s2\n' + 'ACGTTGCA'*270+'\n', encoding='ascii')
            df = pd.DataFrame({'ID':['s1','s2'], 'genome_file':['s1.fna','s2.fna']})
            calls = {'embedding':0,'kmer':0}
            original_kmer = features.kmer_features

            def fake_embed(seq, sid, tokenizer, encoder, device):
                calls['embedding'] += 1
                return np.full(features.BERT_DIM, float(calls['embedding']), dtype=np.float32)

            def counting_kmer(seq, mapping):
                calls['kmer'] += 1
                return original_kmer(seq, mapping)

            with (mock.patch.object(features, 'SEQUENCE_DIR', sequence),
                  mock.patch.object(features, 'CHECKPOINT', checkpoint),
                  mock.patch.object(features, 'FEATURE_DIR', cache),
                  mock.patch.object(features, 'make_directories', lambda: None),
                  mock.patch.object(features, '_load_local_encoder', lambda: (None, None, 'cpu')),
                  mock.patch.object(features, 'embed_sequence', fake_embed),
                  mock.patch.object(features, 'kmer_features', counting_kmer)):
                output = io.StringIO()
                with redirect_stdout(output):
                    a = features.features_for_dataset(df)
                    b = features.features_for_dataset(df)
                self.assertEqual((calls['embedding'], calls['kmer']), (2, 2))
                self.assertEqual(a.shape, (2, features.FEATURE_DIM))
                np.testing.assert_array_equal(a, b)
                self.assertIn('[FEATURE CACHE] FUSED HIT=2', output.getvalue())
                self.assertTrue((cache/'features_all.npz').exists())
                self.assertEqual(len(list((cache/'dnabert').glob('*.npz'))), 2)
                self.assertEqual(len(list((cache/'kmer').glob('*.npz'))), 2)
                # Replacing local model invalidates DNABERT embeddings, not 6-mer.
                weight.write_bytes(b'model-weights-changed-and-length-different')
                output = io.StringIO()
                with redirect_stdout(output):
                    c = features.features_for_dataset(df)
                self.assertIn('[DNABERT CACHE] HIT=0 MISS=2', output.getvalue())
                self.assertIn('[KMER CACHE] HIT=2 MISS=0', output.getvalue())
                self.assertEqual((calls['embedding'], calls['kmer']), (4, 2))
                self.assertFalse(np.array_equal(a, c))
                # Changing one genome invalidates both its feature caches only.
                (sequence/'s1.fna').write_text('>s1\n' + 'ACGT'*530+'\n', encoding='ascii')
                output = io.StringIO()
                with redirect_stdout(output):
                    d = features.features_for_dataset(df)
                self.assertEqual(d.shape, (2, features.FEATURE_DIM))
                self.assertIn('[DNABERT CACHE] HIT=1 MISS=1', output.getvalue())
                self.assertIn('[KMER CACHE] HIT=1 MISS=1', output.getvalue())
                self.assertEqual((calls['embedding'], calls['kmer']), (5, 3))


class OOFCacheTests(unittest.TestCase):
    def test_oof_fold_cache_skips_second_fit(self):
        rng = np.random.default_rng(27)
        X = rng.normal(size=(24, 4384)).astype(np.float32)
        y = np.tile([0, 1], 12).astype(np.int8)
        groups = np.arange(len(y))
        call_count = {'fit':0}

        def fake_fit(x, labels, groups, **kwargs):
            call_count['fit'] += 1
            return {'score':float(np.mean(labels))}

        def fake_predict(model, Xnew):
            return np.full(len(Xnew), model['score'], dtype=np.float64)

        with tempfile.TemporaryDirectory() as t:
            with (mock.patch.object(train, 'CACHE_DIR', Path(t)),
                  mock.patch.object(train, 'fit_ensemble', fake_fit),
                  mock.patch.object(train, 'raw_predict', fake_predict)):
                first=train.train_cv(X,y,groups,repeats=1,folds=2,jobs=1,
                                     quick=False,cache_key='synthetic-caching-test')
                self.assertEqual(call_count['fit'], 2)
                second=train.train_cv(X,y,groups,repeats=1,folds=2,jobs=1,
                                      quick=False,cache_key='synthetic-caching-test')
                self.assertEqual(call_count['fit'], 2)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(len(list(Path(t).glob('*.npz'))), 2)


if __name__=='__main__':
    unittest.main()
