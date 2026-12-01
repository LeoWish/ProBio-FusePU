"""Software tests. Uses random synthetic arrays, NEVER paper biology results."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from configuration import ENSEMBLE, FEATURE_DIM
from data_utils import load_dataset, assembly_groups, holdout_split
from model import fit_ensemble, raw_predict
from metrics import calculate, threshold_curve, sensitivity_guard
from train import train_cv


class PipelineTests(unittest.TestCase):
    def test_uploaded_csv_and_split(self):
        df,y=load_dataset()
        self.assertEqual(len(df),1422)
        self.assertEqual(df.Species_Taxon.nunique(),174)
        self.assertEqual(int(y.sum()),753)
        self.assertEqual(int(df.Genome_Source.eq('local_rar').sum()),861)
        self.assertEqual(int(df.Genome_Source.eq('ncbi_download').sum()),561)
        groups=assembly_groups(df)
        tr,te=holdout_split(y,groups)
        self.assertEqual((len(tr),len(te)),(996,426))
        self.assertEqual((int(y[tr].sum()),int(y[te].sum())),(527,226))
        self.assertFalse(set(groups[tr])&set(groups[te]))

    def test_ensemble_and_train_only_oof(self):
        rng=np.random.default_rng(24)
        n=48
        X=rng.normal(size=(n,FEATURE_DIM)).astype(np.float32)
        y=np.tile([0,1],n//2).astype(np.int8)
        X[y==1,0]+=1.
        X[y==1,2304]+=.5
        groups=np.arange(n)
        self.assertAlmostEqual(sum(ENSEMBLE.values()),1.0)
        R=train_cv(X,y,groups,repeats=1,folds=2,jobs=1,quick=True)
        self.assertEqual(R.shape,(1,n))
        self.assertTrue(np.isfinite(R).all())
        curve=threshold_curve(y,R)
        chosen,rule=sensitivity_guard(curve)
        self.assertTrue(0 <= chosen['Threshold'] <= 1.0000001)
        fit=fit_ensemble(X,y,groups,seed=80,jobs=1,quick=True)
        score=raw_predict(fit,X[:7])
        self.assertEqual(score.shape,(7,))
        self.assertTrue(np.isfinite(score).all())
        self.assertEqual(len(fit['Models']),5)
        self.assertEqual(set(fit['Models']),set(ENSEMBLE))
        m=calculate(y,R[0],chosen['Threshold'])
        self.assertIn('MCC',m)


if __name__=='__main__':
    unittest.main()
