"""Train the *single* published ProBio-FusePU ensemble using grouped train-only OOF.

Run: python train.py
The development holdout is split here but NEVER used for model/threshold fit.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import roc_auc_score, average_precision_score

from configuration import (VERSION, SEED, OOF_FOLDS, OOF_REPEATS, TARGET,
                           CACHE_DIR, MODEL_DIR, RESULTS_DIR, ENSEMBLE, FEATURE_DIM,
                           make_directories)
from data_utils import (load_dataset, assembly_groups, holdout_split,
                        source_diagnostics, sha256_file)
from configuration import LABEL_FILE, META_FILE
from features import features_for_dataset, save_npz_atomic
from model import fold_parts, fit_ensemble, raw_predict
from metrics import (calculate, threshold_curve, sensitivity_guard,
                     calibrate_train_oof, apply_calibrator)


def train_cv(X,y,groups,repeats=OOF_REPEATS,folds=OOF_FOLDS,jobs=4,
             quick=False,cache_key=None):
    if repeats<1 or folds<2:
        raise ValueError('repeats>=1 and folds>=2 required')
    R=np.full((repeats,len(y)),np.nan,dtype=np.float32)
    for repeat in range(repeats):
        splits=fold_parts(y,groups,folds,SEED+101*repeat)
        for fold,(fit,val) in enumerate(splits):
            file=None
            if cache_key and not quick:
                tag=hashlib.sha256((str(cache_key)+f'_{repeat}_{fold}_'+
                    hashlib.sha256(fit.tobytes()+val.tobytes()).hexdigest()).encode()).hexdigest()[:24]
                file=CACHE_DIR/(tag+'.npz')
                if file.exists():
                    with np.load(file,allow_pickle=False) as c:
                        s=c['scores']
                    if s.shape==(len(val),) and np.isfinite(s).all():
                        R[repeat,val]=s
                        print(f'[OOF CACHE] repeat={repeat+1}/{repeats} fold={fold+1}/{folds}',flush=True)
                        continue
            fitted=fit_ensemble(X[fit],y[fit],groups[fit],seed=SEED+1000*repeat+fold,
                                kmer_seed=SEED+3111+100*repeat+fold,
                                original_oof=True,jobs=jobs,quick=quick)
            scores=raw_predict(fitted,X[val]).astype(np.float32)
            R[repeat,val]=scores
            if file is not None:
                file.parent.mkdir(parents=True,exist_ok=True)
                save_npz_atomic(file,scores=scores)
            print(f'[OOF] repeat={repeat+1}/{repeats} fold={fold+1}/{folds} OK',flush=True)
        if not np.isfinite(R[repeat]).all():
            raise RuntimeError(f'OOF predictions incomplete for repeat {repeat+1}')
    return R


def run_training(X,df,y,groups,repeats=OOF_REPEATS,folds=OOF_FOLDS,
                 jobs=4,quick=False,calibration='auto',save=True):
    tr,te=holdout_split(y,groups)
    ytr=y[tr]
    train_feature_hash=hashlib.sha256(
        np.ascontiguousarray(X[tr],dtype=np.float32).tobytes()).hexdigest()
    # Invalidate repeated-OOF caches whenever source code, inputs or libraries change.
    # Feature caches have a separate fingerprint including the DNABERT-S checkpoint.
    root=Path(__file__).resolve().parent
    code_digest=hashlib.sha256()
    for source in ('configuration.py', 'features.py', 'model.py', 'metrics.py', 'train.py'):
        code_digest.update((root / source).read_bytes())
    oof_cache_key=hashlib.sha256(
        (VERSION+code_digest.hexdigest()+str(df.ID.tolist())+str(ytr.tolist())+
         str(groups[tr].tolist())+str(repeats)+str(folds)+
         train_feature_hash+sklearn_version+str(ENSEMBLE)).encode()).hexdigest()
    R=train_cv(X[tr],ytr,groups[tr],repeats=repeats,folds=folds,jobs=jobs,
               quick=quick,cache_key=None if quick else oof_cache_key)
    scores,platt,calinfo=calibrate_train_oof(ytr,R,groups[tr],mode=calibration,seed=SEED)
    curve=threshold_curve(ytr,scores)
    choice,policy=sensitivity_guard(curve)
    threshold=float(choice['Threshold'])
    summaries=[]
    for rep in range(repeats):
        record=calculate(ytr,scores[rep],threshold)
        record.update(Repeat=rep+1,LockedThreshold=threshold,
                      PredictionStage='TRAIN_ONLY_OOF')
        summaries.append(record)
    print('\n[TRAIN OOF] model=ProBio-FusePU | v12 KmerQuartet_Cost115__SG',flush=True)
    print('[TRAIN OOF] threshold=',threshold,'policy=',policy,
          'calibration=',calinfo['Calibration'],flush=True)
    print(pd.DataFrame(summaries).round(4).to_string(index=False),flush=True)
    # Fit the final model ONLY on the 70% training data, never on development labels.
    fitted=fit_ensemble(X[tr],ytr,groups[tr],seed=SEED+98991,
                        jobs=jobs,quick=quick)
    details={'Version':VERSION,'Recipe':'KmerQuartet_Cost115__SG',
             'Target':TARGET,'Threshold':threshold,'ThresholdPolicy':policy,
             'Platt':platt,'Ensemble':fitted,
             'TrainIDs':df.ID.iloc[tr].astype(str).tolist(),
             'DevelopmentIDs':df.ID.iloc[te].astype(str).tolist(),
             'FeatureDim':FEATURE_DIM,'TrainFeatureHash':train_feature_hash,
             'LabelFileHash':sha256_file(LABEL_FILE),
             'MetadataFileHash':sha256_file(META_FILE),
             'OOFRepeats':repeats,'OOFFolds':folds,
             'SourceAsPredictionFeature':False,
             'Warning':'Positive=real_score>=1 documented evidence; '
                       'U=unlabeled, not experimentally verified negatives; '
                       'historically viewed development test is not external.'}
    if save:
        make_directories()
        manifest=df[['ID','Species_Taxon','Assembly_Accession','Genome_Source',
                     'Strain_Class']].copy()
        manifest['Split']='train'
        manifest.loc[te,'Split']='development_test'
        manifest['LeakageGroup']=groups
        manifest['EvidenceProxyLabel']=y
        manifest.to_csv(RESULTS_DIR/'01_split_manifest.csv',index=False)
        records=[]
        for r in range(repeats):
            for i,global_idx in enumerate(tr):
                records.append({'ID':str(df.ID.iloc[global_idx]),'Repeat':r+1,
                                'True_EvidenceProxyLabel':int(ytr[i]),
                                'OOF_RawScore':float(R[r,i]),
                                'OOF_AdjustedScore':float(scores[r,i]),
                                'OOF_Prediction':int(scores[r,i]>=threshold)})
        pd.DataFrame(records).to_csv(RESULTS_DIR/'02_train_oof_predictions.csv',index=False)
        pd.DataFrame(summaries).to_csv(RESULTS_DIR/'03_train_oof_metrics.csv',index=False)
        pd.DataFrame(curve).to_csv(RESULTS_DIR/'04_train_threshold_curve.csv',index=False)
        notes={'Target':TARGET,'OOF_Performance':summaries,
               'Selection':{'Threshold':threshold,'Policy':policy,'Calibration':calinfo,
                            'OOF_FullGoalRate':choice['FullGoalRate'],
                            'OOF_JointRecSpecRate':choice['JointRecSpecRate']},
               'SourceConfoundingTrainOnly':source_diagnostics(df,y,tr),
               'RawLabelColumns':list(df.columns),
               'DataSourceCounts':df.Genome_Source.value_counts().to_dict(),
               'ModelWeights':ENSEMBLE,
               'Note':'OOF repeat folds reuse strains; estimates are not independent replicates.'}
        with (RESULTS_DIR/'05_train_run_manifest.json').open('w',encoding='utf-8') as f:
            json.dump(notes,f,ensure_ascii=False,indent=2,default=str)
        file=MODEL_DIR/'ProBio-FusePU_best.joblib'
        joblib.dump(details,file,compress=3)
        reloaded=joblib.load(file)
        check=raw_predict(reloaded['Ensemble'],X[tr[:min(15,len(tr))]])
        orig=raw_predict(fitted,X[tr[:min(15,len(tr))]])
        if not np.allclose(check,orig,atol=1e-10,rtol=0):
            raise AssertionError('Exported model predictions differ after reloading')
        print('[MODEL SAVED]',file.relative_to(MODEL_DIR.parent.parent),flush=True)
        print('[RELOAD VERIFIED] max_abs_error=',float(np.max(np.abs(check-orig))),flush=True)
    return details,R,tr,te,summaries


def main():
    parser=argparse.ArgumentParser(description='Train only the final ProBio-FusePU v12 ensemble')
    parser.add_argument('--folds',type=int,default=OOF_FOLDS)
    parser.add_argument('--repeats',type=int,default=OOF_REPEATS)
    parser.add_argument('--jobs',type=int,default=max(1,min(8,(os.cpu_count() or 2)-1)))
    parser.add_argument('--calibration',choices=['auto','off','platt'],default='auto')
    args=parser.parse_args()
    make_directories()
    df,y=load_dataset()
    groups=assembly_groups(df)
    X=features_for_dataset(df)
    train,development=holdout_split(y,groups)
    print('[DATA]',X.shape,'positive=',int(y.sum()),'unlabeled=',int((y==0).sum()),flush=True)
    print('[SPLIT] train=',len(train),'development=',len(development),flush=True)
    print('[SOURCE AUDIT]',source_diagnostics(df,y,train),flush=True)
    run_training(X,df,y,groups,repeats=args.repeats,folds=args.folds,
                 jobs=args.jobs,calibration=args.calibration)

if __name__=='__main__':
    main()
