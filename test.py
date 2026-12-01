"""Evaluate the TRAIN-LOCKED model on the historical 30% DEVELOPMENT cohort.

Never modifies threshold, calibration, feature view, or ensemble weights.
This holdout was examined across v2-v14 and is NOT an independent test.
"""
import argparse
import json
import hashlib

import joblib
import numpy as np
import pandas as pd

from configuration import MODEL_DIR, RESULTS_DIR, make_directories
from configuration import LABEL_FILE, META_FILE
from data_utils import load_dataset, sha256_file
from features import features_for_dataset
from model import raw_predict
from metrics import calculate, apply_calibrator


def evaluate(X,df,y,bundle):
    if bundle['LabelFileHash'] != sha256_file(LABEL_FILE):
        raise ValueError('Label CSV has changed since training. Retrain the model.')
    if bundle['MetadataFileHash'] != sha256_file(META_FILE):
        raise ValueError('Metadata CSV has changed since training. Retrain the model.')
    indices=pd.Index(df.ID.astype(str))
    if not indices.is_unique:raise ValueError('Duplicate strain identifiers')
    expected=bundle['TrainIDs']+bundle['DevelopmentIDs']
    if set(expected)!=set(indices):
        raise ValueError('Saved model strain cohort differs from current data')
    training_indices=indices.get_indexer(bundle['TrainIDs'])
    if (training_indices<0).any():raise ValueError('Training strains missing')
    current_feature_hash=hashlib.sha256(
        np.ascontiguousarray(X[training_indices],dtype=np.float32).tobytes()).hexdigest()
    if current_feature_hash!=bundle['TrainFeatureHash']:
        raise ValueError('Genome features differ from the fitted training bundle; retrain')
    te=indices.get_indexer(bundle['DevelopmentIDs'])
    if (te<0).any():raise ValueError('Development strains missing')
    raw=raw_predict(bundle['Ensemble'],X[te])
    final=apply_calibrator(bundle['Platt'],raw)
    threshold=float(bundle['Threshold'])
    metrics=calculate(y[te],final,threshold)
    metrics.update(Model='ProBio-FusePU',Recipe=bundle['Recipe'],
                   Threshold=threshold,DevelopmentN=len(te),
                   PositiveN=int(y[te].sum()),UnlabeledN=int((y[te]==0).sum()),
                   DataStatus='REUSED_DEVELOPMENT_NOT_INDEPENDENT',
                   Calibration='Platt' if bundle['Platt'] is not None else 'identity')
    rows=pd.DataFrame({'ID':df.ID.iloc[te].astype(str).to_numpy(),
                      'EvidenceProxyLabel':y[te],
                      'Score_NotBiologicalProbability':final,
                      'PredictedEvidenceLabel':(final>=threshold).astype(int),
                      'Species_Taxon':df.Species_Taxon.iloc[te].to_numpy(),
                      'Strain_Class':df.Strain_Class.iloc[te].to_numpy()})
    return rows,metrics


def save_curves(y,scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    fpr,tpr,_=roc_curve(y,scores)
    prec,rec,_=precision_recall_curve(y,scores)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),dpi=170)
    axes[0].plot(fpr,tpr,label=f'ProBio-FusePU (AUC={roc_auc_score(y,scores):.4f})',lw=2)
    axes[0].plot([0,1],[0,1],ls='--',lw=1)
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC (development cohort)')
    axes[0].legend(frameon=False)
    axes[1].plot(rec,prec,label=f'ProBio-FusePU (AP={average_precision_score(y,scores):.4f})',lw=2)
    axes[1].axhline(float(np.mean(y)),ls='--',lw=1)
    axes[1].set(xlabel='Recall',ylabel='Precision',title='PR (development cohort)')
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR/'09_development_ROC_PR.png',bbox_inches='tight')
    fig.savefig(RESULTS_DIR/'09_development_ROC_PR.pdf',bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame({'FPR':fpr,'TPR':tpr}).to_csv(RESULTS_DIR/'10_ROC_points.csv',index=False)
    pd.DataFrame({'Recall':rec,'Precision':prec}).to_csv(RESULTS_DIR/'11_PR_points.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description='Evaluate trained model on locked 30% development cohort')
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    make_directories()
    model_path=MODEL_DIR/'ProBio-FusePU_best.joblib'
    if not model_path.exists():
        raise FileNotFoundError('No saved model. First run: python train.py')
    bundle=joblib.load(model_path)  # Only load your own trusted saved model.
    df,y=load_dataset()
    X=features_for_dataset(df)
    predictions,metrics=evaluate(X,df,y,bundle)
    predictions.to_csv(RESULTS_DIR/'07_development_predictions.csv',index=False)
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR/'08_development_metrics.csv',index=False)
    with (RESULTS_DIR/'08_development_metrics.json').open('w',encoding='utf-8') as f:
        json.dump(metrics,f,indent=2,ensure_ascii=False)
    if not args.no_plots:
        save_curves(predictions.EvidenceProxyLabel.to_numpy(),
                    predictions.Score_NotBiologicalProbability.to_numpy())
    print('\n[DEVELOPMENT TEST - NOT INDEPENDENT]',flush=True)
    for k,v in metrics.items():
        print(f'  {k}: {v}',flush=True)
    print('[DONE]',RESULTS_DIR,flush=True)

if __name__=='__main__':
    main()
