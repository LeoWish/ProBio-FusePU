"""Evaluation and the locked v12 sensitivity-guard OOF threshold policy."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, brier_score_loss, log_loss)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from configuration import GOALS


def calculate(y, scores, threshold):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('ROC/PR metrics require both evidence-proxy classes')
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {'ROC-AUC': float(roc_auc_score(y, scores)),
              'PR-AUC': float(average_precision_score(y, scores)),
              'Accuracy': float(accuracy_score(y, pred)),
              'Precision': float(precision_score(y, pred, zero_division=0)),
              'Recall': float(recall_score(y, pred)),
              'F1': float(f1_score(y, pred)),
              'Specificity': float(tn / max(1, tn + fp)),
              'MCC': float(matthews_corrcoef(y, pred)),
              'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)}
    result['EightGoalsStrict'] = bool(all(result[k] > limit for k, limit in GOALS.items()))
    return result


def _threshold_array_metrics(tp, fp, tn, fn):
    tp, fp, tn, fn = [np.asarray(z, np.float64) for z in (tp, fp, tn, fn)]
    denom = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.divide(tp, tp+fp, out=np.zeros_like(tp), where=(tp+fp)>0)
        recall = tp / np.maximum(1., tp+fn)
        spec = tn / np.maximum(1., tn+fp)
        accuracy = (tp+tn) / np.maximum(1., tp+fp+tn+fn)
        f1 = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp), where=(2*tp+fp+fn)>0)
        mcc = np.divide(tp*tn-fp*fn, denom, out=np.zeros_like(tp), where=denom>0)
    margin = np.minimum.reduce((accuracy-.70, precision-.70, recall-.70,
                                f1-.70, spec-.70, mcc-.40))
    return dict(Accuracy=accuracy, Precision=precision, Recall=recall, F1=f1,
                Specificity=spec, MCC=mcc, GoalMargin=margin)


def threshold_curve(y, repeated_scores):
    """Exact v12 threshold candidates across all repeated train-only OOF scores."""
    y = np.asarray(y, int)
    R = np.asarray(repeated_scores, float)
    if R.ndim != 2 or R.shape[1] != len(y) or not np.isfinite(R).all():
        raise ValueError('Expected finite [repeats, training_samples] matrix')
    grid = np.unique(np.r_[R.ravel(), np.nextafter(R.max(), np.inf)])
    pos = y == 1
    np_, nn = int(pos.sum()), int((~pos).sum())
    if not np_ or not nn:
        raise ValueError('OOF requires both labels')
    data = {k: [] for k in ('Accuracy','Precision','Recall','F1','Specificity','MCC','GoalMargin')}
    for row in R:
        ps, ns = np.sort(row[pos]), np.sort(row[~pos])
        tp = np_ - np.searchsorted(ps, grid, side='left')
        fp = nn - np.searchsorted(ns, grid, side='left')
        measures = _threshold_array_metrics(tp, fp, nn-fp, np_-tp)
        for k, v in measures.items():
            data[k].append(v)
    data = {k: np.stack(v) for k, v in data.items()}
    avg = {k: v.mean(0) for k, v in data.items()}
    sd = {k: v.std(0) for k, v in data.items()}
    minv = {k: v.min(0) for k, v in data.items()}
    good_all = (data['GoalMargin'] > 1e-12).mean(0)
    good_both = ((data['Recall'] > .70) & (data['Specificity'] > .70)).mean(0)
    guards = ((avg['Specificity']>=.69)&(minv['Specificity']>=.675)&
              (avg['Precision']>=.70)&(avg['Accuracy']>=.685)&
              (avg['F1']>=.69)&(avg['MCC']>=.39)&(avg['Recall']>=.69))
    rows=[]
    for i,t in enumerate(grid):
        r = {'Threshold': float(t), 'FullGoalRate': float(good_all[i]),
             'JointRecSpecRate': float(good_both[i]), 'MarginQ25': float(np.quantile(data['GoalMargin'][:,i],.25)),
             'MarginMean': float(avg['GoalMargin'][i]), 'SG_Eligible': bool(guards[i])}
        for k in ('Recall','Specificity','Accuracy','Precision','F1','MCC'):
            r[k+'Mean'] = float(avg[k][i]);r[k+'SD']=float(sd[k][i])
        rows.append(r)
    return rows


def sensitivity_guard(curve):
    guarded = [row for row in curve if row['SG_Eligible']]
    if guarded:
        choice = max(guarded, key=lambda r: (r['RecallMean']-.30*r['RecallSD'],
                                            r['SpecificityMean']-.20*r['SpecificitySD'],
                                            r['MCCMean'],r['MarginQ25'],
                                            -abs(r['Threshold']-.5)))
        return choice, 'sensitivity_guard'
    choice = max(curve, key=lambda r:(r['FullGoalRate'],r['JointRecSpecRate'],
                                     r['MarginQ25'],r['MarginMean'],r['MCCMean'],
                                     -r['RecallSD']-r['SpecificitySD'],
                                     -abs(r['Threshold']-.5)))
    return choice, 'balanced_fallback'


def _logit(scores):
    p = np.clip(np.asarray(scores,float),1e-5,1-1e-5)
    return np.log(p/(1-p)).reshape(-1,1)


def calibrate_train_oof(y, R, groups, mode='auto', seed=42):
    """Reproduce v12 auto-Platt acceptance on training-only cross-fitted scores."""
    R=np.asarray(R,float)
    rawmean=R.mean(axis=0)
    raw_b=float(brier_score_loss(y,np.clip(rawmean,1e-6,1-1e-6)))
    raw_l=float(log_loss(y,np.clip(rawmean,1e-6,1-1e-6)))
    info={'Calibration':'identity','OOF_RawBrier':raw_b,'OOF_RawLogLoss':raw_l}
    if mode=='off':return R,None,info
    use_groups=len(np.unique(groups))<len(groups)
    if use_groups:
        cv=StratifiedGroupKFold(n_splits=min(5,np.bincount(y).min()),shuffle=True,random_state=seed+707)
        splits=list(cv.split(np.zeros((len(y),1)),y,groups))
    else:
        cv=StratifiedKFold(n_splits=min(5,np.bincount(y).min()),shuffle=True,random_state=seed+707)
        splits=list(cv.split(np.zeros((len(y),1)),y))
    calibrated=np.full(R.shape,np.nan)
    for fit,valid in splits:
        platt=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,random_state=seed)
        platt.fit(_logit(rawmean[fit]),y[fit])
        if platt.coef_[0,0]<=0:return R,None,info
        for r in range(len(R)):
            calibrated[r,valid]=platt.predict_proba(_logit(R[r,valid]))[:,1]
    if not np.isfinite(calibrated).all():raise RuntimeError('Platt OOF contains NaN')
    full=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,random_state=seed)
    full.fit(_logit(rawmean),y)
    if full.coef_[0,0]<=0:return R,None,info
    calmean=calibrated.mean(0)
    cb=float(brier_score_loss(y,np.clip(calmean,1e-6,1-1e-6)))
    cl=float(log_loss(y,np.clip(calmean,1e-6,1-1e-6)))
    info.update(OOF_PlattBrier=cb,OOF_PlattLogLoss=cl)
    if mode=='platt' or (cb+.001<raw_b and cl<=raw_l+.003):
        info['Calibration']='platt'
        return calibrated,full,info
    return R,None,info


def apply_calibrator(platt,scores):
    return np.asarray(scores,float) if platt is None else platt.predict_proba(_logit(scores))[:,1]
