"""Compute performance and AIF360 group disparities on held-out rows."""
import warnings
import numpy as np
from aif360.metrics import ClassificationMetric, BinaryLabelDatasetMetric
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from .pipeline import dataset, U, P

def safe(value):
    value = float(value)
    if not np.isfinite(value):
        warnings.warn('Undefined metric: zero denominator or absent class; reported as N/A')
        return None
    return value

def evaluate(test, pred, prob):
    truth = dataset(test)
    predicted = truth.copy(deepcopy=True)
    predicted.labels = np.asarray(pred, dtype=float).reshape(-1,1)
    cm = ClassificationMetric(truth, predicted, unprivileged_groups=U, privileged_groups=P)
    y = test.label.to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        fairness = {'SPD':safe(cm.statistical_parity_difference()), 'DI':safe(cm.disparate_impact()), 'EOD':safe(cm.equal_opportunity_difference()), 'AOD':safe(cm.average_odds_difference())}
        groups = []
        for name, privileged in [('under_25',False),('25_and_over',True)]:
            subset = test[test.age_group == int(privileged)]
            groups.append({'group':name, 'count':len(subset), 'true_favorable_rate':safe(cm.base_rate(privileged=privileged)), 'predicted_favorable_rate':safe(cm.selection_rate(privileged=privileged)), 'TPR':safe(cm.true_positive_rate(privileged=privileged)), 'FPR':safe(cm.false_positive_rate(privileged=privileged))})
    perf = {'accuracy':accuracy_score(y,pred), 'balanced_accuracy':balanced_accuracy_score(y,pred), 'precision':precision_score(y,pred,zero_division=0), 'recall':recall_score(y,pred,zero_division=0), 'F1':f1_score(y,pred,zero_division=0), 'ROC_AUC':safe(roc_auc_score(y,prob)) if len(set(y))==2 else None, 'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}
    return {**perf, **fairness}, groups

def training_spd(ds):
    return safe(BinaryLabelDatasetMetric(ds, unprivileged_groups=U, privileged_groups=P).statistical_parity_difference())
