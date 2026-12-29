"""Detection metrics. Convention: score high = real, labels 1 = real, 0 = fake.
A sample is predicted real iff score >= threshold."""
import numpy as np
from sklearn.metrics import roc_curve


def eer(scores, labels):
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def at_threshold(scores, labels, t):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred = scores >= t
    real_rec = float(pred[labels == 1].mean())
    fake_rec = float((~pred[labels == 0]).mean())
    return {'bal_acc': (real_rec + fake_rec) / 2, 'real_recall': real_rec, 'fake_recall': fake_rec}


def best_bal_acc(scores, labels):
    fpr, tpr, thr = roc_curve(labels, scores)
    ba = (tpr + 1 - fpr) / 2
    i = int(np.argmax(ba))
    return float(ba[i]), float(thr[i])
