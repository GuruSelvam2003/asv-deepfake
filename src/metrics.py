"""Detection metrics. Scores: higher = more bonafide. Labels: 1 = bonafide, 0 = spoof."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score


def compute_eer(scores, labels):
    """Equal Error Rate and the threshold where FAR == FRR.

    FAR (false acceptance) = spoof accepted as bonafide
    FRR (false rejection)  = bonafide rejected as spoof
    """
    scores, labels = np.asarray(scores), np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    # linear interpolation between the two closest operating points
    if i + 1 < len(fpr) and (fpr[i] - fnr[i]) * (fpr[i + 1] - fnr[i + 1]) < 0:
        a = (fnr[i] - fpr[i]) / ((fpr[i + 1] - fpr[i]) - (fnr[i + 1] - fnr[i]))
        eer = fpr[i] + a * (fpr[i + 1] - fpr[i])
    else:
        eer = (fpr[i] + fnr[i]) / 2
    return float(eer), float(thr[i])


def summarize(scores, labels, threshold=0.0):
    scores, labels = np.asarray(scores), np.asarray(labels)
    eer, eer_thr = compute_eer(scores, labels)
    pred = (scores >= threshold).astype(int)
    pred_eer = (scores >= eer_thr).astype(int)
    out = {
        "n": int(len(labels)),
        "n_bonafide": int(labels.sum()),
        "n_spoof": int((1 - labels).sum()),
        "eer_%": 100 * eer,
        "auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan"),
        "acc_%@0": 100 * float((pred == labels).mean()),
        "balanced_acc_%@0": 100 * 0.5 * (float((pred[labels == 1] == 1).mean())
                                        + float((pred[labels == 0] == 0).mean())),
        "acc_%@eer_thr": 100 * float((pred_eer == labels).mean()),
        "eer_threshold": eer_thr,
    }
    return out


def per_attack_eer(scores, labels, attacks):
    """EER of each spoofing attack (A01..A19) against all bonafide trials."""
    scores, labels, attacks = map(np.asarray, (scores, labels, attacks))
    bona = scores[labels == 1]
    rows = []
    for a in sorted(set(attacks[labels == 0])):
        sp = scores[attacks == a]
        s = np.concatenate([bona, sp])
        l = np.concatenate([np.ones_like(bona), np.zeros_like(sp)])
        rows.append({"attack": a, "n_spoof": len(sp), "eer_%": 100 * compute_eer(s, l)[0]})
    return pd.DataFrame(rows)
