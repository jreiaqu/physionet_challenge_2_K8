"""
metrics.py
==========
Vendorizado sin cambios desde src/sleepfm_clf/metrics.py del estudio de
ablaciones -- age_conditioned_auroc es la métrica oficial de ranking del reto
(compute_auroc_age en evaluate_model.py, physionetchallenges/python-example-2026)
y es la que se usó para el early-stopping/tuning de K8_bas_caisr_stage_both, así
que train_model la reusa aquí para el early-stopping interno del head.
"""
import warnings
import numpy as np
from sklearn.metrics import roc_curve


def age_conditioned_auroc(y_true, y_score, ages, delta=2.0):
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    ages = np.asarray(ages, dtype=float)

    pos_mask = y_true == 1
    neg_mask = y_true == 0

    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        warnings.warn("age_conditioned_auroc: solo una clase presente. Devolviendo np.nan.")
        return np.nan

    pos_scores = y_score[pos_mask]
    pos_ages = ages[pos_mask]
    neg_scores = y_score[neg_mask]
    neg_ages = ages[neg_mask]

    age_diff = np.abs(pos_ages[:, None] - neg_ages[None, :])
    valid = age_diff <= delta

    n_valid = int(valid.sum())
    if n_valid == 0:
        warnings.warn(f"age_conditioned_auroc: ninguna pareja con |Delta edad| <= {delta} anos. Devolviendo np.nan.")
        return np.nan

    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = (np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0)) * valid).sum()
    return float(wins) / n_valid


def find_threshold_youden(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(np.asarray(y_true, dtype=float), np.asarray(y_score, dtype=float))
    # thresholds[0] es un centinela (sklearn lo fija a np.inf / max(score)+1 segun
    # version, ver docs de roc_curve) que garantiza que la curva arranca en (0,0) --
    # NO es un umbral de decision real. Si se deja en el argmax, con validaciones
    # pequenas/degeneradas (p.ej. 2 muestras) puede "ganar" por empate en tpr-fpr=0
    # y el umbral final sale inf -> el modelo predice False siempre pase lo que pase
    # (confirmado en smoke test: probs ~0.999 clasificadas como False). Se excluye
    # del argmax y se clampa el resultado a [0,1] (las scores son sigmoides) como
    # cinturon de seguridad adicional.
    if len(thresholds) > 1:
        j = tpr - fpr
        best = int(np.argmax(j[1:])) + 1
    else:
        best = 0
    return float(np.clip(thresholds[best], 0.0, 1.0))
