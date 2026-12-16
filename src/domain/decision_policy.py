from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluar_umbral_clasificacion(
    y_true: np.ndarray,
    probabilidades: np.ndarray,
    umbral: float,
    costo_fn: int = 5000,
    costo_fp: int = 250,
) -> dict[str, float | int]:
    """Calcula métricas completas y costo operativo J para un umbral dado."""
    y_pred = (probabilidades >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(umbral),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "ROC_AUC": float(roc_auc_score(y_true, probabilidades)),
        "AP": float(average_precision_score(y_true, probabilidades)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tasa_alertas": float(y_pred.mean()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "J": int(costo_fn * fn + costo_fp * fp),
    }


def seleccionar_umbral_operativo(
    y_val: np.ndarray,
    p_val: np.ndarray,
    costo_fn: int = 5000,
    costo_fp: int = 250,
    precision_minima: float | None = None,
    tasa_alerta_maxima: float = 0.60,
) -> dict[str, float | int]:
    """
    Selecciona el umbral óptimo en validación evitando ganadores degenerados (alerta=1.0).

    Aplica la mejora D del diagnóstico:
    1. Exige una precisión mínima (por defecto max(0.15, 1.25 * tasa_base)) y tasa de alertas <= 60%.
    2. Si ningún umbral cumple esa precisión estricta, relaja a precision > tasa_base y tasa_alerta <= 60%,
       eligiendo el menor costo J con desempate por F1.
    3. Como último recurso, maximiza F1 sujeto a tasa_alerta <= 60%.
    """
    tasa_base = float(np.mean(y_val))
    prec_req = precision_minima if precision_minima is not None else max(0.15, 1.25 * tasa_base)

    umbrales = np.round(np.r_[np.arange(0.03, 0.15, 0.01), np.arange(0.15, 0.90, 0.05)], 3)
    candidatos = [evaluar_umbral_clasificacion(y_val, p_val, float(u), costo_fn, costo_fp) for u in umbrales]

    viables = [
        c
        for c in candidatos
        if c["precision"] >= prec_req and c["tasa_alertas"] <= tasa_alerta_maxima and c["recall"] > 0.0
    ]
    if viables:
        return min(viables, key=lambda c: (c["J"], -c["F1"]))

    superiores_azar = [
        c
        for c in candidatos
        if c["precision"] > tasa_base and c["tasa_alertas"] <= tasa_alerta_maxima and c["recall"] >= 0.20
    ]
    if superiores_azar:
        return min(superiores_azar, key=lambda c: (c["J"], -c["F1"]))

    acotados = [c for c in candidatos if c["tasa_alertas"] <= tasa_alerta_maxima and c["recall"] > 0.0]
    if acotados:
        return max(acotados, key=lambda c: (c["F1"], -c["J"]))

    return min(candidatos, key=lambda c: (c["J"], -c["F1"]))


def clasificar_nivel_alerta(probabilidad: float, umbral_alerta: float, umbral_vigilancia: float) -> str:
    """Mapea probabilidad continua a nivel operativo de alerta temprana."""
    if probabilidad >= umbral_alerta:
        return "ALERTA_ROJA"
    if probabilidad >= umbral_vigilancia:
        return "VIGILANCIA"
    return "NORMAL"
