"""Metric implementations shared by every evaluation.

Kept dependency-free (numpy only) and deterministic so a reported number can be
reproduced exactly from a saved run.
"""

from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------- retrieval

def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def precision_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    window = retrieved[:k]
    if not window:
        return 0.0
    return sum(1 for r in window if r in gold) / len(window)


def reciprocal_rank(retrieved: list[str], gold: set[str]) -> float:
    for i, item in enumerate(retrieved):
        if item in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum((1.0 / math.log2(i + 2)) for i, item in enumerate(retrieved[:k]) if item in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


# ---------------------------------------------------------- classification

def confusion(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    """y=1 means 'should be answered'."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Accuracy/precision/recall/F1/balanced accuracy for the answer decision.

    `fp` is the dangerous direction in a clinical system: answering something
    that should have been refused.
    """
    c = confusion(y_true, y_pred)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        **c,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
             if (precision + recall) else 0.0,
        "balanced_accuracy": round((recall + specificity) / 2, 4),
        "false_acceptance_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "false_rejection_rate": round(fn / (fn + tp), 4) if (fn + tp) else 0.0,
    }


def roc_auc(scores_pos: list[float], scores_neg: list[float]) -> float:
    """Probability a random positive scores above a random negative."""
    if not scores_pos or not scores_neg:
        return 0.0
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in scores_pos for n in scores_neg)
    return round(wins / (len(scores_pos) * len(scores_neg)), 4)


def pr_auc(scores_pos: list[float], scores_neg: list[float]) -> float:
    """Average precision over all thresholds."""
    if not scores_pos:
        return 0.0
    labelled = sorted([(s, 1) for s in scores_pos] + [(s, 0) for s in scores_neg],
                      key=lambda x: -x[0])
    tp = 0
    total_pos = len(scores_pos)
    precisions = []
    for i, (_, label) in enumerate(labelled, 1):
        if label == 1:
            tp += 1
            precisions.append(tp / i)
    return round(sum(precisions) / total_pos, 4) if precisions else 0.0


def best_threshold(scores_pos: list[float], scores_neg: list[float],
                   lo: float, hi: float, step: float) -> tuple[float, float]:
    """Threshold maximising balanced accuracy, and that accuracy."""
    best_t, best_score = lo, -1.0
    for candidate in np.arange(lo, hi, step):
        tpr = sum(1 for s in scores_pos if s >= candidate) / max(len(scores_pos), 1)
        tnr = sum(1 for s in scores_neg if s < candidate) / max(len(scores_neg), 1)
        balanced = (tpr + tnr) / 2
        if balanced > best_score:
            best_t, best_score = float(candidate), balanced
    return round(best_t, 3), round(best_score, 4)


# ---------------------------------------------------------------- variance

def bootstrap_ci(values: list[float], iterations: int = 2000,
                 seed: int = 11) -> dict:
    """Mean with a 95% bootstrap interval — a single number on 20 queries is noise."""
    if not values:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = array[rng.integers(0, len(array), size=(iterations, len(array)))].mean(axis=1)
    return {"mean": round(float(array.mean()), 4),
            "lo": round(float(np.percentile(draws, 2.5)), 4),
            "hi": round(float(np.percentile(draws, 97.5)), 4),
            "n": len(array)}


def summarise_retrieval(per_query: list[dict], k_values: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    """Aggregate per-query retrieval metrics with confidence intervals."""
    out: dict = {}
    for k in k_values:
        out[f"recall@{k}"] = bootstrap_ci([q[f"recall@{k}"] for q in per_query])
        out[f"precision@{k}"] = bootstrap_ci([q[f"precision@{k}"] for q in per_query])
        out[f"ndcg@{k}"] = bootstrap_ci([q[f"ndcg@{k}"] for q in per_query])
    out["mrr"] = bootstrap_ci([q["mrr"] for q in per_query])
    out["top1"] = bootstrap_ci([q["top1"] for q in per_query])
    return out
