"""Calibration and ranking metrics."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def brier_score(probabilities: Sequence[float], outcomes: Sequence[int]) -> float:
    if not probabilities:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / len(probabilities)


def expected_calibration_error(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    n_bins: int = 10,
) -> float:
    if not probabilities:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probabilities, outcomes):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, y))
    ece = 0.0
    n = len(probabilities)
    for bucket in bins:
        if not bucket:
            continue
        conf = sum(p for p, _ in bucket) / len(bucket)
        acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - conf)
    return ece


def dcg(relevances: Sequence[float]) -> float:
    total = 0.0
    for i, rel in enumerate(relevances, start=1):
        total += (2**rel - 1) / math.log2(i + 1)
    return total


def ndcg(predicted: Sequence[str], ideal: Sequence[str], gains: dict[str, float] | None = None) -> float:
    gains = gains or {item: float(len(ideal) - i) for i, item in enumerate(ideal)}
    pred_rels = [gains.get(item, 0.0) for item in predicted]
    ideal_rels = sorted((gains.get(item, 0.0) for item in ideal), reverse=True)
    denom = dcg(ideal_rels)
    if denom == 0:
        return 0.0
    return dcg(pred_rels) / denom


def top1(predicted: Sequence[str], ideal: Sequence[str]) -> float:
    if not predicted or not ideal:
        return 0.0
    return 1.0 if predicted[0] == ideal[0] else 0.0


def field_f1(predicted: dict, expected: dict) -> dict[str, float]:
    keys = set(predicted) | set(expected)
    if not keys:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = fp = fn = 0
    for key in keys:
        pv = _norm(predicted.get(key))
        ev = _norm(expected.get(key))
        if ev and pv and pv == ev:
            tp += 1
        elif pv and pv != ev:
            fp += 1
            if ev:
                fn += 1
        elif ev and not pv:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _norm(value) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def percentile(values: Iterable[float], p: float) -> float:
    data = sorted(values)
    if not data:
        return 0.0
    if len(data) == 1:
        return float(data[0])
    k = (len(data) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(data[lo])
    return float(data[lo] * (hi - k) + data[hi] * (k - lo))


def threshold_sweep(
    confidences: Sequence[float],
    correct: Sequence[bool],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    thresholds = list(thresholds or [0.5, 0.6, 0.7, 0.8, 0.9])
    rows = []
    n = len(confidences) or 1
    for t in thresholds:
        kept = [(c, ok) for c, ok in zip(confidences, correct) if c >= t]
        coverage = len(kept) / n
        acc = (sum(1 for _, ok in kept if ok) / len(kept)) if kept else 0.0
        fallback_rate = 1.0 - coverage
        rows.append(
            {
                "threshold": t,
                "coverage": round(coverage, 4),
                "accuracy_when_kept": round(acc, 4),
                "fallback_rate": round(fallback_rate, 4),
            }
        )
    return rows
