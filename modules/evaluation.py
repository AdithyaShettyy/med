"""Evaluation utilities for labeled datasets."""

from typing import Callable, Dict, Iterable, List, Tuple


def _normalize_label(label) -> int:
    if isinstance(label, str):
        label_upper = label.strip().upper()
        if label_upper in {"SUSPICIOUS", "FAKE", "FORGED", "1"}:
            return 1
        return 0
    return 1 if bool(label) else 0


def _predict_label(result: Dict[str, object], threshold: float) -> int:
    status = str(result.get("status") or "").upper()
    if status in {"SUSPICIOUS", "FAKE"}:
        return 1
    if status in {"REAL", "AUTHENTIC"}:
        return 0

    score = result.get("final_score")
    try:
        return 1 if float(score) >= threshold else 0
    except (TypeError, ValueError):
        return 0


def evaluate_dataset(
    samples: Iterable[Tuple[str, object]],
    predictor: Callable[[str], Dict[str, object]],
    threshold: float = 0.5,
) -> Dict[str, object]:
    tp = fp = tn = fn = 0
    results: List[Dict[str, object]] = []

    for path, label in samples:
        prediction = predictor(path)
        true_label = _normalize_label(label)
        pred_label = _predict_label(prediction, threshold)

        if true_label == 1 and pred_label == 1:
            tp += 1
        elif true_label == 0 and pred_label == 1:
            fp += 1
        elif true_label == 0 and pred_label == 0:
            tn += 1
        elif true_label == 1 and pred_label == 0:
            fn += 1

        results.append(
            {
                "path": path,
                "label": true_label,
                "prediction": pred_label,
                "status": prediction.get("status"),
                "final_score": prediction.get("final_score"),
            }
        )

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
        "results": results,
    }
