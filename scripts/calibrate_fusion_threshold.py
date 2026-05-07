"""Calibrate fusion threshold using a validation split."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_pipeline import process_input


def _normalize_label(label: object) -> int:
    if isinstance(label, str):
        upper = label.strip().upper()
        if upper in {"SUSPICIOUS", "FAKE", "FORGED", "1"}:
            return 1
        return 0
    return 1 if bool(label) else 0


def _evaluate_threshold(scores: List[float], labels: List[int], threshold: float) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for score, label in zip(scores, labels):
        pred = 1 if score >= threshold else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        elif label == 1 and pred == 0:
            fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _load_samples(
    metadata_path: Path,
    dataset_root: Path,
    split: str,
    max_samples: int | None,
    seed: int,
) -> List[Tuple[Path, int]]:
    records: List[Tuple[Path, int]] = []

    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if split and entry.get("split") != split:
                continue
            rel_path = entry.get("file")
            if not rel_path:
                continue
            label = _normalize_label(entry.get("label"))
            records.append((dataset_root / rel_path, label))

    rng = random.Random(seed)
    rng.shuffle(records)

    if max_samples:
        return records[:max_samples]
    return records


def _grid_search_threshold(
    scores: List[float],
    labels: List[int],
    start: float,
    end: float,
    step: float,
) -> Tuple[float, Dict[str, float]]:
    best_threshold = start
    best_metrics = _evaluate_threshold(scores, labels, start)

    threshold = start
    while threshold <= end + 1e-9:
        metrics = _evaluate_threshold(scores, labels, threshold)
        if metrics["f1"] > best_metrics["f1"]:
            best_metrics = metrics
            best_threshold = threshold
        threshold = round(threshold + step, 6)

    return best_threshold, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate fusion threshold on validation data.")
    parser.add_argument(
        "--metadata",
        default="data/prescription_dataset_multitheme/metadata.jsonl",
        help="Path to metadata.jsonl",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Dataset root (defaults to metadata.jsonl parent)",
    )
    parser.add_argument("--split", default="val", help="Split name to use")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=float, default=0.2)
    parser.add_argument("--end", type=float, default=0.8)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--output", default=None, help="Optional JSON output path")

    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    dataset_root = Path(args.dataset_root) if args.dataset_root else metadata_path.parent

    samples = _load_samples(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    scores: List[float] = []
    labels: List[int] = []
    errors = 0

    for path, label in samples:
        result = process_input(str(path))
        if result.get("status") == "error":
            errors += 1
            continue
        score = result.get("final_score")
        if score is None:
            errors += 1
            continue
        try:
            scores.append(float(score))
            labels.append(int(label))
        except (TypeError, ValueError):
            errors += 1

    if not scores:
        print("No valid samples to calibrate.")
        return

    best_threshold, best_metrics = _grid_search_threshold(
        scores,
        labels,
        start=args.start,
        end=args.end,
        step=args.step,
    )
    default_metrics = _evaluate_threshold(scores, labels, 0.5)

    summary = {
        "samples": len(scores),
        "errors": errors,
        "best_threshold": best_threshold,
        "best_metrics": best_metrics,
        "default_threshold": 0.5,
        "default_metrics": default_metrics,
        "search": {
            "start": args.start,
            "end": args.end,
            "step": args.step,
        },
    }

    print(json.dumps(summary, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
