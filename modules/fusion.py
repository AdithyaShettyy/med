"""Weighted fusion and explainability helpers for MedForge."""

from typing import Dict, Iterable, List, Optional

FUSION_WEIGHTS = {
    "image": 0.3,
    "ocr": 0.2,
    "metadata": 0.35,
    "structure": 0.15,
}

NEUTRAL_SCORE = 0.5
DEFAULT_THRESHOLD = 0.43


def _safe_float(value: Optional[float], default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def normalize_module_scores(
    module_scores: Dict[str, Optional[float]],
    weights: Dict[str, float],
    neutral_score: float = NEUTRAL_SCORE,
) -> Dict[str, float]:
    normalized = {}
    for key in weights.keys():
        normalized[key] = _safe_float(module_scores.get(key), neutral_score)
    return normalized


def _describe_contribution(contribution: float, total: float) -> str:
    if total <= 0:
        return "no influence"
    share = contribution / total
    if share >= 0.4:
        return "high influence"
    if share >= 0.2:
        return "moderate influence"
    if share > 0:
        return "low influence"
    return "no influence"


def compute_confidence(final_score: float) -> float:
    return float(min(100.0, abs(final_score - 0.5) * 2.0 * 100.0))


def compute_weighted_fusion(
    module_scores: Dict[str, Optional[float]],
    weights: Dict[str, float] = FUSION_WEIGHTS,
    threshold: float = DEFAULT_THRESHOLD,
    hard_flags: Optional[Dict[str, bool]] = None,
) -> Dict[str, object]:
    normalized_scores = normalize_module_scores(module_scores, weights)
    contributions = {
        key: float(weights.get(key, 0.0)) * normalized_scores.get(key, 0.0)
        for key in weights.keys()
    }
    total_contribution = float(sum(contributions.values()))
    contribution_labels = {
        key: _describe_contribution(value, total_contribution)
        for key, value in contributions.items()
    }
    final_score = total_contribution
    hard_override = False
    hard_reasons: List[str] = []
    if hard_flags:
        if hard_flags.get("metadata_suspicious"):
            hard_override = True
            hard_reasons.append("metadata_suspicious")

    if hard_override:
        final_score = max(float(final_score), float(threshold))
        status = "SUSPICIOUS"
    else:
        status = "SUSPICIOUS" if final_score >= threshold else "REAL"

    return {
        "final_score": float(final_score),
        "status": status,
        "confidence": compute_confidence(final_score),
        "weights": dict(weights),
        "normalized_scores": normalized_scores,
        "contribution": contribution_labels,
        "contribution_values": contributions,
        "hard_override": hard_override,
        "hard_override_reasons": hard_reasons,
    }


def build_explanation(
    module_scores: Dict[str, Optional[float]],
    ocr_comparison: Optional[Dict[str, object]] = None,
    metadata_analysis: Optional[Dict[str, object]] = None,
    structure_flags: Optional[Iterable[str]] = None,
    image_anomalies: Optional[Dict[str, object]] = None,
) -> List[str]:
    explanation: List[str] = []

    normalized_scores = normalize_module_scores(module_scores, FUSION_WEIGHTS)

    if ocr_comparison:
        mismatches = ocr_comparison.get("mismatches") or []
        comparison_status = ocr_comparison.get("comparison_status")
        mismatch_score = _safe_float(ocr_comparison.get("mismatch_score"), 0.0)
        has_numeric_mismatch = any(
            mismatch.get("type") == "numeric_mismatch" for mismatch in mismatches
        )

        if mismatch_score >= 0.65 or has_numeric_mismatch:
            explanation.append("CRITICAL: OCR mismatch detected in numeric values.")
        elif mismatches:
            explanation.append("OCR mismatch detected between scanned and embedded text.")
        elif comparison_status == "not_comparable":
            explanation.append("OCR comparison skipped due to missing embedded text.")
        else:
            explanation.append("OCR and embedded text are largely consistent.")

    if metadata_analysis:
        if metadata_analysis.get("suspicious"):
            explanation.append("Metadata indicates potential editing or non-standard authoring tools.")
        else:
            explanation.append("Metadata appears consistent with expected sources.")

    if structure_flags is not None:
        flags = list(structure_flags)
        if flags:
            explanation.append(
                "Structural anomalies detected: " + ", ".join(flags)
            )
        else:
            explanation.append("No structural anomalies found in the PDF structure.")

    if image_anomalies:
        count = image_anomalies.get("count") or 0
        if count > 0:
            explanation.append("Handwriting anomalies detected in image regions.")
        else:
            explanation.append("No handwriting anomalies detected in image regions.")

    image_score = normalized_scores.get("image", NEUTRAL_SCORE)
    if image_score >= 0.65:
        explanation.append("Image model signals indicate elevated manipulation likelihood.")
    elif image_score <= 0.35:
        explanation.append("Image model signals indicate low manipulation likelihood.")

    if not explanation:
        explanation.append("No explainability signals were generated.")

    return explanation
