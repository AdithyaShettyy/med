"""PDF structural tampering analysis utilities."""

import os
from typing import Any, Dict

from pdf_tampering_analyzer import analyze_pdf_tampering, TamperingThresholds


def _get_env_int(var_name: str, default: int) -> int:
    try:
        return int(os.getenv(var_name, str(default)))
    except (TypeError, ValueError):
        return default


def run_tampering_analysis(pdf_path: str) -> Dict[str, Any]:
    thresholds = TamperingThresholds(
        object_count_threshold=_get_env_int("MEDFORGE_OBJECT_COUNT_THRESHOLD", 2500),
        object_per_page_threshold=_get_env_int("MEDFORGE_OBJECTS_PER_PAGE_THRESHOLD", 350),
        font_threshold=_get_env_int("MEDFORGE_FONT_THRESHOLD", 8),
        metadata_days_threshold=_get_env_int("MEDFORGE_METADATA_DAYS_THRESHOLD", 30),
        max_text_chars=_get_env_int("MEDFORGE_PDF_TEXT_MAX_CHARS", 4000),
    )

    return analyze_pdf_tampering(pdf_path, thresholds=thresholds)


def score_structure(tampering_analysis: Dict[str, Any]) -> float:
    if not tampering_analysis:
        return 0.5
    return float(tampering_analysis.get("score", 0.0))
