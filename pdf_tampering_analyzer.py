"""
PDF tampering analyzer using structural and metadata signals.

This module is intentionally simple and modular so it can be reused by
larger forgery-detection pipelines.

Required libraries:
- PyMuPDF (fitz)
- pdfminer.six (optional but recommended for text extraction)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import fitz

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text

    PDFMINER_AVAILABLE = True
except Exception:
    pdfminer_extract_text = None
    PDFMINER_AVAILABLE = False


LOGGER = logging.getLogger("medforge.pdf_tampering")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)


@dataclass
class TamperingThresholds:
    """Thresholds used by the rule-based anomaly detector."""

    object_count_threshold: int = 2500
    object_per_page_threshold: int = 350
    font_threshold: int = 8
    metadata_days_threshold: int = 30
    max_text_chars: int = 4000


def _safe_int(value: Optional[str], default: int) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _parse_pdf_date(date_value: Optional[str]) -> Optional[datetime]:
    """
    Parse common PDF date format (for example: D:20240130153000).
    """
    if not date_value:
        return None

    raw = str(date_value).strip()
    if raw.startswith("D:"):
        raw = raw[2:]

    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) < 8:
        return None

    try:
        year = _safe_int(digits[0:4], 1970)
        month = _safe_int(digits[4:6], 1)
        day = _safe_int(digits[6:8], 1)
        hour = _safe_int(digits[8:10], 0) if len(digits) >= 10 else 0
        minute = _safe_int(digits[10:12], 0) if len(digits) >= 12 else 0
        second = _safe_int(digits[12:14], 0) if len(digits) >= 14 else 0
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def _to_iso_or_none(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.isoformat(sep=" ", timespec="seconds")


def extract_metadata(doc: fitz.Document) -> Dict[str, Optional[str]]:
    """Extract key metadata fields needed for structural tampering checks."""
    meta = doc.metadata or {}
    creation_raw = meta.get("creationDate")
    modification_raw = meta.get("modDate")

    creation_dt = _parse_pdf_date(creation_raw)
    modification_dt = _parse_pdf_date(modification_raw)

    return {
        "creator": meta.get("creator") or meta.get("author"),
        "producer": meta.get("producer"),
        "creation_date": _to_iso_or_none(creation_dt) or creation_raw,
        "modification_date": _to_iso_or_none(modification_dt) or modification_raw,
        "_creation_dt": creation_dt,
        "_modification_dt": modification_dt,
    }


def extract_fonts_used(doc: fitz.Document) -> Set[str]:
    """Collect unique fonts across all pages."""
    fonts: Set[str] = set()

    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)
        try:
            page_fonts = page.get_fonts(full=True)
        except Exception:
            page_fonts = []

        for font_tuple in page_fonts:
            # PyMuPDF returns tuples like:
            # (xref, ext, type, basefont, name, encoding, referencer)
            font_name = None
            if len(font_tuple) > 3 and font_tuple[3]:
                font_name = str(font_tuple[3])
            elif len(font_tuple) > 2 and font_tuple[2]:
                font_name = str(font_tuple[2])

            if font_name:
                fonts.add(font_name)

    return fonts


def extract_structure_info(doc: fitz.Document) -> Dict[str, object]:
    """Extract structural signals from PDF internals."""
    fonts = extract_fonts_used(doc)

    return {
        "object_count": int(doc.xref_length()),
        "num_pages": int(doc.page_count),
        "fonts": sorted(fonts),
        "font_count": len(fonts),
    }


def extract_embedded_text(
    pdf_path: str,
    doc: fitz.Document,
    max_chars: int,
    logger: logging.Logger,
) -> str:
    """
    Extract embedded text using pdfminer first, then fallback to fitz.
    """
    extracted_text = ""

    if PDFMINER_AVAILABLE and pdfminer_extract_text is not None:
        try:
            extracted_text = pdfminer_extract_text(pdf_path) or ""
            logger.info("Embedded text extracted using pdfminer")
        except Exception as exc:
            logger.warning("pdfminer extraction failed, using fitz fallback: %s", exc)

    if not extracted_text:
        text_chunks: List[str] = []
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            text_chunks.append(page.get_text("text"))
        extracted_text = "\n".join(text_chunks)
        logger.info("Embedded text extracted using fitz fallback")

    extracted_text = extracted_text.strip()
    if len(extracted_text) > max_chars:
        logger.info(
            "Truncating extracted text from %d to %d characters",
            len(extracted_text),
            max_chars,
        )
        extracted_text = extracted_text[:max_chars]

    return extracted_text


def detect_anomalies(
    metadata: Dict[str, object],
    structure: Dict[str, object],
    thresholds: TamperingThresholds,
) -> Tuple[List[str], Optional[float]]:
    """
    Apply simple rule-based anomaly detection.

    Rules:
    - High object count -> incremental_update
    - Too many fonts -> font_inconsistency
    - Large creation/modification date gap -> metadata_anomaly
    """
    flags: List[str] = []

    object_count = int(structure.get("object_count") or 0)
    num_pages = max(1, int(structure.get("num_pages") or 1))
    dynamic_object_limit = max(
        thresholds.object_count_threshold,
        thresholds.object_per_page_threshold * num_pages,
    )
    if object_count > dynamic_object_limit:
        flags.append("incremental_update")

    font_count = int(structure.get("font_count") or 0)
    if font_count > thresholds.font_threshold:
        flags.append("font_inconsistency")

    metadata_gap_days: Optional[float] = None
    creation_dt = metadata.get("_creation_dt")
    modification_dt = metadata.get("_modification_dt")
    if isinstance(creation_dt, datetime) and isinstance(modification_dt, datetime):
        metadata_gap_days = abs((modification_dt - creation_dt).total_seconds()) / 86400.0
        if metadata_gap_days > thresholds.metadata_days_threshold:
            flags.append("metadata_anomaly")

    return flags, metadata_gap_days


def compute_tampering_score(flags: List[str]) -> float:
    """Convert anomaly flags to a normalized score in [0, 1]."""
    weights = {
        "incremental_update": 0.4,
        "font_inconsistency": 0.3,
        "metadata_anomaly": 0.3,
    }

    score = 0.0
    for flag in set(flags):
        score += weights.get(flag, 0.1)

    return float(min(1.0, round(score, 4)))


def analyze_pdf_tampering(
    pdf_path: str,
    thresholds: Optional[TamperingThresholds] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, object]:
    """
    Run structural tampering analysis for a PDF.

    Output JSON shape:
    {
      "score": float,
      "flags": ["incremental_update", "font_inconsistency", "metadata_anomaly"],
      "metadata": {...}
    }
    """
    active_logger = logger or LOGGER
    active_thresholds = thresholds or TamperingThresholds()

    active_logger.info("Starting PDF tampering analysis: %s", pdf_path)

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        active_logger.error("Failed to open PDF: %s", exc)
        return {
            "score": 1.0,
            "flags": ["pdf_open_error"],
            "metadata": {
                "creator": None,
                "producer": None,
                "creation_date": None,
                "modification_date": None,
                "object_count": None,
                "num_pages": None,
                "fonts": [],
                "font_count": 0,
                "metadata_gap_days": None,
                "embedded_text": "",
                "error": str(exc),
            },
        }

    try:
        metadata = extract_metadata(doc)
        structure = extract_structure_info(doc)
        embedded_text = extract_embedded_text(
            pdf_path=pdf_path,
            doc=doc,
            max_chars=active_thresholds.max_text_chars,
            logger=active_logger,
        )

        flags, metadata_gap_days = detect_anomalies(
            metadata=metadata,
            structure=structure,
            thresholds=active_thresholds,
        )

        score = compute_tampering_score(flags)

        analysis = {
            "score": score,
            "flags": flags,
            "metadata": {
                "creator": metadata.get("creator"),
                "producer": metadata.get("producer"),
                "creation_date": metadata.get("creation_date"),
                "modification_date": metadata.get("modification_date"),
                "object_count": structure.get("object_count"),
                "num_pages": structure.get("num_pages"),
                "fonts": structure.get("fonts", []),
                "font_count": structure.get("font_count"),
                "metadata_gap_days": round(metadata_gap_days, 2)
                if metadata_gap_days is not None
                else None,
                "embedded_text": embedded_text,
            },
        }

        active_logger.info(
            "PDF tampering analysis completed: score=%s flags=%s",
            analysis["score"],
            analysis["flags"],
        )
        return analysis

    finally:
        doc.close()
