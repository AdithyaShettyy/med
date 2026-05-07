"""OCR extraction and OCR-vs-PDF text comparison utilities."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Dict, List, Optional

import cv2
import fitz
import numpy as np

from ocr_module import extract_text_from_image


def extract_ocr_text_from_image(image_input, config_mode: str = "medical") -> str:
    try:
        result = extract_text_from_image(image_input, config_mode=config_mode)
        return (result or {}).get("text", "") or ""
    except Exception:
        return ""


def _pixmap_to_bgr(pix: fitz.Pixmap) -> np.ndarray:
    img = np.frombuffer(pix.samples, dtype=np.uint8)
    img = img.reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def extract_ocr_text_from_pdf(
    pdf_path: str,
    max_pages: int = 1,
    dpi: int = 200,
    config_mode: str = "medical",
) -> str:
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return ""

    text_chunks: List[str] = []
    zoom = dpi / 72.0
    try:
        for page_index in range(min(max_pages, doc.page_count)):
            page = doc.load_page(page_index)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            img = _pixmap_to_bgr(pix)
            page_text = extract_ocr_text_from_image(img, config_mode=config_mode)
            if page_text:
                text_chunks.append(page_text)
    finally:
        doc.close()

    return "\n".join(text_chunks).strip()


def extract_embedded_text(pdf_path: str, max_chars: int = 4000) -> str:
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return ""

    try:
        text_chunks: List[str] = []
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            text_chunks.append(page.get_text("text"))
        combined = "\n".join(text_chunks).strip()
        if len(combined) > max_chars:
            return combined[:max_chars]
        return combined
    finally:
        doc.close()


_TOKEN_PATTERN = re.compile(r"\d+\.\d+|\d+|[a-z]+")
_NUMERIC_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s\.]", " ", lowered)
    cleaned = re.sub(r"(?<!\d)\.(?!\d)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _tokenize(text: str) -> List[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []
    return _TOKEN_PATTERN.findall(normalized)


def _extract_numeric_tokens(tokens: List[str]) -> List[str]:
    return [token for token in tokens if _NUMERIC_PATTERN.match(token)]


def _classify_mismatch(pdf_tokens: List[str], ocr_tokens: List[str]) -> str:
    if pdf_tokens and not ocr_tokens:
        return "missing_in_ocr"
    if ocr_tokens and not pdf_tokens:
        return "extra_in_ocr"

    pdf_numbers = _extract_numeric_tokens(pdf_tokens)
    ocr_numbers = _extract_numeric_tokens(ocr_tokens)
    if pdf_numbers and ocr_numbers and pdf_numbers != ocr_numbers:
        return "numeric_mismatch"

    return "word_mismatch"


def compare_ocr_pdf_text(
    ocr_text: str,
    pdf_text: str,
    max_mismatches: int = 8,
) -> Dict[str, object]:
    normalized_ocr_text = _normalize_text(ocr_text)
    normalized_pdf_text = _normalize_text(pdf_text)
    ocr_tokens = _tokenize(ocr_text)
    pdf_tokens = _tokenize(pdf_text)

    if not ocr_tokens or not pdf_tokens:
        return {
            "ocr_text": ocr_text,
            "pdf_text": pdf_text,
            "normalized_ocr_text": normalized_ocr_text,
            "normalized_pdf_text": normalized_pdf_text,
            "ocr_tokens": ocr_tokens,
            "pdf_tokens": pdf_tokens,
            "mismatch_spans": [],
            "mismatches": [],
            "mismatch_score": 0.0,
            "ocr_score": 0.5,
            "comparison_status": "not_comparable",
            "similarity": 0.0,
            "mismatch_summary": {},
        }

    matcher = SequenceMatcher(a=pdf_tokens, b=ocr_tokens)
    mismatches: List[Dict[str, str]] = []
    mismatch_spans: List[Dict[str, int]] = []
    mismatch_summary = {
        "numeric_mismatch": 0,
        "word_mismatch": 0,
        "missing_in_ocr": 0,
        "extra_in_ocr": 0,
    }
    weighted_mismatch_tokens = 0.0
    total_tokens = max(len(pdf_tokens), len(ocr_tokens))
    max_spans = 200

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        pdf_chunk_tokens = pdf_tokens[i1:i2]
        ocr_chunk_tokens = ocr_tokens[j1:j2]
        if not pdf_chunk_tokens and not ocr_chunk_tokens:
            continue

        mismatch_type = _classify_mismatch(pdf_chunk_tokens, ocr_chunk_tokens)
        mismatch_summary[mismatch_type] = mismatch_summary.get(mismatch_type, 0) + 1

        max_len = max(len(pdf_chunk_tokens), len(ocr_chunk_tokens), 1)
        weight = 1.0
        if mismatch_type == "numeric_mismatch":
            weight = 1.5
        elif mismatch_type in {"missing_in_ocr", "extra_in_ocr"}:
            weight = 1.2

        weighted_mismatch_tokens += weight * max_len

        if len(mismatch_spans) < max_spans:
            mismatch_spans.append({
                "pdf_start": i1,
                "pdf_end": i2,
                "ocr_start": j1,
                "ocr_end": j2,
                "type": mismatch_type,
            })

        if len(mismatches) < max_mismatches:
            mismatches.append({
                "pdf": " ".join(pdf_chunk_tokens).strip(),
                "ocr": " ".join(ocr_chunk_tokens).strip(),
                "type": mismatch_type,
            })

    mismatch_score = min(1.0, weighted_mismatch_tokens / max(1, total_tokens))
    similarity = float(matcher.ratio())
    ocr_score = float(min(1.0, max(mismatch_score, 1.0 - similarity)))

    return {
        "ocr_text": ocr_text,
        "pdf_text": pdf_text,
        "normalized_ocr_text": normalized_ocr_text,
        "normalized_pdf_text": normalized_pdf_text,
        "ocr_tokens": ocr_tokens,
        "pdf_tokens": pdf_tokens,
        "mismatch_spans": mismatch_spans,
        "mismatches": mismatches,
        "mismatch_score": mismatch_score,
        "ocr_score": ocr_score,
        "comparison_status": "ok",
        "similarity": similarity,
        "mismatch_summary": mismatch_summary,
    }
