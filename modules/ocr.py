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


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"\d+\.\d+|\d+|[A-Za-z]+|[^\s]", text)


def compare_ocr_pdf_text(
    ocr_text: str,
    pdf_text: str,
    max_mismatches: int = 8,
) -> Dict[str, object]:
    ocr_tokens = _tokenize(ocr_text)
    pdf_tokens = _tokenize(pdf_text)

    if not ocr_tokens or not pdf_tokens:
        return {
            "ocr_text": ocr_text,
            "pdf_text": pdf_text,
            "mismatches": [],
            "ocr_score": 0.5,
            "comparison_status": "not_comparable",
            "similarity": 0.0,
        }

    matcher = SequenceMatcher(a=pdf_tokens, b=ocr_tokens)
    mismatches: List[Dict[str, str]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        pdf_chunk = " ".join(pdf_tokens[i1:i2]).strip()
        ocr_chunk = " ".join(ocr_tokens[j1:j2]).strip()
        if not pdf_chunk and not ocr_chunk:
            continue
        mismatches.append({"pdf": pdf_chunk, "ocr": ocr_chunk})
        if len(mismatches) >= max_mismatches:
            break

    similarity = float(matcher.ratio())
    ocr_score = float(max(0.0, min(1.0, 1.0 - similarity)))

    return {
        "ocr_text": ocr_text,
        "pdf_text": pdf_text,
        "mismatches": mismatches,
        "ocr_score": ocr_score,
        "comparison_status": "ok",
        "similarity": similarity,
    }
