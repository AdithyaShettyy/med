"""
🔗 UNIFIED PIPELINE - Final Integration Layer

Provides a single function to process ANY input (image or PDF) and returns
comprehensive analysis results in a standardized format.

⚠️  STRICT COMPLIANCE:
- Does NOT modify any existing functions
- Does NOT change model logic or preprocessing
- Uses only existing APIs from main.py, pdf_processor.py, ocr_module.py, heatmap_visualization.py
- Safe error handling throughout
- Modular and extensible design

Usage:
    from unified_pipeline import process_input
    
    result = process_input("prescription.jpg")
    result = process_input("document.pdf")
    print(result)
"""

import os
import json
from typing import Dict, Any, Optional, List
from pathlib import Path
import numpy as np
import cv2
from datetime import datetime

from modules.image import analyze_image
from modules.ocr import (
    extract_ocr_text_from_image,
    extract_ocr_text_from_pdf,
    extract_embedded_text,
    compare_ocr_pdf_text,
)
from modules.metadata import analyze_pdf_metadata, score_metadata
from modules.pdf_structure import run_tampering_analysis, score_structure
from modules.fusion import (
    build_explanation,
    compute_weighted_fusion,
    NEUTRAL_SCORE,
)

# ====== IMPORT EXISTING MODULES ======

# PDF processing
try:
    from pdf_processor import process_pdf, is_pdf_file
    PDF_MODULE_AVAILABLE = True
except ImportError:
    PDF_MODULE_AVAILABLE = False
    print("⚠️  Warning: pdf_processor.py module not available")

# PDF structural tampering analysis
try:
    from pdf_tampering_analyzer import analyze_pdf_tampering, TamperingThresholds

    PDF_TAMPERING_MODULE_AVAILABLE = True
except ImportError:
    PDF_TAMPERING_MODULE_AVAILABLE = False
    print("⚠️  Warning: pdf_tampering_analyzer.py module not available")


# ====== HELPER FUNCTIONS ======

def _is_valid_file(file_path: str) -> bool:
    """Check if file exists and is accessible"""
    if not file_path or not isinstance(file_path, str):
        return False
    return os.path.exists(file_path) and os.path.isfile(file_path)


def _get_file_type(file_path: str) -> str:
    """
    Determine file type (pdf, image, unknown).
    
    Returns: 'pdf', 'image', or 'unknown'
    """
    if not file_path:
        return 'unknown'
    
    ext = Path(file_path).suffix.lower()
    
    if ext == '.pdf':
        return 'pdf'
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    if ext in image_extensions:
        return 'image'
    
    return 'unknown'


def _safe_load_image(file_path: str) -> Optional[np.ndarray]:
    """Safely load image from file"""
    try:
        if not _is_valid_file(file_path):
            return None
        img = cv2.imread(file_path)
        return img if img is not None else None
    except Exception:
        return None


def _get_env_int(var_name: str, default: int) -> int:
    """Read integer thresholds from environment safely."""
    try:
        return int(os.getenv(var_name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_env_float(var_name: str, default: float) -> float:
    """Read float thresholds from environment safely."""
    try:
        return float(os.getenv(var_name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _safe_float(value: Optional[float], default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _build_hard_flags(metadata_analysis: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    if not metadata_analysis:
        return {}
    suspicious = bool(metadata_analysis.get("suspicious"))
    risk_level = str(metadata_analysis.get("risk_level") or "").lower()
    if risk_level == "high":
        suspicious = True
    return {
        "metadata_suspicious": suspicious,
    }


OCR_MISMATCH_THRESHOLD = _get_env_float("MEDFORGE_OCR_CRITICAL_THRESHOLD", 0.65)
OCR_MISMATCH_BOOST = _get_env_float("MEDFORGE_OCR_MISMATCH_BOOST", 0.08)


def _run_pdf_structural_tampering_analysis(pdf_path: str) -> Dict[str, Any]:
    """
    Run PDF structural tampering analyzer with tunable thresholds.

    Environment variables for tuning:
    - MEDFORGE_OBJECT_COUNT_THRESHOLD
    - MEDFORGE_OBJECTS_PER_PAGE_THRESHOLD
    - MEDFORGE_FONT_THRESHOLD
    - MEDFORGE_METADATA_DAYS_THRESHOLD
    - MEDFORGE_PDF_TEXT_MAX_CHARS
    """
    fallback_result = {
        "score": 0.0,
        "flags": [],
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
        },
    }

    if not PDF_TAMPERING_MODULE_AVAILABLE:
        fallback_result["flags"] = ["tampering_module_unavailable"]
        return fallback_result

    try:
        return run_tampering_analysis(pdf_path)
    except Exception as e:
        print(f"⚠️  Structural PDF tampering analysis failed: {str(e)}")
        fallback_result["flags"] = ["tampering_analysis_error"]
        fallback_result["metadata"]["error"] = str(e)
        return fallback_result


def _apply_ocr_mismatch_boost(
    ocr_score: float,
    ocr_comparison: Dict[str, Any],
    threshold: float = OCR_MISMATCH_THRESHOLD,
    boost: float = OCR_MISMATCH_BOOST,
) -> float:
    mismatch_score = _safe_float(ocr_comparison.get("mismatch_score"), 0.0)
    adjusted_score = max(ocr_score, mismatch_score)
    if mismatch_score >= threshold:
        ocr_comparison["critical"] = True
        return min(1.0, adjusted_score + boost)
    ocr_comparison["critical"] = False
    return adjusted_score


def _compute_final_score(forgery_score: Optional[float], comofod_score: Optional[float],
                        embedding_score: Optional[float]) -> Dict[str, Any]:
    """
    Compute final status and score using voting logic.
    
    Returns:
        {
            "status": "REAL" or "SUSPICIOUS",
            "final_score": float (0-1),
            "confidence": float (0-100),
            "votes": int (0-3, how many models flagged as suspicious)
        }
    """
    votes = 0
    scores = []
    
    if forgery_score is not None:
        scores.append(forgery_score)
        if forgery_score > 0.5:
            votes += 1
    
    if comofod_score is not None:
        scores.append(comofod_score)
        if comofod_score > 0.5:
            votes += 1
    
    if embedding_score is not None:
        scores.append(embedding_score)
        if embedding_score > 0.5:
            votes += 1
    
    # Compute final score
    final_score = float(np.mean(scores)) if scores else 0.5
    
    # Determine status
    status = "SUSPICIOUS" if votes >= 2 else "REAL"
    
    # Confidence calculation
    confidence = min(100, abs(final_score - 0.5) * 2 * 100)
    
    return {
        "status": status,
        "final_score": float(final_score),
        "confidence": float(confidence),
        "votes": int(votes),
        "votes_total": len([s for s in [forgery_score, comofod_score, embedding_score] if s is not None])
    }


def _aggregate_page_image_score(pages: List[Dict[str, Any]]) -> float:
    scores: List[float] = []
    for page in pages:
        module_scores = page.get("module_scores") or {}
        if isinstance(module_scores, dict) and module_scores.get("image") is not None:
            try:
                scores.append(float(module_scores.get("image")))
                continue
            except (TypeError, ValueError):
                pass

        predictions = page.get("predictions") or {}
        if predictions.get("ensemble") is not None:
            try:
                scores.append(float(predictions.get("ensemble")))
                continue
            except (TypeError, ValueError):
                pass

        model_scores = page.get("models") or {}
        numeric_scores = [
            float(value)
            for value in model_scores.values()
            if value is not None
        ]
        if numeric_scores:
            scores.append(float(np.mean(numeric_scores)))

    return float(np.mean(scores)) if scores else NEUTRAL_SCORE


def _process_scanned_page(image_path: str) -> Dict[str, Any]:
    image_analysis = analyze_image(image_path)
    module_scores = {
        "image": float(image_analysis.get("image_score", NEUTRAL_SCORE)),
        "ocr": NEUTRAL_SCORE,
        "metadata": NEUTRAL_SCORE,
        "structure": NEUTRAL_SCORE,
    }
    hard_flags = _build_hard_flags(metadata_analysis)
    fusion = compute_weighted_fusion(module_scores, hard_flags=hard_flags)

    return {
        "status": fusion["status"],
        "final_score": fusion["final_score"],
        "confidence": fusion["confidence"],
        "models": image_analysis.get("models", {}),
        "anomalies": image_analysis.get("anomalies"),
        "heatmap_path": image_analysis.get("heatmap_path"),
        "module_scores": module_scores,
    }


# ====== IMAGE PROCESSING PIPELINE ======

def _process_image(image_path: str) -> Dict[str, Any]:
    """
    Complete image analysis pipeline.
    
    Uses existing functions:
    - Forgery model prediction
    - CoMoFoD model prediction
    - Embedding-based anomaly detection
    - OCR text extraction
    - Heatmap generation
    
    Args:
        image_path: Path to image file
    
    Returns:
        Image analysis result dictionary
    """
    if not _is_valid_file(image_path):
        return {
            "status": "error",
            "message": f"Image file not found or invalid: {image_path}"
        }

    try:
        print(f"🖼️  Processing image: {os.path.basename(image_path)}")

        result = {
            "file_type": "image",
            "file_name": os.path.basename(image_path),
            "file_path": image_path,
            "models": {},
            "ocr_text": None,
            "heatmap_path": None,
            "anomalies": None,
            "status": "success",
        }

        image_analysis = analyze_image(image_path)
        result["models"] = image_analysis.get("models", {})
        result["anomalies"] = image_analysis.get("anomalies")
        result["heatmap_path"] = image_analysis.get("heatmap_path")

        print("  📄 Extracting text (OCR)...")
        ocr_text = extract_ocr_text_from_image(image_path, config_mode="medical")
        result["ocr_text"] = ocr_text

        ocr_comparison = compare_ocr_pdf_text(ocr_text, "")
        ocr_score = _safe_float(ocr_comparison.get("ocr_score"), NEUTRAL_SCORE)
        ocr_score = _apply_ocr_mismatch_boost(ocr_score, ocr_comparison)

        module_scores = {
            "image": float(image_analysis.get("image_score", NEUTRAL_SCORE)),
            "ocr": ocr_score,
            "metadata": NEUTRAL_SCORE,
            "structure": NEUTRAL_SCORE,
        }

        fusion = compute_weighted_fusion(module_scores)
        result["module_scores"] = module_scores
        result["contribution"] = fusion["contribution"]
        result["final_score"] = fusion["final_score"]
        result["confidence"] = fusion["confidence"]
        result["status"] = fusion["status"]
        result["hard_override"] = fusion.get("hard_override", False)
        result["hard_override_reasons"] = fusion.get("hard_override_reasons", [])
        result["ocr_pdf_comparison"] = ocr_comparison
        result["mismatches"] = ocr_comparison.get("mismatches", [])
        result["mismatch_score"] = ocr_comparison.get("mismatch_score", 0.0)
        result["explanation"] = build_explanation(
            module_scores,
            ocr_comparison=ocr_comparison,
            metadata_analysis=None,
            structure_flags=None,
            image_anomalies=result.get("anomalies"),
        )
        result["explanations"] = result["explanation"]
        result["verdict"] = result["status"]
        result["verdict_votes"] = None
        result["verdict_votes_total"] = None

        print("  ✅ Image processed successfully")
        return result

    except Exception as e:
        return {
            "file_type": "image",
            "status": "error",
            "message": f"Error processing image: {str(e)}"
        }


# ====== PDF PROCESSING PIPELINE ======

def _process_scanned_pdf(
    pdf_path: str,
    pages_data: List[Dict],
    tampering_analysis: Optional[Dict[str, Any]] = None,
    metadata_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Aggregate results from scanned PDF pages.
    """
    result = {
        "file_type": "pdf",
        "pdf_type": "scanned",
        "file_name": os.path.basename(pdf_path),
        "file_path": pdf_path,
        "pages_count": len(pages_data),
        "pages": pages_data,
        "status": "success",
    }

    if tampering_analysis is not None:
        result["tampering_analysis"] = tampering_analysis

    if metadata_analysis is not None:
        result["metadata_analysis"] = metadata_analysis

    image_score = _aggregate_page_image_score(pages_data)
    ocr_text = extract_ocr_text_from_pdf(pdf_path, max_pages=1)
    pdf_text = extract_embedded_text(pdf_path)
    ocr_comparison = compare_ocr_pdf_text(ocr_text, pdf_text)
    ocr_score = _safe_float(ocr_comparison.get("ocr_score"), NEUTRAL_SCORE)
    ocr_score = _apply_ocr_mismatch_boost(ocr_score, ocr_comparison)

    metadata_score = score_metadata(metadata_analysis or {})
    structure_score = score_structure(tampering_analysis or {})

    module_scores = {
        "image": image_score,
        "ocr": ocr_score,
        "metadata": metadata_score,
        "structure": structure_score,
    }

    hard_flags = _build_hard_flags(metadata_analysis)
    fusion = compute_weighted_fusion(module_scores, hard_flags=hard_flags)

    result["module_scores"] = module_scores
    result["contribution"] = fusion["contribution"]
    result["final_score"] = fusion["final_score"]
    result["confidence"] = fusion["confidence"]
    result["status"] = fusion["status"]
    result["hard_override"] = fusion.get("hard_override", False)
    result["hard_override_reasons"] = fusion.get("hard_override_reasons", [])
    result["hard_override"] = fusion.get("hard_override", False)
    result["hard_override_reasons"] = fusion.get("hard_override_reasons", [])
    result["ocr_text"] = ocr_text
    result["pdf_text"] = pdf_text
    result["ocr_pdf_comparison"] = ocr_comparison
    result["mismatches"] = ocr_comparison.get("mismatches", [])
    result["mismatch_score"] = ocr_comparison.get("mismatch_score", 0.0)
    result["explanation"] = build_explanation(
        module_scores,
        ocr_comparison=ocr_comparison,
        metadata_analysis=metadata_analysis,
        structure_flags=(tampering_analysis or {}).get("flags") if tampering_analysis else None,
        image_anomalies=None,
    )
    result["explanations"] = result["explanation"]
    result["verdict"] = result["status"]

    pages_flagged = 0
    for page in pages_data:
        page_status = str(page.get("status") or page.get("verdict") or "").upper()
        if page_status in {"SUSPICIOUS", "FAKE"}:
            pages_flagged += 1
    result["pages_flagged_as_suspicious"] = pages_flagged

    return result


def _process_digital_pdf(
    pdf_path: str,
    pdf_data: Dict,
    tampering_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Process digital PDF metadata and structure.
    
    Args:
        pdf_path: Path to PDF file
        pdf_data: PDF processing result from pdf_processor
    
    Returns:
        Digital PDF analysis result
    """
    metadata = pdf_data.get("metadata", {})
    metadata_analysis = pdf_data.get("metadata_analysis", {})
    structure_analysis = pdf_data.get("structure_analysis", {})

    result = {
        "file_type": "pdf",
        "pdf_type": "digital",
        "file_name": os.path.basename(pdf_path),
        "file_path": pdf_path,
        "status": "success",
        "tampering_analysis": tampering_analysis,
        "pdf_analysis": {
            "metadata": {
                "creator": metadata.get("creator"),
                "producer": metadata.get("producer"),
                "creation_date": metadata.get("creation_date"),
                "modification_date": metadata.get("modification_date"),
                "num_pages": metadata.get("num_pages"),
            },
            "metadata_analysis": {
                "suspicious": metadata_analysis.get("suspicious", False),
                "risk_level": metadata_analysis.get("risk_level", "unknown"),
                "reasons": metadata_analysis.get("reasons", []),
            },
            "structure": {
                "num_pages": structure_analysis.get("num_pages"),
                "is_encrypted": structure_analysis.get("is_encrypted", False),
                "suspicious": structure_analysis.get("suspicious", False),
                "notes": structure_analysis.get("notes", []),
            },
        },
    }

    ocr_text = extract_ocr_text_from_pdf(pdf_path, max_pages=1)
    pdf_text = extract_embedded_text(pdf_path)
    ocr_comparison = compare_ocr_pdf_text(ocr_text, pdf_text)
    ocr_score = _safe_float(ocr_comparison.get("ocr_score"), NEUTRAL_SCORE)
    ocr_score = _apply_ocr_mismatch_boost(ocr_score, ocr_comparison)

    metadata_score = score_metadata(metadata_analysis)
    structure_score = score_structure(tampering_analysis or {})

    module_scores = {
        "image": NEUTRAL_SCORE,
        "ocr": ocr_score,
        "metadata": metadata_score,
        "structure": structure_score,
    }

    fusion = compute_weighted_fusion(module_scores)

    result["module_scores"] = module_scores
    result["contribution"] = fusion["contribution"]
    result["final_score"] = fusion["final_score"]
    result["confidence"] = fusion["confidence"]
    result["status"] = fusion["status"]
    result["ocr_text"] = ocr_text
    result["pdf_text"] = pdf_text
    result["ocr_pdf_comparison"] = ocr_comparison
    result["mismatches"] = ocr_comparison.get("mismatches", [])
    result["mismatch_score"] = ocr_comparison.get("mismatch_score", 0.0)
    result["explanation"] = build_explanation(
        module_scores,
        ocr_comparison=ocr_comparison,
        metadata_analysis=metadata_analysis,
        structure_flags=(tampering_analysis or {}).get("flags") if tampering_analysis else None,
        image_anomalies=None,
    )
    result["explanations"] = result["explanation"]
    result["verdict"] = result["status"]

    return result


def _process_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Complete PDF analysis pipeline.
    
    Handles both scanned and digital PDFs.
    
    Args:
        pdf_path: Path to PDF file
    
    Returns:
        PDF analysis result dictionary
    """
    if not _is_valid_file(pdf_path):
        return {
            "status": "error",
            "message": f"PDF file not found or invalid: {pdf_path}"
        }
    
    if not PDF_MODULE_AVAILABLE:
        return {
            "status": "error",
            "message": "PDF processing module not available. Install PyMuPDF: pip install PyMuPDF"
        }
    
    try:
        print(f"📄 Processing PDF: {os.path.basename(pdf_path)}")

        print("  🧬 Running structural tampering analysis...")
        tampering_analysis = _run_pdf_structural_tampering_analysis(pdf_path)
        print(
            f"  ✓ Structural tampering score: "
            f"{tampering_analysis.get('score', 0):.2f}"
        )
        
        _, metadata_analysis = analyze_pdf_metadata(pdf_path)

        # Process PDF
        pdf_result = process_pdf(pdf_path, image_processor=_process_scanned_page)
        
        if not pdf_result.get("success"):
            # Fallback mode: still return structural tampering analysis so UI can render.
            fallback_flags = tampering_analysis.get("flags", [])
            metadata_score = score_metadata(metadata_analysis or {})
            structure_score = score_structure(tampering_analysis or {})
            module_scores = {
                "image": NEUTRAL_SCORE,
                "ocr": NEUTRAL_SCORE,
                "metadata": metadata_score,
                "structure": structure_score,
            }
            hard_flags = _build_hard_flags(metadata_analysis)
            fusion = compute_weighted_fusion(module_scores, hard_flags=hard_flags)
            fallback_status = fusion["status"]

            explanation = build_explanation(
                module_scores,
                ocr_comparison=None,
                metadata_analysis=metadata_analysis,
                structure_flags=fallback_flags,
                image_anomalies=None,
            )

            return {
                "file_type": "pdf",
                "pdf_type": "structural_only",
                "file_name": os.path.basename(pdf_path),
                "file_path": pdf_path,
                "status": fallback_status,
                "final_score": fusion["final_score"],
                "confidence": fusion["confidence"],
                "module_scores": module_scores,
                "contribution": fusion["contribution"],
                "hard_override": fusion.get("hard_override", False),
                "hard_override_reasons": fusion.get("hard_override_reasons", []),
                "explanation": explanation,
                "explanations": explanation,
                "verdict": fallback_status,
                "mismatches": [],
                "mismatch_score": 0.0,
                "tampering_analysis": tampering_analysis,
                "pipeline_warning": "Primary PDF image/page pipeline failed; structural analysis returned.",
                "message": pdf_result.get("error", "Unknown PDF processing error"),
            }
        
        # Route based on PDF type
        pdf_type = pdf_result.get("type")
        
        if pdf_type == "scanned":
            print("  📸 Processing scanned PDF pages...")
            return _process_scanned_pdf(
                pdf_path,
                pdf_result.get("pages", []),
                tampering_analysis=tampering_analysis,
                metadata_analysis=metadata_analysis,
            )
        
        elif pdf_type == "digital":
            print("  📋 Processing digital PDF...")
            return _process_digital_pdf(
                pdf_path,
                pdf_result,
                tampering_analysis=tampering_analysis,
            )
        
        else:
            return {
                "status": "error",
                "message": f"Unknown PDF type: {pdf_type}"
            }
        
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error processing PDF: {str(e)}"
        }


# ====== MAIN UNIFIED PIPELINE FUNCTION ======

def process_input(file_path: str) -> Dict[str, Any]:
    """
    🔗 UNIFIED PIPELINE - Process ANY input file (image or PDF).
    
    Automatically detects file type and applies appropriate analysis pipeline.
    
    FUNCTIONALITY:
    
    IMAGE PIPELINE:
    - Forgery model prediction (MobileNetV2)
    - CoMoFoD model prediction (EfficientNetB0)
    - Embedding-based handwriting anomaly detection
    - OCR text extraction
    - Heatmap visualization generation
    - Multi-model voting for final verdict
    
    PDF PIPELINE - SCANNED:
    - Converts PDF pages to images
    - Applies full image pipeline to each page
    - Aggregates results across pages
    
    PDF PIPELINE - DIGITAL:
    - Metadata extraction and analysis
    - PDF structure analysis
    - Risk assessment based on metadata patterns
    
    ERROR HANDLING:
    - Safe file validation
    - Modular error recovery
    - Returns error response without crashing
    
    Args:
        file_path (str): Path to image or PDF file
    
    Returns:
        dict: Standardized result with structure:
        
        FOR IMAGES:
        {
            "status": "success" | "error",
            "file_type": "image",
            "file_name": str,
            "file_path": str,
            "status": "REAL" | "SUSPICIOUS",
            "final_score": float (0-1),
            "confidence": float (0-100),
            "verdict_votes": int (0-3),
            "verdict_votes_total": int (1-3),
            "models": {
                "forgery": float or None,
                "comofod": float or None,
                "embedding": float or None
            },
            "ocr_text": str or None,
            "heatmap_path": str or None,
            "anomalies": {
                "count": int,
                "overall_score": float,
                "regions": int
            } or None
        }
        
        FOR SCANNED PDFs:
        {
            "status": "success" | "error",
            "file_type": "pdf",
            "pdf_type": "scanned",
            "file_name": str,
            "file_path": str,
            "final_score": float,
            "status": "REAL" | "SUSPICIOUS",
            "pages_count": int,
            "pages_flagged_as_suspicious": int,
            "pages": [...]  # Per-page analysis results
        }
        
        FOR DIGITAL PDFs:
        {
            "status": "success" | "error",
            "file_type": "pdf",
            "pdf_type": "digital",
            "file_name": str,
            "file_path": str,
            "final_score": float,
            "status": "REAL" | "SUSPICIOUS",
            "pdf_analysis": {
                "metadata": {...},
                "metadata_analysis": {...},
                "structure": {...}
            }
        }
        
        FOR ERRORS:
        {
            "status": "error",
            "message": str
        }
    
    SCORING LOGIC:
    - Forgery Model: Detects tampered/manipulated regions
    - CoMoFoD Model: Detects copy-move forgery
    - Embedding Model: Detects handwriting anomalies via feature similarity
    - Voting: >= 2/3 models vote "SUSPICIOUS" → Final verdict is "SUSPICIOUS"
    - Confidence: Based on model agreement and score deviation from 0.5
    
    EXAMPLES:
    
        # Process image
        result = process_input("prescription.jpg")
        print(f"Status: {result['status']}")
        print(f"Final Score: {result['final_score']:.2f}")
        
        # Process scanned PDF
        result = process_input("document.pdf")
        if result['pdf_type'] == 'scanned':
            print(f"Pages analyzed: {result['pages_count']}")
        
        # Process digital PDF
        result = process_input("invoice.pdf")
        if result['pdf_type'] == 'digital':
            print(f"Risk Level: {result['pdf_analysis']['metadata_analysis']['risk_level']}")
        
        # Error handling
        result = process_input("nonexistent.jpg")
        if result['status'] == 'error':
            print(f"Error: {result['message']}")
    """
    
    print("\n" + "="*60)
    print("🔗 UNIFIED PIPELINE - Input Processing")
    print("="*60)
    
    # Validate input
    if not file_path or not isinstance(file_path, str):
        return {
            "status": "error",
            "message": "Invalid file path provided"
        }
    
    if not _is_valid_file(file_path):
        return {
            "status": "error",
            "message": f"File not found or invalid: {file_path}"
        }
    
    # Detect file type
    file_type = _get_file_type(file_path)
    print(f"📋 File type detected: {file_type}")
    
    if file_type == "error" or file_type == "unknown":
        return {
            "status": "error",
            "message": f"Unsupported file type: {Path(file_path).suffix}"
        }
    
    # Route to appropriate pipeline
    try:
        if file_type == "pdf":
            result = _process_pdf(file_path)
        elif file_type == "image":
            result = _process_image(file_path)
        else:
            result = {
                "status": "error",
                "message": f"Unknown file type: {file_type}"
            }
        
        print("✅ Pipeline execution complete\n")
        return result
        
    except Exception as e:
        print(f"❌ Unexpected error in pipeline: {str(e)}\n")
        return {
            "status": "error",
            "message": f"Unexpected error: {str(e)}"
        }


# ====== UTILITY: PRETTY PRINT RESULTS ======

def print_result(result: Dict[str, Any]) -> None:
    """
    Pretty-print pipeline results to console.
    
    Args:
        result: Dictionary from process_input()
    """
    print("\n" + "="*60)
    print("📊 PIPELINE RESULTS")
    print("="*60)
    
    if result.get("status") == "error":
        print(f"❌ Error: {result.get('message')}")
        print("="*60 + "\n")
        return
    
    file_type = result.get("file_type")
    
    print(f"File: {result.get('file_name')}")
    print(f"Type: {file_type}")
    
    if file_type == "image":
        print(f"\n📊 Image Analysis:")
        print(f"  Status: {'✅ REAL' if result.get('status') == 'REAL' else '⚠️  SUSPICIOUS'}")
        print(f"  Final Score: {result.get('final_score', 0):.4f}")
        print(f"  Confidence: {result.get('confidence', 0):.1f}%")
        print(f"  Model Votes: {result.get('verdict_votes', 0)}/{result.get('verdict_votes_total', 0)}")
        
        models_info = result.get("models", {})
        print(f"\n  Model Scores:")
        if models_info.get("forgery") is not None:
            print(f"    • Forgery: {models_info['forgery']:.4f}")
        if models_info.get("comofod") is not None:
            print(f"    • CoMoFoD: {models_info['comofod']:.4f}")
        if models_info.get("embedding") is not None:
            print(f"    • Embedding: {models_info['embedding']:.4f}")
        
        if result.get("ocr_text"):
            text_preview = result["ocr_text"][:100] + "..." if len(result["ocr_text"]) > 100 else result["ocr_text"]
            print(f"\n  OCR Text: {text_preview}")
        
        if result.get("heatmap_path"):
            print(f"  Heatmap: {result['heatmap_path']}")
        
        if result.get("anomalies"):
            print(f"  Anomalies: {result['anomalies'].get('count', 0)} regions")
    
    elif file_type == "pdf":
        pdf_type = result.get("pdf_type")
        print(f"  PDF Type: {pdf_type}")

        tampering = result.get("tampering_analysis", {})
        if tampering:
            flags = tampering.get("flags", [])
            print(f"  Structural Tampering Score: {tampering.get('score', 0):.4f}")
            print(f"  Structural Flags: {', '.join(flags) if flags else 'None'}")
        
        if pdf_type == "scanned":
            print(f"  Pages: {result.get('pages_count', 0)}")
            print(f"  Pages Flagged: {result.get('pages_flagged_as_suspicious', 0)}")
        
        elif pdf_type == "digital":
            analysis = result.get("pdf_analysis", {})
            risk = analysis.get("metadata_analysis", {}).get("risk_level", "unknown")
            print(f"  Risk Level: {risk.upper()}")
        
        print(f"  Status: {'✅ REAL' if result.get('status') == 'REAL' else '⚠️  SUSPICIOUS'}")
        print(f"  Score: {result.get('final_score', 0):.4f}")
    
    print("="*60 + "\n")


# ====== EXAMPLE USAGE ======

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Process file from command line
        file_path = sys.argv[1]
        result = process_input(file_path)
        print_result(result)
        
        # Optionally save result to JSON
        output_file = file_path + "_result.json"
        try:
            with open(output_file, 'w') as f:
                # Convert numpy types to native Python types for JSON serialization
                def convert_types(obj):
                    if isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {k: convert_types(v) for k, v in obj.items()}
                    elif isinstance(obj, (list, tuple)):
                        return [convert_types(item) for item in obj]
                    return obj
                
                cleaned_result = convert_types(result)
                json.dump(cleaned_result, f, indent=2)
                print(f"✅ Result saved to: {output_file}")
        except Exception as e:
            print(f"⚠️  Could not save result to JSON: {str(e)}")
    else:
        print("Usage: python unified_pipeline.py <file_path>")
        print("\nExamples:")
        print("  python unified_pipeline.py prescription.jpg")
        print("  python unified_pipeline.py document.pdf")
