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

# ====== IMPORT EXISTING MODULES ======

# Image processing and model inference
try:
    from main import (
        predict_with_forgery_model,
        predict_with_comofod_model,
        detect_handwriting_anomalies,
        models,
        process_image_from_pdf
    )
    MAIN_MODULE_AVAILABLE = True
except ImportError:
    MAIN_MODULE_AVAILABLE = False
    print("⚠️  Warning: main.py module not available")

# PDF processing
try:
    from pdf_processor import process_pdf, is_pdf_file
    PDF_MODULE_AVAILABLE = True
except ImportError:
    PDF_MODULE_AVAILABLE = False
    print("⚠️  Warning: pdf_processor.py module not available")

# OCR
try:
    from ocr_module import extract_text_from_image
    OCR_MODULE_AVAILABLE = True
except ImportError:
    OCR_MODULE_AVAILABLE = False
    print("⚠️  Warning: ocr_module.py module not available")

# Heatmap visualization
try:
    from heatmap_visualization import generate_heatmap
    HEATMAP_MODULE_AVAILABLE = True
except ImportError:
    HEATMAP_MODULE_AVAILABLE = False
    print("⚠️  Warning: heatmap_visualization.py module not available")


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
            "status": "success"
        }
        
        # ====== 1. GET MODEL PREDICTIONS ======
        print("  🤖 Running model predictions...")
        
        forgery_score = None
        comofod_score = None
        embedding_score = None
        anomalies_data = None
        
        try:
            if MAIN_MODULE_AVAILABLE:
                forgery_score = predict_with_forgery_model(image_path)
                result["models"]["forgery"] = float(forgery_score) if forgery_score is not None else None
        except Exception as e:
            print(f"    ⚠️  Forgery model error: {str(e)}")
            result["models"]["forgery"] = None
        
        try:
            if MAIN_MODULE_AVAILABLE:
                comofod_score = predict_with_comofod_model(image_path)
                result["models"]["comofod"] = float(comofod_score) if comofod_score is not None else None
        except Exception as e:
            print(f"    ⚠️  CoMoFoD model error: {str(e)}")
            result["models"]["comofod"] = None
        
        try:
            if MAIN_MODULE_AVAILABLE and models.get('embedding') is not None:
                anomalies, embedding_score, patch_coords = detect_handwriting_anomalies(
                    image_path,
                    models['embedding'],
                    patch_size=64,
                    stride=32,
                    threshold=0.5
                )
                result["models"]["embedding"] = float(embedding_score) if embedding_score is not None else None
                
                if anomalies:
                    result["anomalies"] = {
                        "count": len(anomalies),
                        "overall_score": float(embedding_score),
                        "regions": len(anomalies)
                    }
                    anomalies_data = anomalies
                    
        except Exception as e:
            print(f"    ⚠️  Embedding model error: {str(e)}")
            result["models"]["embedding"] = None
        
        # ====== 2. OCR TEXT EXTRACTION ======
        print("  📄 Extracting text (OCR)...")
        try:
            if OCR_MODULE_AVAILABLE:
                ocr_result = extract_text_from_image(image_path, config_mode="medical")
                result["ocr_text"] = ocr_result.get("text", "")
                if result["ocr_text"]:
                    print(f"    ✓ Extracted {len(result['ocr_text'])} characters")
        except Exception as e:
            print(f"    ⚠️  OCR error: {str(e)}")
            result["ocr_text"] = None
        
        # ====== 3. HEATMAP GENERATION ======
        print("  🎨 Generating heatmap...")
        try:
            if HEATMAP_MODULE_AVAILABLE and anomalies_data:
                # Prepare patches for heatmap
                heatmap_patches = [
                    {
                        "y": anom['coords'][0],
                        "x": anom['coords'][1],
                        "score": anom['combined_score']
                    }
                    for anom in anomalies_data
                ]
                
                heatmap_result = generate_heatmap(image_path, heatmap_patches, patch_size=64, alpha=0.6)
                
                # Save heatmap
                heatmap_path = image_path.replace(os.path.splitext(image_path)[1], "_heatmap.png")
                heatmap_image = heatmap_result.get("heatmap_image")
                if heatmap_image is not None:
                    cv2.imwrite(heatmap_path, cv2.cvtColor(heatmap_image, cv2.COLOR_RGB2BGR))
                    result["heatmap_path"] = heatmap_path
                    print(f"    ✓ Heatmap saved: {heatmap_path}")
        except Exception as e:
            print(f"    ⚠️  Heatmap generation error: {str(e)}")
            result["heatmap_path"] = None
        
        # ====== 4. COMPUTE FINAL VERDICT ======
        print("  ⚖️  Computing final verdict...")
        verdict = _compute_final_score(forgery_score, comofod_score, embedding_score)
        result["status"] = verdict["status"]
        result["final_score"] = verdict["final_score"]
        result["confidence"] = verdict["confidence"]
        result["verdict_votes"] = verdict["votes"]
        result["verdict_votes_total"] = verdict["votes_total"]
        
        print(f"  ✅ Image processed successfully")
        return result
        
    except Exception as e:
        return {
            "file_type": "image",
            "status": "error",
            "message": f"Error processing image: {str(e)}"
        }


# ====== PDF PROCESSING PIPELINE ======

def _process_scanned_pdf(pdf_path: str, pages_data: List[Dict]) -> Dict[str, Any]:
    """
    Aggregate results from scanned PDF pages.
    
    Args:
        pdf_path: Path to PDF file
        pages_data: List of page analysis results
    
    Returns:
        Aggregated scanned PDF result
    """
    result = {
        "file_type": "pdf",
        "pdf_type": "scanned",
        "file_name": os.path.basename(pdf_path),
        "file_path": pdf_path,
        "pages_count": len(pages_data),
        "pages": pages_data,
        "status": "success"
    }
    
    # Aggregate scores
    all_scores = []
    all_votes = 0
    all_votes_total = 0
    
    for page in pages_data:
        if "predictions" in page and page["predictions"]:
            preds = page["predictions"]
            if preds.get("forgery") is not None:
                all_scores.append(preds["forgery"])
            if preds.get("comofod") is not None:
                all_scores.append(preds["comofod"])
            if preds.get("ensemble") is not None:
                all_scores.append(preds["ensemble"])
        
        if "votes" in page:
            all_votes += page["votes"].get("total_fake_votes", 0)
        
        if "verdict" in page:
            if page["verdict"] == "FAKE":
                all_votes_total += 1
    
    # Compute overall verdict
    if all_scores:
        final_score = float(np.mean(all_scores))
        threshold = len(pages_data) / 2
        status = "SUSPICIOUS" if all_votes_total >= threshold else "REAL"
    else:
        final_score = 0.5
        status = "REAL"
    
    result["final_score"] = final_score
    result["status"] = status
    result["pages_flagged_as_suspicious"] = all_votes_total
    
    return result


def _process_digital_pdf(pdf_path: str, pdf_data: Dict) -> Dict[str, Any]:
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
        "pdf_analysis": {
            "metadata": {
                "creator": metadata.get("creator"),
                "producer": metadata.get("producer"),
                "creation_date": metadata.get("creation_date"),
                "modification_date": metadata.get("modification_date"),
                "num_pages": metadata.get("num_pages")
            },
            "metadata_analysis": {
                "suspicious": metadata_analysis.get("suspicious", False),
                "risk_level": metadata_analysis.get("risk_level", "unknown"),
                "reasons": metadata_analysis.get("reasons", [])
            },
            "structure": {
                "num_pages": structure_analysis.get("num_pages"),
                "is_encrypted": structure_analysis.get("is_encrypted", False),
                "suspicious": structure_analysis.get("suspicious", False),
                "notes": structure_analysis.get("notes", [])
            }
        }
    }
    
    # Determine digital PDF risk status
    is_suspicious = (metadata_analysis.get("suspicious", False) or
                    structure_analysis.get("suspicious", False))
    
    result["final_score"] = 0.8 if is_suspicious else 0.2
    result["status"] = "SUSPICIOUS" if is_suspicious else "REAL"
    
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
        
        # Process PDF
        pdf_result = process_pdf(pdf_path, image_processor=process_image_from_pdf if MAIN_MODULE_AVAILABLE else None)
        
        if not pdf_result.get("success"):
            return {
                "status": "error",
                "message": pdf_result.get("error", "Unknown PDF processing error")
            }
        
        # Route based on PDF type
        pdf_type = pdf_result.get("type")
        
        if pdf_type == "scanned":
            print("  📸 Processing scanned PDF pages...")
            return _process_scanned_pdf(pdf_path, pdf_result.get("pages", []))
        
        elif pdf_type == "digital":
            print("  📋 Processing digital PDF...")
            return _process_digital_pdf(pdf_path, pdf_result)
        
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
