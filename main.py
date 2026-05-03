import sys
import io

# Fix Windows UTF-8 encoding for emoji/unicode support
if sys.platform == 'win32':
    import os
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential, Model
from tensorflow.keras.layers import Flatten, Dense, Input, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from PIL import Image, ImageChops, ImageEnhance
import matplotlib.pyplot as plt
import os

# Import PDF processor module
try:
    from pdf_processor import process_pdf, is_pdf_file
    PDF_PROCESSOR_AVAILABLE = True
except ImportError:
    PDF_PROCESSOR_AVAILABLE = False
    print("⚠️  PDF processor module not available. Install PyMuPDF: pip install PyMuPDF pillow")

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ====== MODEL CONFIGURATION ======
# Options: 'comofod', 'forgery', 'ensemble'
ACTIVE_MODEL = 'ensemble'  # Change this to switch between models
IMG_SIZE_FORGERY = 128
IMG_SIZE_COMOFOD = 224

# Dictionary to store models
models = {
    'forgery': None,
    'comofod': None,
    'embedding': None  # NEW: Handwriting embedding model
}

# Load Forgery Model (MobileNetV2)
try:
    base_model_forgery = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE_FORGERY, IMG_SIZE_FORGERY, 3)
    )
    
    for layer in base_model_forgery.layers:
        layer.trainable = False
    
    models['forgery'] = Sequential([
        base_model_forgery,
        GlobalAveragePooling2D(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    models['forgery'].load_weights("models/forgery_model.h5")
    print("✅ Forgery Model (MobileNetV2) loaded successfully!")
except Exception as e:
    print(f"⚠️  Error loading forgery model: {str(e)}")

# Load CoMoFoD Model (EfficientNetB0)
try:
    base_model_comofod = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE_COMOFOD, IMG_SIZE_COMOFOD, 3)
    )
    
    for layer in base_model_comofod.layers:
        layer.trainable = False
    
    models['comofod'] = Sequential([
        base_model_comofod,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    models['comofod'].load_weights("models/comofod_model.h5")
    print("✅ CoMoFoD Model (EfficientNetB0) loaded successfully!")
except Exception as e:
    print(f"⚠️  Error loading CoMoFoD model: {str(e)}")

# ====== LOAD EMBEDDING MODEL (NEW FEATURE) ======
# Load Handwriting Embedding Model (MobileNetV2 - feature extractor)
try:
    models['embedding'] = load_model("models/medforge_embedding_model.h5")
    print("✅ Embedding Model (Handwriting Feature Extractor) loaded successfully!")
except Exception as e:
    print(f"⚠️  Error loading embedding model: {str(e)}")
    models['embedding'] = None

# Fallback model if both fail
if models['forgery'] is None and models['comofod'] is None:
    print("\n⚠️  Creating a fallback model for demonstration (predictions will be RANDOM)...")
    models['forgery'] = Sequential([
        Input(shape=(IMG_SIZE_FORGERY, IMG_SIZE_FORGERY, 3)),
        Flatten(),
        Dense(512, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    models['forgery'].compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ELA function (for Forgery Model)
def convert_to_ela(image_path, quality=90):
    original = Image.open(image_path).convert('RGB')
    temp_path = "temp.jpg"
    original.save(temp_path, 'JPEG', quality=quality)
    compressed = Image.open(temp_path)

    ela = ImageChops.difference(original, compressed)
    extrema = ela.getextrema()
    max_diff = max([ex[1] for ex in extrema])

    scale = 255.0 / max_diff if max_diff != 0 else 1
    ela = ImageEnhance.Brightness(ela).enhance(scale)

    return np.array(ela)

# ====== EMBEDDING-BASED ANOMALY DETECTION FUNCTIONS (NEW FEATURE) ======

def extract_patches(image, patch_size=64, stride=32):
    """
    Extract overlapping patches from an image.
    
    Args:
        image: numpy array (H, W, 3)
        patch_size: size of each patch (pixels)
        stride: step size between patches
    
    Returns:
        patches: list of patch arrays
        patch_coords: list of (y, x) coordinates for each patch
    """
    patches = []
    patch_coords = []
    h, w = image.shape[:2]
    
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = image[y:y+patch_size, x:x+patch_size]
            if patch.shape[:2] == (patch_size, patch_size):
                patches.append(patch)
                patch_coords.append((y, x))
    
    return patches, patch_coords


def get_embedding_for_patch(patch, embedding_model):
    """
    Extract embedding vector for a single patch.
    
    Args:
        patch: numpy array (patch_size, patch_size, 3)
        embedding_model: loaded embedding model
    
    Returns:
        embedding: 512-dimensional feature vector
    """
    if embedding_model is None:
        return None
    
    # Resize to model input size (224x224)
    patch_resized = cv2.resize(patch, (224, 224))
    
    # Normalize
    patch_normalized = patch_resized / 255.0
    
    # Add batch dimension
    patch_batch = np.expand_dims(patch_normalized, axis=0)
    
    # Extract embedding
    embedding = embedding_model.predict(patch_batch, verbose=0)[0]
    
    return embedding


def compute_stroke_heuristics(patch):
    """
    Compute stroke-based heuristics for anomaly detection.
    
    Analyzes:
    1. Stroke thickness variation
    2. Ink intensity inconsistency
    3. Pixel density variation
    
    Args:
        patch: numpy array (patch_size, patch_size, 3)
    
    Returns:
        heuristic_score: float (0-1), normalized anomaly score
    """
    # Convert to grayscale
    if len(patch.shape) == 3:
        gray = cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = patch.astype(np.uint8)
    
    # Normalize to 0-1
    gray_normalized = gray / 255.0
    
    # 1. Stroke thickness variation
    # Use Laplacian to detect edges and variations
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    thickness_variation = np.std(laplacian) / (np.mean(np.abs(laplacian)) + 1e-6)
    thickness_score = min(thickness_variation / 5.0, 1.0)  # Normalize to 0-1
    
    # 2. Ink intensity inconsistency
    # Variance in pixel values indicates inconsistency
    intensity_variance = np.var(gray_normalized)
    intensity_score = intensity_variance  # Already 0-1 range approximately
    
    # 3. Pixel density variation
    # Look at local density patterns
    kernel_size = 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(gray, kernel, iterations=1)
    eroded = cv2.erode(gray, kernel, iterations=1)
    
    density_variation = np.std(dilated.astype(float) - eroded.astype(float))
    density_score = min(density_variation / 50.0, 1.0)  # Normalize to 0-1
    
    # Combine heuristics: average of three scores
    heuristic_score = (thickness_score + intensity_score + density_score) / 3.0
    
    return min(heuristic_score, 1.0)


def detect_handwriting_anomalies(image_path, embedding_model, patch_size=64, stride=32, threshold=0.5):
    """
    Main function for embedding-based handwriting anomaly detection.
    
    Steps:
    1. Load image and extract patches
    2. Get embeddings for each patch
    3. Compute "normal" embedding (mean of all patches)
    4. Compare each patch embedding to normal
    5. Compute stroke heuristics
    6. Combine scores
    
    Args:
        image_path: path to prescription image
        embedding_model: loaded embedding model
        patch_size: size of patches
        stride: step between patches
        threshold: anomaly threshold
    
    Returns:
        anomalies: list of dicts with anomaly info
        overall_score: float (0-1), overall anomaly score
        patch_coords: list of patch coordinates
    """
    if embedding_model is None:
        print("⚠️  Embedding model not available")
        return None, 0.0, None
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Cannot read image: {image_path}")
        return None, 0.0, None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Extract patches
    patches, patch_coords = extract_patches(img_rgb, patch_size=patch_size, stride=stride)
    
    if len(patches) == 0:
        print("⚠️  No patches extracted from image")
        return None, 0.0, None
    
    print(f"📍 Extracted {len(patches)} patches from image (64x64, 50% overlap)")
    
    # For very large images, sample patches to keep processing time reasonable
    max_patches = 256  # Limit to 256 patches for speed
    if len(patches) > max_patches:
        print(f"⚠️  Image too large ({len(patches)} patches). Sampling {max_patches} patches...")
        indices = np.linspace(0, len(patches) - 1, max_patches, dtype=int)
        patches = [patches[i] for i in indices]
        patch_coords = [patch_coords[i] for i in indices]
    
    print(f"🔄 Processing {len(patches)} patches with embedding model...")
    
    # Extract embeddings for all patches - BATCHED for speed
    # Instead of calling predict() for each patch (slow), batch them
    patches_resized = []
    for patch in patches:
        patch_resized = cv2.resize(patch, (224, 224))
        patch_normalized = patch_resized / 255.0
        patches_resized.append(patch_normalized)
    
    patches_batch = np.array(patches_resized)
    
    # Single batch prediction (much faster than per-patch predictions)
    embeddings = embedding_model.predict(patches_batch, verbose=0)
    
    # Compute "normal" embedding (mean)
    normal_embedding = np.mean(embeddings, axis=0)
    
    # Compute anomaly scores
    print(f"🔍 Analyzing patches...")
    anomalies = []
    embedding_scores = []
    heuristic_scores = []
    
    for i, (patch, embedding) in enumerate(zip(patches, embeddings)):
        # Show progress every 50 patches
        if (i + 1) % max(1, len(patches) // 10) == 0:
            print(f"   Progress: {i + 1}/{len(patches)} patches analyzed...")
        
        # Embedding-based score: cosine similarity distance
        similarity = np.dot(embedding, normal_embedding) / (
            np.linalg.norm(embedding) * np.linalg.norm(normal_embedding) + 1e-6
        )
        # Convert similarity to anomaly score (1 - similarity, range 0-1)
        embedding_score = 1.0 - max(similarity, 0)  # Ensure 0-1 range
        embedding_scores.append(embedding_score)
        
        # Stroke heuristics score
        heuristic_score = compute_stroke_heuristics(patch)
        heuristic_scores.append(heuristic_score)
        
        # Combined score: 50% embedding + 50% heuristics
        combined_score = 0.5 * embedding_score + 0.5 * heuristic_score
        
        # Only flag as anomaly if combined score exceeds threshold
        if combined_score > threshold:
            anomalies.append({
                'patch_idx': i,
                'coords': patch_coords[i],
                'embedding_score': float(embedding_score),
                'heuristic_score': float(heuristic_score),
                'combined_score': float(combined_score)
            })
    
    print(f"✅ Analysis complete: {len(anomalies)} anomalies detected")
    
    # Overall anomaly score: percentage of patches flagged as anomalies
    overall_score = len(anomalies) / len(patches) if len(patches) > 0 else 0.0
    
    return anomalies, overall_score, patch_coords


def visualize_anomalies(image_path, anomalies, patch_coords, patch_size=64):
    """
    Create visualization of detected anomalies on the image.
    
    Args:
        image_path: path to prescription image
        anomalies: list of anomaly dicts
        patch_coords: list of patch coordinates
        patch_size: size of patches
    
    Returns:
        visualization: image with anomalies highlighted
    """
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    vis = img_rgb.copy()
    
    # Draw anomalous patches (red) with thickness based on anomaly score
    # Skip drawing normal patches for speed
    for anomaly in anomalies:
        y, x = anomaly['coords']
        score = anomaly['combined_score']
        thickness = max(2, int(score * 5))  # Thickness 2-7
        cv2.rectangle(vis, (x, y), (x + patch_size, y + patch_size), (255, 0, 0), thickness, cv2.LINE_AA)
    
    print(f"✅ Visualization created ({len(anomalies)} anomalies highlighted in red)")
    return vis

# Prediction functions for each model
def predict_with_forgery_model(img_path):
    """Predict using MobileNetV2 Forgery Model (128x128)"""
    if models['forgery'] is None:
        print("❌ Forgery model not loaded")
        return None
    
    img = convert_to_ela(img_path)
    img = cv2.resize(img, (IMG_SIZE_FORGERY, IMG_SIZE_FORGERY))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    prediction = models['forgery'].predict(img)[0][0]
    return prediction

def predict_with_comofod_model(img_path):
    """Predict using EfficientNetB0 CoMoFoD Model (224x224)"""
    if models['comofod'] is None:
        print("❌ CoMoFoD model not loaded")
        return None
    
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE_COMOFOD, IMG_SIZE_COMOFOD))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    prediction = models['comofod'].predict(img)[0][0]
    return prediction

# ====== PDF INTEGRATION WRAPPER FUNCTION ======

def process_image_from_pdf(img_path):
    """
    Wrapper function for PDF processor to analyze images from scanned PDFs.
    
    This function is called by the PDF processor for each page of a scanned PDF.
    It returns a standardized result dictionary compatible with the PDF processing pipeline.
    
    Args:
        img_path: Path to temporary image file (PDF page converted to image)
    
    Returns:
        Dictionary with analysis results:
        {
            "image_path": str,
            "file_name": str,
            "model_used": str,
            "predictions": {
                "forgery": float,
                "comofod": float,
                "ensemble": float
            },
            "verdict": str,
            "confidence": float,
            "anomaly_analysis": {...},  # Handwriting anomaly detection results
            "status": "success" or "error"
        }
    """
    try:
        if not os.path.exists(img_path):
            return {
                "image_path": img_path,
                "status": "error",
                "error": f"Image file not found: {img_path}"
            }
        
        result = {
            "image_path": img_path,
            "file_name": os.path.basename(img_path),
            "model_used": ACTIVE_MODEL,
            "predictions": {},
            "status": "success"
        }
        
        # Get predictions from all models
        pred_forgery = predict_with_forgery_model(img_path)
        pred_comofod = predict_with_comofod_model(img_path)
        
        result["predictions"]["forgery"] = float(pred_forgery) if pred_forgery is not None else None
        result["predictions"]["comofod"] = float(pred_comofod) if pred_comofod is not None else None
        
        # Ensemble prediction
        if pred_forgery is not None and pred_comofod is not None:
            ensemble_pred = (pred_forgery + pred_comofod) / 2
            result["predictions"]["ensemble"] = float(ensemble_pred)
            
            # Voting logic
            forgery_vote = 1 if pred_forgery > 0.5 else 0
            comofod_vote = 1 if pred_comofod > 0.5 else 0
            total_votes = forgery_vote + comofod_vote
            
            if total_votes >= 2:
                result["verdict"] = "FAKE"
                result["confidence"] = min(100, abs(ensemble_pred - 0.5) * 2 * 100)
            else:
                result["verdict"] = "REAL"
                result["confidence"] = min(100, (1 - abs(ensemble_pred - 0.5)) * 100)
            
            result["votes"] = {
                "forgery_model": "FAKE" if forgery_vote else "REAL",
                "comofod_model": "FAKE" if comofod_vote else "REAL",
                "total_fake_votes": total_votes
            }
            
            # Add handwriting anomaly detection if available
            if models['embedding'] is not None:
                anomalies, embedding_score, patch_coords = detect_handwriting_anomalies(
                    img_path,
                    models['embedding'],
                    patch_size=64,
                    stride=32,
                    threshold=0.5
                )
                
                if anomalies is not None:
                    result["anomaly_analysis"] = {
                        "overall_score": float(embedding_score),
                        "anomalous_regions": len(anomalies),
                        "embedding_vote": "FAKE" if embedding_score > 0.5 else "REAL"
                    }
        
        return result
    
    except Exception as e:
        return {
            "image_path": img_path,
            "status": "error",
            "error": str(e)
        }


# Main prediction function that uses ACTIVE_MODEL setting
def predict_image(img_path):
    """Main prediction function - uses ACTIVE_MODEL configuration"""
    if not os.path.exists(img_path):
        print(f"❌ Image not found: {img_path}")
        return
    
    print(f"\n📸 Testing image: {img_path}")
    print(f"Using model: {ACTIVE_MODEL.upper()}")
    print("-" * 50)
    
    if ACTIVE_MODEL == 'comofod':
        # Use only CoMoFoD model
        pred = predict_with_comofod_model(img_path)
        if pred is not None:
            print(f"CoMoFoD Prediction: {pred:.4f}")
            result = "FAKE (Copy-Move Forgery)" if pred > 0.5 else "REAL (Authentic)"
            print(f"Result: {result}")
        
    elif ACTIVE_MODEL == 'forgery':
        # Use only Forgery model
        pred = predict_with_forgery_model(img_path)
        if pred is not None:
            print(f"Forgery Prediction: {pred:.4f}")
            result = "FAKE (Tampered)" if pred > 0.5 else "REAL (Authentic)"
            print(f"Result: {result}")
        
    elif ACTIVE_MODEL == 'ensemble':
        # Use both models and average predictions
        pred_forgery = predict_with_forgery_model(img_path)
        pred_comofod = predict_with_comofod_model(img_path)
        
        if pred_forgery is not None and pred_comofod is not None:
            print(f"Forgery Model (MobileNetV2): {pred_forgery:.4f}")
            print(f"CoMoFoD Model (EfficientNetB0): {pred_comofod:.4f}")
            
            # ====== IMPROVED ENSEMBLE: MULTI-MODEL VOTING ======
            # Instead of simple average, require agreement from multiple models
            # This reduces false positives from CoMoFoD on prescription templates
            
            ensemble_pred = (pred_forgery + pred_comofod) / 2
            print(f"Ensemble Average: {ensemble_pred:.4f}")
            
            # Count votes: how many models think this is FAKE (>0.5 threshold)
            forgery_vote = 1 if pred_forgery > 0.5 else 0
            comofod_vote = 1 if pred_comofod > 0.5 else 0
            total_votes = forgery_vote + comofod_vote
            
            # Decision logic:
            # 2 votes = FAKE (high confidence)
            # 1 vote = REAL (insufficient agreement, likely false positive)
            # 0 votes = REAL (authentic)
            if total_votes >= 2:
                result = "FAKE"
                confidence = min(100, abs(ensemble_pred - 0.5) * 2 * 100)
            else:
                result = "REAL"
                confidence = min(100, (1 - abs(ensemble_pred - 0.5)) * 100)
            
            print(f"Model Agreement: {total_votes}/2 models flagged as FAKE")
            print(f"Result: {result} (Confidence: {confidence:.1f}%)")
            
            # ====== NEW FEATURE: EMBEDDING-BASED ANOMALY DETECTION ======
            print("\n" + "-" * 50)
            print("🔍 HANDWRITING ANOMALY DETECTION (New Feature)")
            print("-" * 50)
            
            anomalies, embedding_score, patch_coords = detect_handwriting_anomalies(
                img_path, 
                models['embedding'],
                patch_size=64,
                stride=32,
                threshold=0.5
            )
            
            if anomalies is not None:
                print(f"Overall Handwriting Anomaly Score: {embedding_score:.4f}")
                print(f"Anomalous Regions Detected: {len(anomalies)}")
                
                # Add embedding vote to the voting system
                embedding_vote = 1 if embedding_score > 0.5 else 0
                total_votes += embedding_vote
                
                if len(anomalies) > 0:
                    print("\n📍 Suspicious Patch Details:")
                    for i, anomaly in enumerate(anomalies[:5]):  # Show top 5
                        y, x = anomaly['coords']
                        print(f"  Patch {i+1}: Position ({x}, {y}), Score: {anomaly['combined_score']:.4f} "
                              f"[Embedding: {anomaly['embedding_score']:.4f}, Stroke: {anomaly['heuristic_score']:.4f}]")
                    if len(anomalies) > 5:
                        print(f"  ... and {len(anomalies) - 5} more patches")
                
                # Visualize anomalies
                print("\n🎨 Generating visualization...")
                vis = visualize_anomalies(img_path, anomalies, patch_coords, patch_size=64)
                
                print("-" * 50)
                print(f"\n✅ FINAL DECISION (3-Model Voting):")
                print(f"   Forgery Model: {'🚨 FAKE' if pred_forgery > 0.5 else '✓ REAL'}")
                print(f"   CoMoFoD Model: {'🚨 FAKE' if pred_comofod > 0.5 else '✓ REAL'}")
                print(f"   Embedding Model: {'🚨 FAKE (Handwriting anomalies)' if embedding_vote else '✓ REAL (Authentic handwriting)'}")
                print(f"\n   Total Votes for FAKE: {total_votes}/3")
                if total_votes >= 2:
                    print(f"   ⚠️  VERDICT: FAKE (Consensus detected)")
                else:
                    print(f"   ✅ VERDICT: REAL (No consensus on tampering)")
            else:
                print("⚠️  Could not compute embedding-based anomaly detection")
        else:
            print("❌ Could not make predictions with both models")
    
    # Display image
    print("-" * 50)
    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f"Image: {os.path.basename(img_path)}")
    plt.tight_layout()
    plt.show(block=False)
    plt.close()

def _run_cli():
    # Test image path (change this to your image path)
    import sys

    print("\n" + "="*60)
    print("🔍 FORGERY DETECTION SYSTEM - DUAL MODEL ENSEMBLE")
    print("="*60)
    print(f"Active Model: {ACTIVE_MODEL.upper()}")
    print("="*60 + "\n")

    if len(sys.argv) > 1:
        # Use file path from command line (PDF or image)
        input_file = sys.argv[1]

        # Check if input is PDF or image
        if is_pdf_file(input_file):
            print(f"📄 PDF file detected: {input_file}")
            if not PDF_PROCESSOR_AVAILABLE:
                print("❌ PDF processor not available. Install PyMuPDF: pip install PyMuPDF")
            else:
                print("\n" + "="*60)
                print("📄 PDF ANALYSIS USING FORGERY DETECTION SYSTEM")
                print("="*60 + "\n")
                # Process PDF
                pdf_result = process_pdf(input_file, image_processor=process_image_from_pdf)

                # Print summary
                print("\n" + "="*60)
                print("📊 PDF PROCESSING SUMMARY")
                print("="*60)
                print(f"File: {pdf_result['file_path']}")
                print(f"Type: {pdf_result['type']}")
                print(f"Success: {pdf_result['success']}")

                if pdf_result['type'] == 'digital':
                    print("\n📋 Digital PDF Analysis Complete")
                    print(f"Risk Level: {pdf_result['metadata_analysis']['risk_level'].upper()}")
                    if pdf_result['metadata_analysis']['suspicious']:
                        print("Status: ⚠️  SUSPICIOUS")
                        for reason in pdf_result['metadata_analysis']['reasons']:
                            print(f"  • {reason}")
                    else:
                        print("Status: ✅ NORMAL")

                elif pdf_result['type'] == 'scanned':
                    print("\n📸 Scanned PDF Analysis Complete")
                    print(f"Pages processed: {len(pdf_result.get('pages', []))}")

                    # Summarize results from each page
                    if pdf_result.get('pages'):
                        print("\n📄 PAGE-BY-PAGE RESULTS:")
                        for page_result in pdf_result['pages']:
                            page_num = page_result.get('page_number', '?')
                            print(f"\n  Page {page_num}:")

                            if 'error' in page_result:
                                print("    Status: ❌ Error")
                                print(f"    Error: {page_result['error']}")
                            elif 'verdict' in page_result:
                                verdict = page_result['verdict']
                                confidence = page_result.get('confidence', 0)
                                status_text = '🚨 FAKE' if verdict == 'FAKE' else '✅ REAL'
                                print(f"    Status: {status_text}")
                                print(f"    Confidence: {confidence:.1f}%")
                                if 'votes' in page_result:
                                    votes = page_result['votes']['total_fake_votes']
                                    print(f"    Votes: {votes}/2 models flagged as FAKE")

                if pdf_result.get('error'):
                    print(f"\n❌ Error: {pdf_result['error']}")

                print("="*60 + "\n")

        else:
            # Process as image
            print(f"🖼️  Image file detected: {input_file}")
            predict_image(input_file)
    else:
        # Auto-detect test images
        test_images = [
            "test1.jpg",
            "test1.jpeg",
            "test.jpg",
            "test.jpeg",
            "image.png",
            "image.jpg",
            "test.pdf",
            "prescription.pdf",
        ]
        test_file = None

        for file in test_images:
            if os.path.exists(file):
                test_file = file
                print(f"Found test file: {test_file}\n")

                if test_file.lower().endswith('.pdf'):
                    if PDF_PROCESSOR_AVAILABLE:
                        print("="*60)
                        print("📄 PDF ANALYSIS USING FORGERY DETECTION SYSTEM")
                        print("="*60 + "\n")
                        process_pdf(test_file, image_processor=process_image_from_pdf)
                    else:
                        print("⚠️  PDF file found but PDF processor not available")
                else:
                    predict_image(test_file)
                break

        if test_file is None:
            print("✅ Models are ready for testing!")
            print("⚠️  No test file found in the current directory.")
            print("\nTo test, use one of these methods:")
            print("1. Place an image (test1.jpg, test.jpg, image.png) in the current directory")
            print("2. Place a PDF (test.pdf, prescription.pdf) in the current directory")
            print("3. Run: python main.py your_image.jpg")
            print("4. Run: python main.py your_image.png")
            print("5. Run: python main.py prescription.pdf")
            print("\nTo switch models, edit ACTIVE_MODEL in main.py:")
            print("   - 'comofod': EfficientNetB0 model (recommended, 98% accuracy)")
            print("   - 'forgery': MobileNetV2 model")
            print("   - 'ensemble': Average both models for robustness")
            print("\nFor PDF support, ensure PyMuPDF is installed:")
            print("   pip install PyMuPDF")


if __name__ == "__main__":
    _run_cli()
