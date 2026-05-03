"""
🔍 Optical Character Recognition (OCR) Module for MedForge
Extracts text from images or image arrays using pytesseract with advanced configuration
"""

import cv2
import pytesseract
import numpy as np
from typing import Union, Dict, Optional
import os
import sys

# ====== TESSERACT CONFIGURATION ======
# Configure Tesseract path for Windows systems only.
if sys.platform == "win32":
    windows_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(windows_path):
        pytesseract.pytesseract.tesseract_cmd = windows_path

# Advanced OCR Configuration Modes for Medical Documents
OCR_CONFIG_STRUCTURED = "--oem 3 --psm 6"  # OEM=3 (neural), PSM=6 (uniform block of text)
OCR_CONFIG_MEDICAL = "--oem 3 --psm 6 -l eng"  # Optimized for medical documents
OCR_CONFIG_TABLE = "--oem 3 --psm 4"  # PSM=4 (single column, variable size text)


# ====== ERROR HANDLING UTILITIES ======

def _safe_load_image(image_path: str) -> Optional[np.ndarray]:
    """
    Safely load an image from file path.
    
    Args:
        image_path: Path to image file
    
    Returns:
        numpy array if successful, None if failed
    """
    try:
        if not os.path.exists(image_path):
            print(f"⚠️  Image file not found: {image_path}")
            return None
        
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"⚠️  Failed to load image: {image_path}")
            return None
        
        return image
    
    except Exception as e:
        print(f"⚠️  Error loading image: {str(e)}")
        return None


def _is_valid_image(image: any) -> bool:
    """
    Validate if input is a valid numpy image array.
    
    Args:
        image: Object to validate
    
    Returns:
        True if valid image array, False otherwise
    """
    try:
        if not isinstance(image, np.ndarray):
            return False
        
        # Check if image has at least 2 dimensions (height, width)
        if len(image.shape) < 2:
            return False
        
        # Check if image has reasonable size (at least 10x10)
        if image.shape[0] < 10 or image.shape[1] < 10:
            return False
        
        return True
    
    except Exception:
        return False


# ====== IMAGE PREPROCESSING ======

def _preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Apply light preprocessing to improve OCR accuracy.
    
    Steps:
    1. Convert to grayscale
    2. Apply threshold for better text contrast
    
    Args:
        image: Input numpy image array (BGR format from cv2 or any format)
    
    Returns:
        Preprocessed image (grayscale with threshold applied)
    """
    try:
        # If image is already grayscale (2D array), use it directly
        if len(image.shape) == 2:
            gray = image
        # If image is color (3D array with 3 channels)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # If image has 4 channels (BGRA)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            # Fallback: try to convert or use as-is
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
        
        # Apply threshold for better contrast
        # Using OTSU's method for automatic threshold selection
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return thresh
    
    except Exception as e:
        print(f"⚠️  Preprocessing error: {str(e)}. Using original image.")
        return image


# ====== MAIN OCR FUNCTION ======

def extract_text_from_image(
    image_input: Union[str, np.ndarray],
    config_mode: str = "medical"
) -> Dict[str, str]:
    """
    Extract text from an image using OCR (Optical Character Recognition).
    
    Uses advanced Tesseract configuration for structured text extraction,
    particularly optimized for medical documents.
    
    Supports:
    - File paths (string)
    - Numpy image arrays (from cv2.imread or PDF conversion)
    
    Args:
        image_input: Either:
            - File path (str): Path to image file (JPG, PNG, etc.)
            - Numpy array: Image array (from cv2.imread or PIL conversion)
        config_mode: OCR configuration mode:
            - "medical" (default): Optimized for medical documents
            - "structured": General structured text extraction
            - "table": For table/column-based layouts
    
    Returns:
        Dictionary with extracted text:
        {
            "text": extracted_text_string
        }
        
    Configuration Details:
        - OEM 3: Neural network-based OCR (most accurate)
        - PSM 6: Assume uniform block of text
        - PSM 4: Single column, variable size text
        - Language: English (-l eng)
        
    Example:
        >>> # From file path
        >>> result = extract_text_from_image("prescription.jpg")
        >>> print(result["text"])
        
        >>> # From numpy array
        >>> import cv2
        >>> img = cv2.imread("document.png")
        >>> result = extract_text_from_image(img, config_mode="medical")
        >>> print(result["text"])
        
        >>> # With different config
        >>> result = extract_text_from_image(img, config_mode="table")
    """
    try:
        image = None
        
        # ========== STEP 1: LOAD IMAGE ==========
        
        # If input is string path
        if isinstance(image_input, str):
            image = _safe_load_image(image_input)
            
            if image is None:
                return {"text": ""}
        
        # If input is numpy array
        elif isinstance(image_input, np.ndarray):
            if not _is_valid_image(image_input):
                print("⚠️  Invalid image array provided")
                return {"text": ""}
            
            image = image_input
        
        else:
            print(f"⚠️  Unsupported input type: {type(image_input)}")
            return {"text": ""}
        
        # ========== STEP 2: PREPROCESS IMAGE ==========
        
        processed_image = _preprocess_image(image)
        
        # ========== STEP 3: OCR EXECUTION ==========
        
        # Select configuration based on mode
        if config_mode == "medical":
            ocr_config = OCR_CONFIG_MEDICAL
        elif config_mode == "table":
            ocr_config = OCR_CONFIG_TABLE
        else:  # structured (default)
            ocr_config = OCR_CONFIG_STRUCTURED
        
        try:
            # Use pytesseract with advanced configuration
            # OEM 3: Neural network mode (most accurate)
            # PSM 6: Assume single uniform block of text
            extracted_text = pytesseract.image_to_string(
                processed_image,
                config=ocr_config
            )
        
        except Exception as e:
            print(f"⚠️  OCR processing failed: {str(e)}")
            return {"text": ""}
        
        # ========== STEP 4: CLEAN OUTPUT ==========
        
        # Strip leading/trailing whitespace
        cleaned_text = extracted_text.strip()
        
        return {"text": cleaned_text}
    
    except Exception as e:
        print(f"⚠️  Unexpected error in OCR extraction: {str(e)}")
        return {"text": ""}


# ====== OPTIONAL: BATCH OCR PROCESSING ======

def extract_text_from_images(image_inputs: list, config_mode: str = "medical") -> list:
    """
    Extract text from multiple images in batch.
    
    Uses advanced Tesseract configuration for medical document extraction.
    
    Args:
        image_inputs: List of image paths or numpy arrays
        config_mode: OCR configuration mode:
            - "medical" (default): Optimized for medical documents
            - "structured": General structured text extraction
            - "table": For table/column-based layouts
    
    Returns:
        List of dictionaries with extracted text from each image
    
    Example:
        >>> images = ["img1.jpg", "img2.jpg"]
        >>> results = extract_text_from_images(images, config_mode="medical")
        >>> for result in results:
        ...     print(result["text"])
    """
    results = []
    
    try:
        for idx, image_input in enumerate(image_inputs):
            result = extract_text_from_image(image_input, config_mode=config_mode)
            results.append(result)
    
    except Exception as e:
        print(f"⚠️  Batch processing error: {str(e)}")
    
    return results


# ====== UTILITY: CHECK OCR AVAILABILITY ======

def is_ocr_available() -> bool:
    """
    Check if Tesseract OCR is installed and available on the system.
    
    Returns:
        True if Tesseract is available, False otherwise
    """
    try:
        # Try to get Tesseract version
        pytesseract.get_tesseract_version()
        return True
    
    except:
        return False


# ====== INITIALIZATION CHECK ======

if __name__ == "__main__":
    # Quick test to verify module loads correctly
    print("✓ OCR Module loaded successfully")
    print("✓ Advanced Tesseract configuration enabled")
    
    if is_ocr_available():
        print("✓ Tesseract OCR is available")
        version = pytesseract.get_tesseract_version()
        print(f"  Version: {version}")
        print("\n📋 Available config modes:")
        print(f"  1. medical (default): {OCR_CONFIG_MEDICAL}")
        print(f"  2. structured: {OCR_CONFIG_STRUCTURED}")
        print(f"  3. table: {OCR_CONFIG_TABLE}")
    else:
        print("⚠️  Tesseract OCR not found. Install from: https://github.com/UB-Mannheim/tesseract/wiki")
