"""
🔥 Heatmap Visualization Module
Generates heatmap visualizations highlighting suspicious regions based on anomaly scores.

Usage:
    from heatmap_visualization import generate_heatmap
    
    result = generate_heatmap(image, patches_with_scores)
    heatmap_image = result["heatmap_image"]
    raw_heatmap = result["raw_heatmap"]
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Union


def generate_heatmap(
    image: Union[np.ndarray, str],
    patches: List[Dict],
    patch_size: int = 64,
    alpha: float = 0.6,
    colormap: int = cv2.COLORMAP_JET,
    threshold: Optional[float] = None
) -> Dict:
    """
    Generate heatmap visualization highlighting suspicious regions.
    
    Args:
        image: Original image as NumPy array (H, W, 3) or (H, W) for grayscale,
               or file path (str) to load the image
        patches: List of dicts with patch info:
                 [{"y": int, "x": int, "score": float}, ...]
                 OR [{"coords": (y, x), "combined_score": float}, ...]
        patch_size: Size of each patch (default: 64)
        alpha: Blending ratio for overlay (0.0-1.0). 
               Formula: result = alpha * original + (1-alpha) * heatmap
               (default: 0.6 means 60% original, 40% heatmap)
        colormap: OpenCV colormap to use (default: cv2.COLORMAP_JET)
                  Options: cv2.COLORMAP_JET, cv2.COLORMAP_HOT, cv2.COLORMAP_COOL, etc.
        threshold: Only include patches with score >= threshold (default: None, no filtering)
    
    Returns:
        Dictionary with:
        {
            "heatmap_image": np.ndarray - colored heatmap overlaid on original
            "raw_heatmap": np.ndarray - raw 2D heatmap values (0-1)
            "patches_used": int - number of patches included
            "max_score": float - maximum anomaly score
            "mean_score": float - mean anomaly score of included patches
        }
    
    Edge Cases Handled:
        - No patches → returns original image with stats
        - All zero scores → avoids division by zero
        - Coordinates outside bounds → clipped to valid range
        - Grayscale/RGB images → both supported
    """
    
    # ====== LOAD IMAGE ======
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise ValueError(f"Cannot read image: {image}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = np.asarray(image, dtype=np.uint8)
    
    # Convert grayscale to RGB if needed
    if len(img_rgb.shape) == 2:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    
    height, width = img_rgb.shape[:2]
    
    # ====== INITIALIZE HEATMAP ======
    heatmap = np.zeros((height, width), dtype=np.float32)
    score_count = np.zeros((height, width), dtype=np.float32)  # Track overlaps
    
    # ====== HANDLE EMPTY PATCHES ======
    if not patches or len(patches) == 0:
        return {
            "heatmap_image": img_rgb,
            "raw_heatmap": heatmap,
            "patches_used": 0,
            "max_score": 0.0,
            "mean_score": 0.0
        }
    
    # ====== PARSE PATCH FORMAT ======
    # Support two formats:
    # Format 1: {"y": int, "x": int, "score": float}
    # Format 2: {"coords": (y, x), "combined_score": float}
    parsed_patches = []
    for patch in patches:
        # Determine which format
        if "coords" in patch and "combined_score" in patch:
            y, x = patch["coords"]
            score = patch["combined_score"]
        elif "y" in patch and "x" in patch and "score" in patch:
            y = patch["y"]
            x = patch["x"]
            score = patch["score"]
        else:
            # Try alternative score field names
            score = patch.get("score") or patch.get("combined_score") or patch.get("anomaly_score", 0.0)
            if "coords" in patch:
                y, x = patch["coords"]
            else:
                y = patch.get("y", 0)
                x = patch.get("x", 0)
        
        parsed_patches.append({"y": y, "x": x, "score": score})
    
    # ====== APPLY THRESHOLD ======
    if threshold is not None:
        parsed_patches = [p for p in parsed_patches if p["score"] >= threshold]
    
    # ====== HANDLE NO PATCHES AFTER FILTERING ======
    if len(parsed_patches) == 0:
        return {
            "heatmap_image": img_rgb,
            "raw_heatmap": heatmap,
            "patches_used": 0,
            "max_score": 0.0,
            "mean_score": 0.0
        }
    
    # ====== ACCUMULATE SCORES IN HEATMAP ======
    patch_scores = []
    for patch_data in parsed_patches:
        y = int(patch_data["y"])
        x = int(patch_data["x"])
        score = float(patch_data["score"])
        patch_scores.append(score)
        
        # Clip coordinates to image bounds
        y1 = max(0, y)
        x1 = max(0, x)
        y2 = min(height, y + patch_size)
        x2 = min(width, x + patch_size)
        
        # Add score to heatmap region (for overlapping patches)
        heatmap[y1:y2, x1:x2] += score
        score_count[y1:y2, x1:x2] += 1.0
    
    # ====== NORMALIZE BY OVERLAP COUNT ======
    # Where patches overlap, divide by count to get average
    valid_mask = score_count > 0
    heatmap[valid_mask] /= score_count[valid_mask]
    
    # ====== NORMALIZE HEATMAP TO 0-1 ======
    max_score = np.max(heatmap) if np.any(valid_mask) else 0.0
    mean_score = np.mean(patch_scores) if patch_scores else 0.0
    
    if max_score > 0:
        heatmap_normalized = heatmap / max_score
    else:
        heatmap_normalized = heatmap.copy()
    
    # Store reference to raw normalized heatmap
    raw_heatmap = heatmap_normalized.copy()
    
    # ====== CONVERT TO 8-BIT FOR COLORMAP ======
    heatmap_uint8 = (heatmap_normalized * 255).astype(np.uint8)
    
    # ====== APPLY COLORMAP ======
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # ====== BLEND WITH ORIGINAL IMAGE ======
    # result = alpha * original + (1 - alpha) * heatmap
    heatmap_image = cv2.addWeighted(
        img_rgb.astype(np.float32),
        alpha,
        heatmap_colored_rgb.astype(np.float32),
        1.0 - alpha,
        0
    ).astype(np.uint8)
    
    return {
        "heatmap_image": heatmap_image,
        "raw_heatmap": raw_heatmap,
        "patches_used": len(parsed_patches),
        "max_score": float(max_score),
        "mean_score": float(mean_score)
    }


def generate_heatmap_with_threshold(
    image: Union[np.ndarray, str],
    patches: List[Dict],
    patch_size: int = 64,
    alpha: float = 0.6,
    colormap: int = cv2.COLORMAP_JET,
    threshold: float = 0.5
) -> Dict:
    """
    Generate heatmap with threshold-based filtering.
    Only patches with score >= threshold are included.
    
    Args:
        image: Original image (array or file path)
        patches: List of patch dicts with scores
        patch_size: Size of patches
        alpha: Blending ratio
        colormap: OpenCV colormap
        threshold: Minimum score to include (0.0-1.0)
    
    Returns:
        Same as generate_heatmap()
    """
    return generate_heatmap(
        image=image,
        patches=patches,
        patch_size=patch_size,
        alpha=alpha,
        colormap=colormap,
        threshold=threshold
    )


def save_heatmap_results(
    heatmap_result: Dict,
    output_dir: str = ".",
    name_prefix: str = "heatmap"
) -> Dict:
    """
    Save heatmap visualization and raw data to files.
    
    Args:
        heatmap_result: Output dict from generate_heatmap()
        output_dir: Directory to save files
        name_prefix: Prefix for output filenames
    
    Returns:
        Dictionary with file paths:
        {
            "heatmap_image_path": str,
            "raw_heatmap_path": str
        }
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Save colored heatmap image
    heatmap_img = cv2.cvtColor(heatmap_result["heatmap_image"], cv2.COLOR_RGB2BGR)
    heatmap_path = os.path.join(output_dir, f"{name_prefix}_colored.png")
    cv2.imwrite(heatmap_path, heatmap_img)
    
    # Save raw heatmap as numpy array
    raw_heatmap_path = os.path.join(output_dir, f"{name_prefix}_raw.npy")
    np.save(raw_heatmap_path, heatmap_result["raw_heatmap"])
    
    return {
        "heatmap_image_path": heatmap_path,
        "raw_heatmap_path": raw_heatmap_path
    }


# ====== EXAMPLE USAGE ======
if __name__ == "__main__":
    """
    Example demonstrating how to use the heatmap visualization module.
    """
    
    # Create a sample image (random data for demo)
    sample_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    
    # Create sample patches with scores
    sample_patches = [
        {"y": 0, "x": 0, "score": 0.8},
        {"y": 32, "x": 32, "score": 0.6},
        {"y": 64, "x": 64, "score": 0.4},
        {"y": 100, "x": 100, "score": 0.9},
    ]
    
    # Generate heatmap
    result = generate_heatmap(sample_image, sample_patches)
    
    print(f"✅ Heatmap generated:")
    print(f"   - Patches used: {result['patches_used']}")
    print(f"   - Max score: {result['max_score']:.3f}")
    print(f"   - Mean score: {result['mean_score']:.3f}")
    print(f"   - Image shape: {result['heatmap_image'].shape}")
    print(f"   - Raw heatmap shape: {result['raw_heatmap'].shape}")
