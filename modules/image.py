"""Image model inference, anomaly detection, and heatmap generation."""

from typing import Dict, Optional

import cv2
import numpy as np
import os

from heatmap_visualization import generate_heatmap
from main import (
    predict_with_forgery_model,
    predict_with_comofod_model,
    detect_handwriting_anomalies,
    models,
)


def _mean_score(values) -> float:
    scores = [float(score) for score in values if score is not None]
    return float(np.mean(scores)) if scores else 0.5


def analyze_image(image_path: str) -> Dict[str, object]:
    result: Dict[str, object] = {
        "models": {},
        "anomalies": None,
        "heatmap_path": None,
        "image_score": 0.5,
    }

    forgery_score: Optional[float] = None
    comofod_score: Optional[float] = None
    embedding_score: Optional[float] = None
    anomalies_data = None

    try:
        forgery_score = predict_with_forgery_model(image_path)
        if forgery_score is not None:
            result["models"]["forgery"] = float(forgery_score)
    except Exception:
        result["models"]["forgery"] = None

    try:
        comofod_score = predict_with_comofod_model(image_path)
        if comofod_score is not None:
            result["models"]["comofod"] = float(comofod_score)
    except Exception:
        result["models"]["comofod"] = None

    try:
        if models.get("embedding") is not None:
            anomalies, embedding_score, _ = detect_handwriting_anomalies(
                image_path,
                models["embedding"],
                patch_size=64,
                stride=32,
                threshold=0.5,
            )
            if embedding_score is not None:
                result["models"]["embedding"] = float(embedding_score)
            if anomalies:
                result["anomalies"] = {
                    "count": len(anomalies),
                    "overall_score": float(embedding_score),
                    "regions": len(anomalies),
                }
                anomalies_data = anomalies
    except Exception:
        result["models"]["embedding"] = None

    result["image_score"] = _mean_score(
        [forgery_score, comofod_score, embedding_score]
    )

    if anomalies_data:
        try:
            heatmap_patches = [
                {
                    "y": anom["coords"][0],
                    "x": anom["coords"][1],
                    "score": anom["combined_score"],
                }
                for anom in anomalies_data
            ]
            heatmap_result = generate_heatmap(
                image_path,
                heatmap_patches,
                patch_size=64,
                alpha=0.6,
            )
            base, _ = os.path.splitext(image_path)
            heatmap_path = f"{base}_heatmap.png"
            heatmap_image = heatmap_result.get("heatmap_image")
            if heatmap_image is not None:
                cv2.imwrite(
                    heatmap_path,
                    cv2.cvtColor(heatmap_image, cv2.COLOR_RGB2BGR),
                )
                result["heatmap_path"] = heatmap_path
        except Exception:
            result["heatmap_path"] = None

    return result
