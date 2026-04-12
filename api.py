from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import shutil
import os
import json
import numpy as np
from unified_pipeline import process_input

def convert_to_serializable(obj):
    """Convert numpy and other non-JSON types to JSON-serializable types."""
    if isinstance(obj, dict):
        # Special handling for heatmap_path - convert to relative HTTP path
        result = {}
        for k, v in obj.items():
            if k == "heatmap_path" and v:
                # Convert absolute path to relative HTTP path
                v = v.replace("\\", "/")  # Windows path separator to forward slash
                if "uploads" in v:
                    v = v.split("uploads/")[-1]  # Get just the filename after uploads/
                    v = f"uploads/{v}"  # Add uploads/ prefix back
                result[k] = v
            else:
                result[k] = convert_to_serializable(v)
        return result
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        return str(obj)

# Initialize FastAPI App
app = FastAPI(
    title="MedForge API",
    version="1.0",
    description="FastAPI backend for MedForge image forgery detection and document processing"
)

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (or specify ["http://localhost:5173"] for production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount uploads directory for serving heatmaps
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Create upload directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Main prediction endpoint for MedForge.
    
    Accepts image files (.jpg, .png, .jpeg, .bmp) or PDF files (.pdf).
    
    Returns:
        - status: success or error
        - file_type: detected file type (image or pdf)
        - is_forged: forgery detection result (for images)
        - forgery_confidence: confidence score
        - models_output: output from all detection models
        - ocr_data: OCR results (if applicable)
        - heatmap_data: heatmap generation results
        - message: error message (if any)
    """
    try:
        # Save uploaded file safely
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        
        print(f"\n📥 Received file: {file.filename}")
        print(f"📁 Saving to: {file_path}")
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"✅ File saved successfully")
        
        # Call existing MedForge pipeline
        print(f"🔄 Processing file...")
        result = process_input(file_path)
        
        print(f"✅ Processing complete")
        
        # Convert all non-serializable types
        result = convert_to_serializable(result)
        
        print(f"📤 Sending result to frontend\n")
        
        # Optional: Clean up uploaded file after processing
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"🗑️ Temporary file deleted")
        
        return result
    
    except Exception as e:
        print(f"❌ Error in /predict endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Server error: {str(e)}"
            }
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "MedForge API",
        "version": "1.0"
    }

@app.get("/test")
async def test_endpoint():
    """Test endpoint to verify backend is working."""
    return {
        "status": "success",
        "message": "Backend is working correctly",
        "uploads_dir": UPLOAD_DIR,
        "uploads_dir_exists": os.path.exists(UPLOAD_DIR)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
