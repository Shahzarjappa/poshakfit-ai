"""
FastAPI application for Pakistani brand clothing size recommendation system.
Contains endpoints for predicting sizes, fetching brand metadata, and monitoring
prediction analytics logged into a SQLite database. Implements memory-safe lazy model loading.
"""

import sys
import sqlite3
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import shutil

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import (
    MODELS_DIR,
    MODEL_FILENAME,
    ENCODER_FILENAME,
    SCALER_FILENAME,
    DB_PATH,
    BRANDS,
    CATEGORIES,
    SIZES,
    BRAND_SIZE_OFFSETS,
    HF_REPO_ID,
    HF_TOKEN
)
from utils.preprocessing import SizeDataPreprocessor

# Create FastAPI app instance
app = FastAPI(
    title="Pakistani Clothing Size Predictor API",
    description="Production-ready machine learning size prediction service for local fashion brands.",
    version="1.0.0"
)

# Enable CORS for cross-origin requests (necessary for Streamlit Cloud to call Render API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model cache
_MODEL_CACHE: Dict[str, Any] = {
    "model": None,
    "preprocessor": None,
    "loaded": False
}

# ==========================================
# PYDANTIC SCHEMAS
# ==========================================

class PredictRequest(BaseModel):
    gender: str
    height_cm: float
    weight_kg: float
    age: int
    body_shape: str
    fit_preference: str
    brand: str
    category: str

class AlternativeSize(BaseModel):
    size: str
    fit_type: str
    reason: str

class PredictResponse(BaseModel):
    predicted_size: str
    confidence: float
    return_risk: float
    alternative_sizes: List[AlternativeSize]
    brand_note: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    hf_repo_id: str
    database_initialized: bool

class BrandInfo(BaseModel):
    name: str
    offset: int
    description: str

# ==========================================
# SQLITE DATABASE INITIALIZATION
# ==========================================

def init_db() -> None:
    """
    Initialize SQLite database and create logs table if it does not exist.
    """
    # Ensure parent directory exists
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender TEXT NOT NULL,
            height_cm REAL NOT NULL,
            weight_kg REAL NOT NULL,
            age INTEGER NOT NULL,
            body_shape TEXT NOT NULL,
            fit_preference TEXT NOT NULL,
            brand TEXT NOT NULL,
            category TEXT NOT NULL,
            predicted_size TEXT NOT NULL,
            confidence REAL NOT NULL,
            return_risk REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction_to_db(req: PredictRequest, size: str, confidence: float, risk: float) -> None:
    """
    Write single prediction history to the local database.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        now = datetime.datetime.utcnow().isoformat()
        cursor.execute("""
            INSERT INTO predictions (
                gender, height_cm, weight_kg, age, body_shape, 
                fit_preference, brand, category, predicted_size, 
                confidence, return_risk, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            req.gender, req.height_cm, req.weight_kg, req.age, req.body_shape,
            req.fit_preference, req.brand, req.category, size,
            confidence, risk, now
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging prediction: {e}")


@app.on_event("startup")
def startup_event() -> None:
    """
    Perform database initialization on application startup.
    """
    # Initialize SQLite database
    init_db()
    print("Database initialized successfully.")

# ==========================================
# LAZY MODEL LOADING FUNCTION
# ==========================================

def get_model_and_preprocessor() -> Tuple[Any, SizeDataPreprocessor]:
    """
    Lazy loads the machine learning model and preprocessors.
    If local joblib files are missing, downloads them from Hugging Face Hub.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE["loaded"]:
        return _MODEL_CACHE["model"], _MODEL_CACHE["preprocessor"]

    model_path = MODELS_DIR / MODEL_FILENAME
    encoder_path = MODELS_DIR / ENCODER_FILENAME
    scaler_path = MODELS_DIR / SCALER_FILENAME

    # Check if files exist locally; if not, download from HF Hub
    if not (model_path.exists() and encoder_path.exists() and scaler_path.exists()):
        print("Local model artifacts missing. Initiating download from Hugging Face Hub...")
        
        if not HF_REPO_ID:
            raise RuntimeError(
                "Model artifacts missing locally and HF_REPO_ID is not configured. "
                "Unable to lazy-load model."
            )
            
        from huggingface_hub import hf_hub_download
        
        token = HF_TOKEN if HF_TOKEN else None
        
        try:
            # Download model.joblib
            print(f"Downloading {MODEL_FILENAME}...")
            cached_m = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME, token=token)
            shutil.copy(cached_m, model_path)
            
            # Download encoder.joblib
            print(f"Downloading {ENCODER_FILENAME}...")
            cached_e = hf_hub_download(repo_id=HF_REPO_ID, filename=ENCODER_FILENAME, token=token)
            shutil.copy(cached_e, encoder_path)
            
            # Download scaler.joblib
            print(f"Downloading {SCALER_FILENAME}...")
            cached_s = hf_hub_download(repo_id=HF_REPO_ID, filename=SCALER_FILENAME, token=token)
            shutil.copy(cached_s, scaler_path)
            
            print("Downloads completed successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load model files from Hugging Face Hub: {e}")

    # Load artifacts into memory
    try:
        print("Loading model and preprocessors into memory...")
        model = joblib.load(model_path)
        preprocessor = SizeDataPreprocessor()
        preprocessor.load(encoder_path, scaler_path)
        
        # Cache artifacts
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["preprocessor"] = preprocessor
        _MODEL_CACHE["loaded"] = True
        
        print("Model and preprocessors successfully loaded.")
        return model, preprocessor
    except Exception as e:
        raise RuntimeError(f"Error loading model artifacts: {e}")

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def read_root() -> Dict[str, str]:
    """
    Root endpoint returning basic info and links.
    """
    return {
        "app": "PoshakFit AI Pakistani Clothing Size Recommendation API",
        "status": "online",
        "documentation": "/docs",
        "health": "/api/v1/health"
    }

@app.get("/api/v1/health", response_model=HealthResponse)
def get_health() -> Dict[str, Any]:
    """
    Check API state, database, and whether the model is cached.
    """
    db_exists = Path(DB_PATH).exists()
    return {
        "status": "healthy",
        "model_loaded": _MODEL_CACHE["loaded"],
        "hf_repo_id": HF_REPO_ID if HF_REPO_ID else "NOT_CONFIGURED",
        "database_initialized": db_exists
    }


@app.get("/api/v1/brands", response_model=List[BrandInfo])
def get_brands() -> List[Dict[str, Any]]:
    """
    Retrieve information about supported Pakistani brands and their size offsets.
    """
    brand_list = []
    for brand in BRANDS:
        offset = BRAND_SIZE_OFFSETS[brand]
        if offset < 0:
            desc = "Runs small. We recommend choosing a size larger than your regular fit."
        elif offset > 0:
            desc = "Runs large. We recommend choosing a size smaller than your regular fit."
        else:
            desc = "True to size. Standard fit matches physical size charts."
            
        brand_list.append({
            "name": brand,
            "offset": offset,
            "description": desc
        })
    return brand_list


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict_size(request: PredictRequest) -> Dict[str, Any]:
    """
    Predict optimal size, alternative options, confidence, and returns risk.
    """
    # 1. Input parameter validation
    if request.brand not in BRANDS:
        raise HTTPException(status_code=400, detail=f"Unsupported brand: {request.brand}")
    if request.category not in CATEGORIES:
        raise HTTPException(status_code=400, detail=f"Unsupported clothing category: {request.category}")

    try:
        # 2. Get Model and Preprocessor (lazy load)
        model, preprocessor = get_model_and_preprocessor()
        
        # 3. Structure request into a dataframe format
        input_data = pd.DataFrame([{
            "gender": request.gender,
            "height_cm": request.height_cm,
            "weight_kg": request.weight_kg,
            "age": request.age,
            "body_shape": request.body_shape,
            "fit_preference": request.fit_preference,
            "brand": request.brand,
            "category": request.category
        }])

        # 4. Transform features
        features = preprocessor.transform(input_data)

        # 5. Model prediction & probabilities
        probs = model.predict_proba(features)[0]
        classes = model.classes_
        
        # Find maximum class probability
        max_idx = np.argmax(probs)
        predicted_size = str(classes[max_idx])
        confidence = float(probs[max_idx])

        # 6. Calculate Return Risk
        # Base risk is the inverse of model confidence
        base_risk = (1.0 - confidence) * 100.0
        
        # Additional fit-related risk adjustments
        shape_risk = 0.0
        if request.body_shape in ["Apple", "Pear"] and request.fit_preference == "Slim":
            shape_risk = 15.0  # High sizing mismatch risk for slim fits on apple/pear builds
        elif request.body_shape == "Athletic" and request.category in ["Formal Shirt", "Trousers"]:
            shape_risk = 8.0   # Muscular builds run risk on structured formals/trousers
            
        return_risk = float(np.clip(base_risk + shape_risk, 5.0, 95.0))

        # 7. Generate Alternative Sizes recommendations
        size_idx = SIZES.index(predicted_size)
        alternative_sizes = []
        
        # Suggest smaller size
        if size_idx > 0:
            alternative_sizes.append({
                "size": SIZES[size_idx - 1],
                "fit_type": "Snug Fit",
                "reason": f"Choose {SIZES[size_idx - 1]} if you prefer a tighter, form-hugging fit."
            })
            
        # Suggest larger size
        if size_idx < len(SIZES) - 1:
            alternative_sizes.append({
                "size": SIZES[size_idx + 1],
                "fit_type": "Relaxed Fit",
                "reason": f"Choose {SIZES[size_idx + 1]} if you prefer a looser, roomier drape."
            })

        # 8. Define brand offset note
        offset = BRAND_SIZE_OFFSETS[request.brand]
        if offset < 0:
            brand_note = f"{request.brand} runs small (-1 offset). Our prediction already accounted for this."
        elif offset > 0:
            brand_note = f"{request.brand} runs large (+1 offset). Our prediction already accounted for this."
        else:
            brand_note = f"{request.brand} is true to size."

        # 9. Asynchronously log interaction details to local DB
        log_prediction_to_db(request, predicted_size, confidence, return_risk)

        return {
            "predicted_size": predicted_size,
            "confidence": confidence,
            "return_risk": return_risk,
            "alternative_sizes": alternative_sizes,
            "brand_note": brand_note
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/api/v1/analytics")
def get_analytics() -> Dict[str, Any]:
    """
    Query historical prediction statistics from SQLite database.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM predictions", conn)
        conn.close()
        
        if df.empty:
            return {
                "total_predictions": 0,
                "brand_counts": {},
                "size_counts": {},
                "average_confidence": 0.0,
                "average_return_risk": 0.0
            }

        # Calculate metrics
        total = len(df)
        avg_conf = float(df["confidence"].mean())
        avg_risk = float(df["return_risk"].mean())
        
        # Group distributions
        brand_dist = df["brand"].value_counts().to_dict()
        size_dist = df["predicted_size"].value_counts().to_dict()
        
        return {
            "total_predictions": total,
            "brand_counts": brand_dist,
            "size_counts": size_dist,
            "average_confidence": avg_conf,
            "average_return_risk": avg_risk
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analytics database error: {str(e)}")
