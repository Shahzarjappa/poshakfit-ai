"""
Configuration module containing all constant values, brand size offsets,
and feature definitions shared across data generation, training, and API endpoints.
"""

import os
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

# Load environment variables from a .env file if it exists
load_dotenv()

# ==========================================
# PATH CONFIGURATION
# ==========================================

# Base Directory path pointing to the project root
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Models folder path for local cache storage
MODELS_DIR: Path = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Data folder path for saving datasets and SQLite DB
DATA_DIR: Path = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Database path for SQLite analytics logging
DB_PATH: str = str(DATA_DIR / "analytics.db")

# ==========================================
# DATASET FEATURE CONSTRAINTS
# ==========================================

# Random state seed value for reproducibility
RANDOM_STATE: int = 42

# Total number of generated rows in the synthetic dataset
DATASET_ROWS: int = 6000

# Genders list
GENDERS: List[str] = ["Male", "Female"]

# Height constraints in cm by gender
HEIGHT_RANGES: Dict[str, Dict[str, int]] = {
    "Male": {"min": 160, "max": 185},
    "Female": {"min": 148, "max": 172}
}

# Weight constraints in kg by gender
WEIGHT_RANGES: Dict[str, Dict[str, int]] = {
    "Male": {"min": 55, "max": 100},
    "Female": {"min": 42, "max": 85}
}

# Age range constraints
AGE_RANGE: Dict[str, int] = {"min": 16, "max": 60}

# Body shape categories
BODY_SHAPES: List[str] = ["Hourglass", "Pear", "Apple", "Athletic", "Rectangle"]

# Fit preferences
FIT_PREFERENCES: List[str] = ["Slim", "Regular", "Loose"]

# Brands in Pakistani market
BRANDS: List[str] = ["Sapphire", "Khaadi", "Limelight", "Ethnic", "Zellbury", "Gul Ahmed"]

# Brand sizing offset definitions relative to true-to-size standard
# Negative offset means brand runs small (larger sizing label needed)
# Positive offset means brand runs large (smaller sizing label needed)
BRAND_SIZE_OFFSETS: Dict[str, int] = {
    "Sapphire": -1,
    "Khaadi": 0,
    "Limelight": -1,
    "Ethnic": 0,
    "Zellbury": 1,
    "Gul Ahmed": 1
}

# Clothing categories
CATEGORIES: List[str] = ["Kurta", "Shalwar Kameez", "Lawn Suit", "Formal Shirt", "Casual Top", "Trousers"]

# Target clothing size labels
SIZES: List[str] = ["XS", "S", "M", "L", "XL", "XXL"]

# ==========================================
# MODEL CONFIGURATION
# ==========================================

# Joblib filenames for artifacts saved
MODEL_FILENAME: str = "model.joblib"
ENCODER_FILENAME: str = "encoder.joblib"
SCALER_FILENAME: str = "scaler.joblib"

# Hugging Face Repo details derived from Environment
HF_TOKEN: str = os.getenv("HF_TOKEN", "")
HF_REPO_ID: str = os.getenv("HF_REPO_ID", "")
