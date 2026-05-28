"""
Module to push trained model artifacts (model.joblib, encoder.joblib, scaler.joblib)
to the Hugging Face Hub (free model registry) and generate the repository model card README.
"""

import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, create_repo

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import (
    MODELS_DIR,
    MODEL_FILENAME,
    ENCODER_FILENAME,
    SCALER_FILENAME,
    HF_TOKEN,
    HF_REPO_ID
)


def push_to_hub() -> None:
    """
    Authenticate with Hugging Face Hub, create repo if needed,
    and upload model.joblib, encoder.joblib, scaler.joblib along with a README card.
    """
    # 1. Validate environment configuration
    if not HF_TOKEN:
        print("Error: HF_TOKEN is not set in environment or config.py.")
        print("Please configure it in .env or your environment variables.")
        sys.exit(1)

    if not HF_REPO_ID:
        print("Error: HF_REPO_ID is not set in environment or config.py.")
        print("Please configure it in .env (e.g. HF_REPO_ID=your_username/repo_name).")
        sys.exit(1)

    print(f"Target Hugging Face Repository: {HF_REPO_ID}")

    # 2. Check local files
    model_path = MODELS_DIR / MODEL_FILENAME
    encoder_path = MODELS_DIR / ENCODER_FILENAME
    scaler_path = MODELS_DIR / SCALER_FILENAME

    files_to_upload = [model_path, encoder_path, scaler_path]
    for file_path in files_to_upload:
        if not file_path.exists():
            print(f"Error: Required artifact not found: {file_path}")
            print("Please run models/train_model.py first.")
            sys.exit(1)

    # 3. Create the Hugging Face repository
    print("Connecting to Hugging Face Hub...")
    api = HfApi(token=HF_TOKEN)
    
    try:
        print(f"Ensuring repository '{HF_REPO_ID}' exists...")
        create_repo(
            repo_id=HF_REPO_ID,
            token=HF_TOKEN,
            repo_type="model",
            exist_ok=True
        )
        print("Repository verified/created successfully.")
    except Exception as e:
        print(f"Error creating/finding Hugging Face repository: {e}")
        sys.exit(1)

    # 4. Generate README.md Model Card content
    readme_content = f"""---
language: en
license: mit
tags:
- tabular
- size-recommendation
- random-forest
- clothing-size
- pakistani-fashion
- sapphire
- khaadi
- limelight
- ethnic
- zellbury
- gul-ahmed
metrics:
- accuracy
---

# Pakistani Brand Clothing Size Recommendation Model

A RandomForestClassifier trained to predict clothing sizes (`XS`, `S`, `M`, `L`, `XL`, `XXL`) for popular Pakistani fashion brands based on physical characteristics and fit preferences.

## Model Metadata
- **Algorithm**: RandomForestClassifier
- **Dataset Size**: 6,000 synthetic rows (representing typical South Asian body structures)
- **Validation**: 3-fold cross-validation with grid search
- **Framework**: Scikit-Learn

## Brands Supported & Offsets
- **Sapphire** (-1 offset, runs small)
- **Khaadi** (0 offset, true to size)
- **Limelight** (-1 offset, runs small)
- **Ethnic** (0 offset, true to size)
- **Zellbury** (+1 offset, runs large)
- **Gul Ahmed** (+1 offset, runs large)

## Input Features
- `gender` ("Male", "Female")
- `height_cm` (cm)
- `weight_kg` (kg)
- `age` (years)
- `body_shape` ("Hourglass", "Pear", "Apple", "Athletic", "Rectangle")
- `fit_preference` ("Slim", "Regular", "Loose")
- `brand` (brand name)
- `category` (clothing type)

## Artifacts Uploaded
- `model.joblib`: Trained RandomForestClassifier
- `encoder.joblib`: Preprocessing Categorical OneHotEncoder
- `scaler.joblib`: Preprocessing Numerical StandardScaler
"""

    temp_readme = MODELS_DIR / "README.md"
    with open(temp_readme, "w", encoding="utf-8") as f:
        f.write(readme_content)

    # 5. Upload files to the Hub
    print("\nUploading model artifacts to Hugging Face Hub...")
    try:
        # Upload model.joblib
        print(f"Uploading {MODEL_FILENAME}...")
        api.upload_file(
            path_or_fileobj=str(model_path),
            path_in_repo=MODEL_FILENAME,
            repo_id=HF_REPO_ID,
            repo_type="model"
        )

        # Upload encoder.joblib
        print(f"Uploading {ENCODER_FILENAME}...")
        api.upload_file(
            path_or_fileobj=str(encoder_path),
            path_in_repo=ENCODER_FILENAME,
            repo_id=HF_REPO_ID,
            repo_type="model"
        )

        # Upload scaler.joblib
        print(f"Uploading {SCALER_FILENAME}...")
        api.upload_file(
            path_or_fileobj=str(scaler_path),
            path_in_repo=SCALER_FILENAME,
            repo_id=HF_REPO_ID,
            repo_type="model"
        )

        # Upload README.md Model Card
        print("Uploading README.md Model Card...")
        api.upload_file(
            path_or_fileobj=str(temp_readme),
            path_in_repo="README.md",
            repo_id=HF_REPO_ID,
            repo_type="model"
        )

        print("\nAll artifacts uploaded successfully!")
        print(f"View model at: https://huggingface.co/{HF_REPO_ID}")

    except Exception as e:
        print(f"Error uploading files to Hugging Face Hub: {e}")
        sys.exit(1)
    finally:
        # Clean up temporary README file
        if temp_readme.exists():
            os.remove(temp_readme)


if __name__ == "__main__":
    push_to_hub()
