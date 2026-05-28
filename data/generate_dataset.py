"""
Dataset generation script to create exactly 6,000 synthetic records of clothing sizes.
Uses physical formulas, body shapes, fit preferences, and brand size offsets
to assign realistic sizes, with added random noise.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import (
    RANDOM_STATE,
    DATASET_ROWS,
    GENDERS,
    HEIGHT_RANGES,
    WEIGHT_RANGES,
    AGE_RANGE,
    BODY_SHAPES,
    FIT_PREFERENCES,
    BRANDS,
    BRAND_SIZE_OFFSETS,
    CATEGORIES,
    SIZES,
    DATA_DIR
)


def calculate_base_score(
    gender: str,
    height: float,
    weight: float,
    body_shape: str,
    fit_pref: str
) -> float:
    """
    Calculate the base size score based on physical characteristics,
    body shape adjustments, and fit preferences.
    """
    # 1. Gender-specific physical size formulas
    if gender == "Female":
        base = (weight * 0.8) + ((height - 150.0) * 0.3)
    else:  # Male
        base = (weight * 0.75) + ((height - 165.0) * 0.25)

    # 2. Body shape adjustment (affects dimensions/sizing)
    # Hourglass/Rectangle are baseline.
    shape_offset = 0.0
    if body_shape == "Apple":
        shape_offset = 2.0  # Runs slightly larger due to waist width
    elif body_shape == "Pear":
        shape_offset = 1.0  # Slightly larger for hip room
    elif body_shape == "Athletic":
        shape_offset = 1.0  # Muscular build, shoulder/chest clearance

    # 3. Fit preference adjustment
    fit_offset = 0.0
    if fit_pref == "Slim":
        fit_offset = -2.0  # Prefer tighter fit -> recommend smaller size
    elif fit_pref == "Loose":
        fit_offset = 2.0  # Prefer roomier fit -> recommend larger size

    return base + shape_offset + fit_offset


def generate_synthetic_data() -> pd.DataFrame:
    """
    Generate exactly 6,000 synthetic profiles and label them with clothing sizes
    taking into account brand offsets.
    """
    # Seed generators for exact reproducibility
    np.random.seed(RANDOM_STATE)

    records: List[Dict[str, Any]] = []

    # Pre-generate features
    genders = np.random.choice(GENDERS, size=DATASET_ROWS, p=[0.45, 0.55])
    ages = np.random.randint(AGE_RANGE["min"], AGE_RANGE["max"] + 1, size=DATASET_ROWS)
    body_shapes = np.random.choice(BODY_SHAPES, size=DATASET_ROWS)
    fit_preferences = np.random.choice(FIT_PREFERENCES, size=DATASET_ROWS, p=[0.25, 0.50, 0.25])
    brands = np.random.choice(BRANDS, size=DATASET_ROWS)
    categories = np.random.choice(CATEGORIES, size=DATASET_ROWS)

    # Add small normal noise to make it realistic
    noise = np.random.normal(0, 1.0, size=DATASET_ROWS)

    for i in range(DATASET_ROWS):
        gender = genders[i]
        age = int(ages[i])
        body_shape = body_shapes[i]
        fit_pref = fit_preferences[i]
        brand = brands[i]
        category = categories[i]

        # Generate height and weight within constraints
        h_range = HEIGHT_RANGES[gender]
        w_range = WEIGHT_RANGES[gender]
        
        height = float(np.random.uniform(h_range["min"], h_range["max"]))
        weight = float(np.random.uniform(w_range["min"], w_range["max"]))

        # Calculate continuous physical size score
        base_score = calculate_base_score(gender, height, weight, body_shape, fit_pref)
        
        # Add random noise
        final_score = base_score + noise[i]

        # Map final score to size index (0: XS, 1: S, 2: M, 3: L, 4: XL, 5: XXL)
        if final_score < 42.0:
            base_idx = 0
        elif final_score < 50.0:
            base_idx = 1
        elif final_score < 58.0:
            base_idx = 2
        elif final_score < 66.0:
            base_idx = 3
        elif final_score < 74.0:
            base_idx = 4
        else:
            base_idx = 5

        # Brand size offset modification
        # Brand runs small (offset -1) -> user needs larger label (e.g. index increases)
        # Brand runs large (offset +1) -> user needs smaller label (e.g. index decreases)
        offset = BRAND_SIZE_OFFSETS[brand]
        adjusted_idx = base_idx - offset

        # Clip adjusted index to valid range
        final_idx = int(np.clip(adjusted_idx, 0, len(SIZES) - 1))
        size_label = SIZES[final_idx]

        records.append({
            "gender": gender,
            "height_cm": round(height, 1),
            "weight_kg": round(weight, 1),
            "age": age,
            "body_shape": body_shape,
            "fit_preference": fit_pref,
            "brand": brand,
            "category": category,
            "size": size_label
        })

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    # Generate the dataset
    print(f"Generating synthetic dataset of {DATASET_ROWS} records...")
    df_dataset = generate_synthetic_data()

    # Save to disk
    output_path = DATA_DIR / "clothing_sizes.csv"
    df_dataset.to_csv(output_path, index=False)
    print(f"Dataset successfully created and saved to: {output_path}")
    print("\nDataset Sample:")
    print(df_dataset.head())
    print("\nSize distribution:")
    print(df_dataset["size"].value_counts().sort_index())
