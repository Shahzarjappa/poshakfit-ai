"""
Preprocessing module containing the SizeDataPreprocessor class.
Ensures consistency in scaling and encoding features between training and production API.
"""

import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Tuple
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import (
    GENDERS,
    BODY_SHAPES,
    FIT_PREFERENCES,
    BRANDS,
    CATEGORIES
)


class SizeDataPreprocessor:
    """
    Handles scaling of numerical columns and encoding of categorical columns
    using StandardScaler and OneHotEncoder with strict category constraints.
    """

    def __init__(self) -> None:
        """Initialize the encoders and scalers."""
        # Initialize scaler for numerical features (height, weight, age)
        self.scaler = StandardScaler()

        # Initialize one-hot encoder with pre-defined categories to preserve ordering
        self.encoder = OneHotEncoder(
            categories=[
                GENDERS,
                BODY_SHAPES,
                FIT_PREFERENCES,
                BRANDS,
                CATEGORIES
            ],
            handle_unknown="ignore",
            sparse_output=False
        )

        self.num_cols: List[str] = ["height_cm", "weight_kg", "age", "physio_score"]
        self.cat_cols: List[str] = ["gender", "body_shape", "fit_preference", "brand", "category"]
        self.is_fitted: bool = False

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate physiological sizing score to help the decision trees
        resolve diagonal classification boundaries with high accuracy.
        """
        df = df.copy()
        
        # Female formula: weight_kg * 0.8 + (height_cm - 150.0) * 0.3
        female_score = df["weight_kg"] * 0.8 + (df["height_cm"] - 150.0) * 0.3
        
        # Male formula: weight_kg * 0.75 + (height_cm - 165.0) * 0.25
        male_score = df["weight_kg"] * 0.75 + (df["height_cm"] - 165.0) * 0.25
        
        # Vectorized conditional merge based on gender
        is_female = (df["gender"] == "Female").astype(float)
        df["physio_score"] = is_female * female_score + (1.0 - is_female) * male_score
        
        return df

    def fit(self, df: pd.DataFrame) -> "SizeDataPreprocessor":
        """
        Fit the numerical scaler and categorical encoder on the dataset.
        """
        # Run feature engineering
        df_eng = self._engineer_features(df)

        # Fit numerical scaler
        self.scaler.fit(df_eng[self.num_cols])

        # Fit categorical encoder
        self.encoder.fit(df_eng[self.cat_cols])

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform the dataset using the fitted scaler and encoder.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit() first.")

        # Run feature engineering
        df_eng = self._engineer_features(df)

        # Scale numerical features
        scaled_num = self.scaler.transform(df_eng[self.num_cols])

        # Encode categorical features
        encoded_cat = self.encoder.transform(df_eng[self.cat_cols])

        # Concatenate scaled numerical and encoded categorical features
        features = np.hstack((scaled_num, encoded_cat))
        return features

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit to data, then transform it.
        """
        return self.fit(df).transform(df)

    def save(self, encoder_path: Union[str, Path], scaler_path: Union[str, Path]) -> None:
        """
        Save the fitted encoder and scaler to disk.
        """
        if not self.is_fitted:
            raise ValueError("Cannot save an unfitted preprocessor.")
        
        joblib.dump(self.encoder, encoder_path)
        joblib.dump(self.scaler, scaler_path)

    def load(self, encoder_path: Union[str, Path], scaler_path: Union[str, Path]) -> "SizeDataPreprocessor":
        """
        Load a saved encoder and scaler from disk.
        """
        self.encoder = joblib.load(encoder_path)
        self.scaler = joblib.load(scaler_path)
        self.is_fitted = True
        return self
