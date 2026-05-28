"""
Model training script for Pakistani clothing size recommendations.
Loads the synthetic dataset, splits it, preprocesses it, tunes a Random Forest
classifier using GridSearchCV (cv=3), and saves the joblib artifacts.
"""

import sys
import pandas as pd
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import (
    RANDOM_STATE,
    MODELS_DIR,
    DATA_DIR,
    MODEL_FILENAME,
    ENCODER_FILENAME,
    SCALER_FILENAME
)
from utils.preprocessing import SizeDataPreprocessor


def train_pipeline() -> None:
    """
    Load dataset, preprocess features, perform grid search, evaluate, and save artifacts.
    """
    # 1. Load Generated Dataset
    data_path = DATA_DIR / "clothing_sizes.csv"
    if not data_path.exists():
        print(f"Dataset not found at {data_path}. Please run generate_dataset.py first.")
        sys.exit(1)
        
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Separate features and target
    X = df.drop(columns=["size"])
    y = df["size"]

    # 2. Split dataset 80/20 train/test
    print("Splitting dataset into train/test (80/20 split)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Fit and Apply Preprocessing
    print("Preprocessing data features...")
    preprocessor = SizeDataPreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 4. Perform GridSearchCV on RandomForestClassifier
    # Restrict hyperparameters to optimize for CPU execution time
    param_grid = {
        "max_depth": [10, 20, None],
        "max_features": ["sqrt", "log2"]
    }
    
    print("Initializing RandomForestClassifier grid search...")
    rf_base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        verbose=1,
        n_jobs=-1
    )

    print("Fitting model...")
    grid_search.fit(X_train_processed, y_train)

    best_model = grid_search.best_estimator_
    print(f"\nBest Hyperparameters found: {grid_search.best_params_}")

    # 5. Evaluate Performance
    y_pred = best_model.predict(X_test_processed)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Set Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 6. Save Artifacts to models/
    print("Saving trained model and preprocessing encoders...")
    joblib.dump(best_model, MODELS_DIR / MODEL_FILENAME)
    preprocessor.save(
        encoder_path=MODELS_DIR / ENCODER_FILENAME,
        scaler_path=MODELS_DIR / SCALER_FILENAME
    )
    print(f"Artifacts successfully saved to {MODELS_DIR}")

    # =====================================================================
    # FUTURE TF/KERAS UPGRADE PATH (Commented Scaffold)
    # =====================================================================
    # Note: Keras training requires GPU/TPU or significant CPU computation,
    # which is not feasible for the free Colab tier constraints.
    # Below is the scaffold for future neural network upgrade path:
    """
    # import tensorflow as tf
    # from tensorflow.keras import layers, models
    # from sklearn.preprocessing import LabelEncoder
    
    # # Label Encode size target
    # label_encoder = LabelEncoder()
    # y_train_encoded = label_encoder.fit_transform(y_train)
    # y_test_encoded = label_encoder.transform(y_test)
    # y_train_cat = tf.keras.utils.to_categorical(y_train_encoded)
    # y_test_cat = tf.keras.utils.to_categorical(y_test_encoded)
    
    # # Define sequential neural network
    # keras_model = models.Sequential([
    #     layers.Dense(64, activation='relu', input_shape=(X_train_processed.shape[1],)),
    #     layers.Dropout(0.2),
    #     layers.Dense(32, activation='relu'),
    #     layers.Dense(6, activation='softmax') # 6 output sizes (XS to XXL)
    # ])
    
    # keras_model.compile(
    #     optimizer='adam',
    #     loss='categorical_crossentropy',
    #     metrics=['accuracy']
    # )
    
    # # Train Keras model
    # keras_model.fit(
    #     X_train_processed, y_train_cat,
    #     epochs=30,
    #     batch_size=32,
    #     validation_data=(X_test_processed, y_test_cat)
    # )
    
    # # Save keras model
    # keras_model.save('models/clothing_size_keras_model.h5')
    # joblib.dump(label_encoder, 'models/label_encoder.joblib')
    """


if __name__ == "__main__":
    train_pipeline()
