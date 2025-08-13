"""Common utilities and model for delivery time prediction"""

import os
import json
import pickle
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from dotenv import load_dotenv
from geopy.distance import geodesic

load_dotenv()

# Configuration
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "interview-project")
BQ_DATASET = os.getenv("BQ_DATASET", "logistics")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET_COLUMN = "delivery_days"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeliveryTimePredictor:
    """
    Basic XGBoost model for predicting delivery times.
    Intentionally simplified with room for improvements.
    """

    def __init__(self, version: str = MODEL_VERSION):
        self.version = version
        self.model = None
        self.feature_names = None
        self.model_path = MODEL_DIR / f"delivery_model_{version}.pkl"
        self.metadata_path = MODEL_DIR / f"delivery_model_{version}_metadata.json"

        self.params = {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "random_state": RANDOM_SEED,
            "objective": "reg:squarederror",
        }

    def train(self, X: pd.DataFrame, y: pd.Series, eval_metric: str = "mae") -> Dict:
        """
        Train the XGBoost model.

        Issues for discussion:
        - No cross-validation
        - Simple train/test split (not time-based)
        - No hyperparameter tuning
        - No feature scaling (XGBoost handles it, but still...)
        - No handling of imbalanced data
        """

        logger.info("Starting model training...")

        self.feature_names = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )

        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Test set size: {len(X_test)}")

        self.model = xgb.XGBRegressor(**self.params)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            eval_metric=eval_metric,
            verbose=False,
        )

        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        test_metrics = self._calculate_metrics(y_test, y_test_pred)

        results = {
            "version": self.version,
            "trained_at": datetime.now().isoformat(),
            "n_features": len(self.feature_names),
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "params": self.params,
            "feature_names": self.feature_names,
        }

        logger.info("Training completed!")
        logger.info(f"Train MAE: {train_metrics['mae']:.2f} days")
        logger.info(f"Test MAE: {test_metrics['mae']:.2f} days")
        logger.info(f"Test RMSE: {test_metrics['rmse']:.2f} days")
        logger.info(f"Test R2: {test_metrics['r2']:.3f}")

        if train_metrics["mae"] < test_metrics["mae"] * 0.7:
            logger.warning("Model may be overfitting!")

        return results

    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict:
        """Calculate evaluation metrics"""

        y_pred = np.maximum(y_pred, 0)

        metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "median_error": np.median(np.abs(y_true - y_pred)),
            "max_error": np.max(np.abs(y_true - y_pred)),
            "mean_prediction": np.mean(y_pred),
            "std_prediction": np.std(y_pred),
        }

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data"""

        if self.model is None:
            raise ValueError("Model not trained yet!")

        missing_features = set(self.feature_names) - set(X.columns)
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
            for feat in missing_features:
                X[feat] = 0

        X = X[self.feature_names]

        predictions = self.model.predict(X)

        predictions = np.maximum(predictions, 0)
        predictions = np.round(predictions, 1)

        return predictions

    def get_feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Get feature importance scores"""

        if self.model is None:
            raise ValueError("Model not trained yet!")

        importance = self.model.get_booster().get_score(importance_type=importance_type)

        importance_df = pd.DataFrame(
            [{"feature": k, "importance": v} for k, v in importance.items()]
        )

        importance_df = importance_df.sort_values("importance", ascending=False)

        importance_df["rank"] = range(1, len(importance_df) + 1)

        return importance_df

    def save_model(self) -> None:
        """Save model and metadata"""

        if self.model is None:
            raise ValueError("No model to save!")

        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)

        metadata = {
            "version": self.version,
            "saved_at": datetime.now().isoformat(),
            "feature_names": self.feature_names,
            "params": self.params,
        }

        with open(self.metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Model saved to {self.model_path}")

    def load_model(self) -> None:
        """Load saved model"""

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        if self.metadata_path.exists():
            with open(self.metadata_path, "r") as f:
                metadata = json.load(f)
                self.feature_names = metadata.get("feature_names", [])
                self.params = metadata.get("params", {})

        logger.info(f"Model loaded from {self.model_path}")

    def analyze_errors(
        self, X: pd.DataFrame, y_true: pd.Series, segment_col: Optional[str] = None
    ) -> pd.DataFrame:
        """Analyze prediction errors by segment"""

        y_pred = self.predict(X)
        errors = y_true - y_pred

        analysis_df = X.copy()
        analysis_df["y_true"] = y_true
        analysis_df["y_pred"] = y_pred
        analysis_df["error"] = errors
        analysis_df["abs_error"] = np.abs(errors)
        analysis_df["pct_error"] = (errors / y_true) * 100

        if segment_col and segment_col in X.columns:
            segment_stats = (
                analysis_df.groupby(segment_col)
                .agg(
                    {
                        "abs_error": ["mean", "median", "std"],
                        "error": ["mean"],
                        "y_true": ["count"],
                    }
                )
                .round(2)
            )

            return segment_stats

        return analysis_df


def calculate_distance(row: pd.Series) -> float:
    """Calculate shipping distance between two addresses"""
    try:
        from_addr = json.loads(row["from_address"])
        to_addr = json.loads(row["to_address"])

        from_coords = (from_addr["latitude"], from_addr["longitude"])
        to_coords = (to_addr["latitude"], to_addr["longitude"])

        # Calculate distance in miles
        distance = geodesic(from_coords, to_coords).miles
        return round(distance, 2)
    except:
        return 0.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from raw data - common logic for both data sources"""
    logger.info("Engineering features...")

    # Parse address JSON if needed
    if "from_address" in df.columns and isinstance(df["from_address"].iloc[0], str):
        df["from_address_parsed"] = df["from_address"].apply(json.loads)
        df["to_address_parsed"] = df["to_address"].apply(json.loads)

        df["from_state"] = df["from_address_parsed"].apply(
            lambda x: x.get("state", ""))
        df["to_state"] = df["to_address_parsed"].apply(
            lambda x: x.get("state", ""))

        # Calculate shipping distance
        logger.info("Calculating shipping distances...")
        df["shipping_distance"] = df.apply(calculate_distance, axis=1)

    # Package features
    if all(col in df.columns for col in ["height", "length", "width"]):
        df["package_volume"] = df["height"] * df["length"] * df["width"]
        df["dimensional_weight"] = df["package_volume"] / 139  # Standard divisor
        
        if "weight" in df.columns:
            df["weight_ratio"] = df["weight"] / (df["dimensional_weight"] + 0.01)

    # Service level encoding
    if "service_level" in df.columns:
        service_level_map = {
            "economy": 1,
            "standard": 2,
            "three_day": 3,
            "two_day": 4,
            "overnight": 5,
        }
        df["service_level_encoded"] = (
            df["service_level"].map(service_level_map).fillna(0)
        )

    # Time-based features
    if "day_of_week" in df.columns:
        df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)
    
    if "month" in df.columns:
        df["is_holiday_season"] = df["month"].isin([11, 12]).astype(int)

    return df


def prepare_training_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare data for model training - common logic for both data sources"""
    
    # Filter out rows with missing target
    df = df[df[TARGET_COLUMN].notna()].copy()

    # Define feature columns
    numeric_features = [
        "shipping_distance",
        "package_volume",
        "weight",
        "dimensional_weight", 
        "weight_ratio",
        "service_level_encoded",
        "is_weekend",
        "is_holiday_season",
        "day_of_week",
        "month",
    ]
    
    categorical_features = ["carrier_name", "from_state", "to_state"]
    
    # Get available numeric features
    available_features = [col for col in numeric_features if col in df.columns]
    
    # Handle categorical features
    categorical_cols = [col for col in categorical_features if col in df.columns]
    
    # Check if categorical features are already one-hot encoded
    categorical_prefix = ["carrier_name_", "from_state_", "to_state_"]
    encoded_features = []
    
    for col in df.columns:
        for prefix in categorical_prefix:
            if col.startswith(prefix):
                encoded_features.append(col)
                break
    
    if encoded_features:
        # Use pre-encoded features
        X = df[available_features + encoded_features].copy()
    elif categorical_cols:
        # One-hot encode categorical features
        logger.info(f"One-hot encoding categorical features: {categorical_cols}")
        X = df[available_features + categorical_cols].copy()
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    else:
        # Only numeric features
        X = df[available_features].copy()

    y = df[TARGET_COLUMN].copy()

    # Fill missing values
    X = X.fillna(0)

    logger.info(f"Prepared {len(X)} samples with {X.shape[1]} features")
    logger.info(f"Target variable range: {y.min():.1f} to {y.max():.1f} days")

    return X, y


def get_feature_summary(X: pd.DataFrame) -> pd.DataFrame:
    """Get summary statistics for features"""
    summary = pd.DataFrame(
        {
            "feature": X.columns,
            "dtype": X.dtypes.values,
            "missing_pct": (X.isna().sum() / len(X) * 100).values,
            "unique_values": [X[col].nunique() for col in X.columns],
            "mean": [
                X[col].mean() if X[col].dtype in ["float64", "int64"] else None
                for col in X.columns
            ],
            "std": [
                X[col].std() if X[col].dtype in ["float64", "int64"] else None
                for col in X.columns
            ],
        }
    )

    return summary.sort_values("missing_pct", ascending=False)