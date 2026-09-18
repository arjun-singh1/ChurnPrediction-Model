"""
Preprocessing and Feature Engineering Module for Telco Customer Churn Prediction.

Provides automated data cleaning, engineered domain features, categorical encoding,
and numerical scaling pipelines.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Any
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


NUMERICAL_COLS: List[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "avg_monthly_charges",
]

CATEGORICAL_COLS: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw Telco churn dataset.

    Fixes data quality issues:
    - Replaces empty whitespace strings ' ' in 'TotalCharges' with NaN.
    - Converts 'TotalCharges' to float64.
    - Imputes missing 'TotalCharges' for new customers (tenure = 0) with MonthlyCharges.

    Args:
        df (pd.DataFrame): Raw DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame with formatted numeric columns.
    """
    df = df.copy()

    # Drop customerID if present
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges to float, coercing blank spaces ' ' to NaN
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
        # For new customers with tenure == 0, TotalCharges is NaN -> fill with MonthlyCharges * tenure (0) or MonthlyCharges
        mask_missing = df["TotalCharges"].isna()
        df.loc[mask_missing, "TotalCharges"] = df.loc[mask_missing, "MonthlyCharges"] * df.loc[mask_missing, "tenure"]

    # Ensure SeniorCitizen is treated consistently
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate domain-specific engineered features from customer data.

    Features generated:
    1. tenure_group: Binned tenure into business-relevant lifecycle cohorts.
    2. num_services: Count of active paid add-on services subscribed.
    3. avg_monthly_charges: Estimated average monthly spend over total tenure.

    Args:
        df (pd.DataFrame): Cleaned DataFrame.

    Returns:
        pd.DataFrame: DataFrame augmented with new engineered features.
    """
    df = df.copy()

    # 1. Tenure Bucket Creation
    labels = ["0-12m", "12-24m", "24-48m", "48-60m", "60m+"]
    bins = [-1, 12, 24, 48, 60, 100]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels).astype(str)

    # 2. Count of Subscribed Services
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    
    # Calculate count of 'Yes' services
    df["num_services"] = 0
    for col in service_cols:
        if col in df.columns:
            df["num_services"] += (df[col] == "Yes").astype(int)

    # 3. Average Monthly Charges Ratio (TotalCharges / max(tenure, 1))
    df["avg_monthly_charges"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )

    return df


def build_preprocessor(
    categorical_cols: Optional[List[str]] = None,
    numerical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """
    Construct a scikit-learn ColumnTransformer for scaling and encoding.

    Args:
        categorical_cols (Optional[List[str]]): List of categorical column names.
        numerical_cols (Optional[List[str]]): List of numerical column names.

    Returns:
        ColumnTransformer: Configured preprocessor object.
    """
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_COLS
    if numerical_cols is None:
        numerical_cols = NUMERICAL_COLS

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extract transformed feature column names from a fitted ColumnTransformer.

    Args:
        preprocessor (ColumnTransformer): Fitted preprocessor.

    Returns:
        List[str]: Clean list of feature names after One-Hot Encoding and Scaling.
    """
    feature_names: List[str] = []
    
    # Extract numerical feature names
    num_cols = preprocessor.transformers_[0][2]
    feature_names.extend(num_cols)
    
    # Extract categorical feature names from OneHotEncoder
    cat_encoder = preprocessor.transformers_[1][1]
    cat_cols = preprocessor.transformers_[1][2]
    cat_feature_names = cat_encoder.get_feature_names_out(cat_cols)
    feature_names.extend(cat_feature_names)

    return feature_names


def preprocess_data(
    df: pd.DataFrame,
    is_train: bool = True,
    preprocessor: Optional[ColumnTransformer] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], ColumnTransformer, List[str]]:
    """
    Complete end-to-end preprocessing pipeline for training or inference.

    Args:
        df (pd.DataFrame): Input DataFrame (raw or clean).
        is_train (bool): If True, fits preprocessor and extracts target 'Churn'.
        preprocessor (Optional[ColumnTransformer]): Fitted preprocessor if is_train=False.

    Returns:
        Tuple containing:
        - X_transformed (np.ndarray): Scaled and encoded feature matrix.
        - y (Optional[np.ndarray]): Binary target array (1 for Churn='Yes', 0 for 'No') or None.
        - preprocessor (ColumnTransformer): Fitted preprocessor instance.
        - feature_names (List[str]): List of output feature names.
    """
    df_clean = clean_data(df)
    df_feat = create_features(df_clean)

    y: Optional[np.ndarray] = None
    if "Churn" in df_feat.columns:
        y = (df_feat["Churn"] == "Yes").astype(int).values
        df_features = df_feat.drop(columns=["Churn"])
    else:
        df_features = df_feat

    num_cols = [c for c in NUMERICAL_COLS if c in df_features.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in df_features.columns]

    if is_train or preprocessor is None:
        preprocessor = build_preprocessor(cat_cols, num_cols)
        X_transformed = preprocessor.fit_transform(df_features)
    else:
        X_transformed = preprocessor.transform(df_features)

    feature_names = get_feature_names(preprocessor)

    return X_transformed, y, preprocessor, feature_names


if __name__ == "__main__":
    from data_loader import load_raw_data

    raw_df = load_raw_data()
    X, y, prep, names = preprocess_data(raw_df, is_train=True)
    print(f"Transformed matrix shape: {X.shape}")
    print(f"Target distribution: {np.bincount(y)}")
    print(f"Total features: {len(names)}")
