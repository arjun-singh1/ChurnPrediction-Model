"""
Model Training and Evaluation Module for Telco Customer Churn Prediction.

Handles training Logistic Regression, Random Forest, and XGBoost models with cost-sensitive
class weighting, evaluating comprehensive metrics (Precision, Recall, F1, ROC-AUC),
and saving/loading production model pipelines.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def calculate_scale_pos_weight(y_train: np.ndarray) -> float:
    """
    Compute scale_pos_weight ratio for XGBoost based on class imbalance.

    Args:
        y_train (np.ndarray): Binary target values (0 or 1).

    Returns:
        float: Ratio of negative samples to positive samples.
    """
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    if pos_count == 0:
        return 1.0
    return float(neg_count / pos_count)


def get_model_definitions(y_train: np.ndarray, random_state: int = 42) -> Dict[str, Any]:
    """
    Initialize baseline and tree-based classifiers with imbalance handling.

    Args:
        y_train (np.ndarray): Training target array.
        random_state (int): Seed for reproducibility.

    Returns:
        Dict[str, Any]: Dictionary mapping model names to initialized classifier instances.
    """
    scale_pos_weight = calculate_scale_pos_weight(y_train)

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
            C=1.0,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric="logloss",
        ),
    }
    return models


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train all defined machine learning models on the training dataset.

    Args:
        X_train (np.ndarray): Feature matrix.
        y_train (np.ndarray): Target labels.
        random_state (int): Random seed.

    Returns:
        Dict[str, Any]: Trained model instances dictionary.
    """
    models = get_model_definitions(y_train, random_state=random_state)
    trained_models = {}

    for name, model in models.items():
        print(f"[train] Training model: {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def evaluate_models(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """
    Evaluate trained models across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics.

    Args:
        trained_models (Dict[str, Any]): Dictionary of trained models.
        X_test (np.ndarray): Test feature matrix.
        y_test (np.ndarray): Test target vector.

    Returns:
        pd.DataFrame: Table comparing metrics across all models.
    """
    results = []

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(auc, 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    return results_df


def save_pipeline(
    best_model: Any,
    preprocessor: Any,
    feature_names: List[str],
    model_name: str,
    output_path: str = os.path.join("models", "churn_pipeline.joblib"),
) -> None:
    """
    Serialize best model, fitted preprocessor, and feature metadata to joblib.

    Args:
        best_model (Any): Best performing fitted classifier.
        preprocessor (Any): Fitted scikit-learn ColumnTransformer.
        feature_names (List[str]): Extracted feature names.
        model_name (str): Name of the best performing model algorithm.
        output_path (str): File destination path for model export.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "model": best_model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "model_name": model_name,
    }
    joblib.dump(payload, output_path)
    print(f"[train] Production model artifact saved successfully to: {output_path}")


def load_pipeline(input_path: str = os.path.join("models", "churn_pipeline.joblib")) -> Dict[str, Any]:
    """
    Load serialized model pipeline artifact from disk.

    Args:
        input_path (str): Path to stored joblib file.

    Returns:
        Dict[str, Any]: Dictionary containing 'model', 'preprocessor', 'feature_names', and 'model_name'.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Pipeline artifact not found at {input_path}")
    payload = joblib.load(input_path)
    return payload


if __name__ == "__main__":
    from data_loader import load_raw_data
    from preprocessing import preprocess_data
    from sklearn.model_selection import train_test_split

    df = load_raw_data()
    X, y, preprocessor, feature_names = preprocess_data(df, is_train=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    trained = train_all_models(X_train, y_train)
    metrics_df = evaluate_models(trained, X_test, y_test)
    print("\nModel Benchmark Results:\n", metrics_df)
