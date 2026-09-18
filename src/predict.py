"""
Inference and SHAP Explainability Service for Telco Customer Churn Prediction.

Loads production model artifacts, transforms raw customer inputs, computes churn probabilities,
and generates human-readable SHAP-based feature driver explanations.
"""

import os
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List, Tuple, Optional

from src.preprocessing import clean_data, create_features, CATEGORICAL_COLS, NUMERICAL_COLS


class ChurnPredictor:
    """
    Production inference engine for Customer Churn Prediction & Explainability.
    """

    def __init__(self, model_path: str = os.path.join("models", "churn_pipeline.joblib")):
        """
        Initialize predictor by loading saved model pipeline and preprocessor.

        Args:
            model_path (str): Path to stored joblib pipeline artifact.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model pipeline not found at {model_path}. Run training pipeline first."
            )

        payload = joblib.load(model_path)
        self.model: Any = payload["model"]
        self.preprocessor: Any = payload["preprocessor"]
        self.feature_names: List[str] = payload["feature_names"]
        self.model_name: str = payload["model_name"]

        # Initialize SHAP explainer based on model type
        if "XGB" in self.model_name or "Random" in self.model_name:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.Explainer(self.model, mask=np.zeros((1, len(self.feature_names))))

    def _prepare_dataframe(self, customer_data: Dict[str, Any]) -> pd.DataFrame:
        """
        Convert raw single customer dictionary into preprocessed feature matrix.

        Args:
            customer_data (Dict[str, Any]): Dictionary of customer attributes.

        Returns:
            pd.DataFrame: Cleaned and feature-engineered single-row DataFrame.
        """
        df_raw = pd.DataFrame([customer_data])
        df_clean = clean_data(df_raw)
        df_feat = create_features(df_clean)
        return df_feat

    def predict(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict churn probability, risk level, and top 3 SHAP driving factors for a customer.

        Args:
            customer_data (Dict[str, Any]): Raw customer attributes dictionary.

        Returns:
            Dict[str, Any]: Prediction payload containing:
                - churn_probability (float): Risk probability between 0.0 and 1.0.
                - risk_level (str): Categorical risk tier ('Low Risk', 'Medium Risk', 'High Risk').
                - prediction (int): Binary output (1 for Churn, 0 for Retain).
                - top_factors (List[Dict[str, Any]]): Top 3 driving features with SHAP contributions.
                - shap_explanations (List[str]): Natural language explanations of top risk factors.
        """
        df_feat = self._prepare_dataframe(customer_data)
        X_trans = self.preprocessor.transform(df_feat)

        # Predict probability
        prob = float(self.model.predict_proba(X_trans)[0, 1])

        # Assign risk tier
        if prob >= 0.60:
            risk_level = "High Risk"
        elif prob >= 0.35:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        prediction = int(prob >= 0.50)

        # Compute SHAP values for single sample
        shap_values = self.explainer(X_trans)
        
        # Handle SHAP output format differences across explainers
        if hasattr(shap_values, "values"):
            s_vals = shap_values.values[0]
            if s_vals.ndim > 1:  # Multi-class or binary two-column output
                s_vals = s_vals[:, 1]
        else:
            s_vals = np.array(shap_values)[0]

        # Pair feature names with SHAP values and absolute impact
        feature_impacts = []
        for feat, val in zip(self.feature_names, s_vals):
            feature_impacts.append(
                {
                    "feature": feat,
                    "shap_value": float(val),
                    "abs_shap": abs(float(val)),
                }
            )

        # Sort by magnitude of impact
        feature_impacts = sorted(feature_impacts, key=lambda x: x["abs_shap"], reverse=True)
        top_3 = feature_impacts[:3]

        # Generate natural language explanation strings
        explanations = []
        for item in top_3:
            feat_clean = (
                item["feature"]
                .replace("cat__", "")
                .replace("num__", "")
                .replace("_", " ")
                .title()
            )
            shap_val = item["shap_value"]
            direction = "increases" if shap_val > 0 else "decreases"
            impact_pct = abs(shap_val) * 100
            explanation = f"**{feat_clean}** {direction} churn probability by ~{impact_pct:.1f}%."
            explanations.append(explanation)

        return {
            "churn_probability": round(prob, 4),
            "risk_level": risk_level,
            "prediction": prediction,
            "top_factors": top_3,
            "shap_explanations": explanations,
            "raw_features": X_trans,
        }


if __name__ == "__main__":
    # Quick sanity test
    test_customer = {
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 140.70,
    }

    try:
        predictor = ChurnPredictor()
        result = predictor.predict(test_customer)
        print("\nTest Customer Churn Prediction:")
        print(f"Probability: {result['churn_probability'] * 100:.1f}%")
        print(f"Risk Tier: {result['risk_level']}")
        print("Top Driving Factors:")
        for exp in result["shap_explanations"]:
            print(f" - {exp}")
    except Exception as e:
        print(f"Sanity test note (Run pipeline first if model missing): {e}")
