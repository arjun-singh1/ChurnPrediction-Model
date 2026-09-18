"""
End-to-End Customer Churn Pipeline Execution CLI.

Performs dataset loading, preprocessing, feature engineering, baseline & tree model training,
model evaluation, best-model serialization, and sample SHAP inference verification.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import load_raw_data
from src.preprocessing import preprocess_data, clean_data, create_features
from src.train import train_all_models, evaluate_models, save_pipeline
from src.predict import ChurnPredictor


def main():
    print("=" * 70)
    print("      TELCO CUSTOMER CHURN PREDICTION - END-TO-END PIPELINE     ")
    print("=" * 70)

    # Step 1: Load Raw Data
    print("\n[STEP 1/6] Loading raw dataset...")
    df_raw = load_raw_data()
    print(f"Loaded raw dataset with {len(df_raw)} records and {len(df_raw.columns)} features.")

    # Step 2: Clean & Feature Engineering
    print("\n[STEP 2/6] Executing data cleaning and feature engineering...")
    df_clean = clean_data(df_raw)
    df_feat = create_features(df_clean)
    
    # Save processed dataframe to data/processed
    processed_path = os.path.join("data", "processed", "telco_churn_processed.csv")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df_feat.to_csv(processed_path, index=False)
    print(f"Processed dataset cached at: {processed_path}")

    # Step 3: Preprocessing & Vectorization
    print("\n[STEP 3/6] Preprocessing feature matrix & encoding target...")
    X, y, preprocessor, feature_names = preprocess_data(df_raw, is_train=True)
    print(f"Preprocessed Feature Matrix shape: {X.shape}, Target shape: {y.shape}")

    # Train / Test Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # Step 4: Model Training & Evaluation
    print("\n[STEP 4/6] Training Logistic Regression, Random Forest, & XGBoost models...")
    trained_models = train_all_models(X_train, y_train, random_state=42)

    print("\n[STEP 5/6] Evaluating models across Precision, Recall, F1, & ROC-AUC...")
    metrics_df = evaluate_models(trained_models, X_test, y_test)
    print("\n" + "=" * 60)
    print("                     MODEL BENCHMARK RESULTS                    ")
    print("=" * 60)
    print(metrics_df.to_string(index=False))
    print("=" * 60)

    # Select Best Model based on ROC-AUC score
    best_model_name = metrics_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nWinning Model Selected: {best_model_name} (ROC-AUC: {metrics_df.iloc[0]['ROC-AUC']:.4f})")

    # Save Winning Model Artifact
    model_output_path = os.path.join("models", "churn_pipeline.joblib")
    save_pipeline(
        best_model=best_model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        model_name=best_model_name,
        output_path=model_output_path,
    )

    # Step 6: Verify Live Inference & SHAP Explainability
    print("\n[STEP 6/6] Verifying live inference & SHAP explainability service...")
    predictor = ChurnPredictor(model_path=model_output_path)

    sample_high_risk = {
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

    sample_low_risk = {
        "gender": "Male",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 65,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 85.00,
        "TotalCharges": 5525.00,
    }

    res_high = predictor.predict(sample_high_risk)
    res_low = predictor.predict(sample_low_risk)

    print("\nSample 1 (High Risk Profile Verification):")
    print(f"  Churn Probability: {res_high['churn_probability'] * 100:.1f}% | Risk Tier: {res_high['risk_level']}")
    for exp in res_high["shap_explanations"]:
        print(f"   • {exp}")

    print("\nSample 2 (Low Risk Profile Verification):")
    print(f"  Churn Probability: {res_low['churn_probability'] * 100:.1f}% | Risk Tier: {res_low['risk_level']}")
    for exp in res_low["shap_explanations"]:
        print(f"   • {exp}")

    print("\n" + "=" * 70)
    print("      SUCCESS: PIPELINE COMPLETED END-TO-END REPRODUCIBLY!       ")
    print("=" * 70)


if __name__ == "__main__":
    main()
