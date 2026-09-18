# 📊 Telco Customer Churn Prediction & Retention Intelligence

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-red.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

An end-to-end Machine Learning and Explainable AI (XAI) system designed to identify high-risk telecom subscribers, understand key attrition drivers, and quantify the business impact of retention interventions.

---

## 💼 Business Problem & Financial Framing

In the telecommunications sector, **Customer Acquisition Cost (CAC)** typically ranges between **$300 and $500** per subscriber, whereas retaining an existing customer costs a fraction of that (**$30–$50**). 

Customer churn is not merely a classification problem—it represents a **direct, compound revenue drain**:
1. **Immediate Lost LTV**: Losing a subscriber paying $65/month results in an immediate **$780 annual revenue loss**.
2. **Replacement Cost**: Replacing that churned customer requires an upfront $400 CAC expenditure.

Traditional churn prevention fails because models either:
- Focus solely on overall **Accuracy** (misleading on imbalanced datasets), missing the majority of churners.
- Act as black boxes, failing to inform market strategies on *why* a specific customer is leaving and *what intervention* will keep them.

**Goal**: Build a production-grade churn intelligence system that optimizes for **Recall & ROC-AUC**, provides **local SHAP explainability** for every customer risk score, and calculates explicit **ROI metrics for retention campaigns**.

---

## 📁 Repository Structure

```
├── data/
│   ├── raw/                  # IBM Telco Customer Churn dataset (cached/downloaded)
│   └── processed/            # Cleaned & feature-engineered dataset
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis & 5 key behavioral visualizations
│   ├── 02_feature_engineering.ipynb # Data cleaning, binning, & encodings
│   ├── 03_modeling.ipynb     # Model training, metric benchmark (LR, RF, XGBoost)
│   └── 04_explainability.ipynb # Global & Local SHAP Explainability analysis
├── src/
│   ├── __init__.py           # Package initialization
│   ├── data_loader.py        # Automated dataset download & local caching module
│   ├── preprocessing.py     # Data cleaning, feature creation, & ColumnTransformer
│   ├── train.py              # Cost-sensitive model training & metric evaluation
│   └── predict.py            # Live inference engine & SHAP explanation generator
├── app/
│   └── app.py                # Interactive Streamlit Web Application
├── models/
│   └── churn_pipeline.joblib # Serialized winning model + preprocessor pipeline
├── run_pipeline.py           # Single-command end-to-end execution CLI
├── requirements.txt          # Project python dependencies
├── .gitignore                # Data science & python gitignore rules
└── README.md                 # Project documentation & business ROI summary
```

---

## 📊 Dataset Overview

The dataset used is the standard **IBM Sample Telco Customer Churn dataset** containing **7,043 rows** and **21 columns**:
- **Demographics**: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account & Services**: `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Financial Metrics**: `MonthlyCharges`, `TotalCharges`
- **Target**: `Churn` ('Yes' = 1, 'No' = 0)

---

## ⚙️ Feature Engineering & Preprocessing

1. **Data Quality Fix**: Handled known whitespace anomaly (`' '`) in `TotalCharges` for new customers (`tenure == 0`), converting values to float and imputing missing instances with `MonthlyCharges * tenure`.
2. **Tenure Cohort Binning**: Segmented continuous tenure into 5 lifecycle cohorts (`0-12m`, `12-24m`, `24-48m`, `48-60m`, `60m+`).
3. **Service Subscription Index**: Engineered `num_services` representing total active subscribed add-ons (Security, Backup, Protection, Support, Streaming).
4. **Encoding & Scaling**: Implemented a scikit-learn `ColumnTransformer` applying `StandardScaler` to continuous numerical features and `OneHotEncoder(handle_unknown='ignore')` to categorical variables.

---

## 🤖 Model Benchmark & Results

Because customer churn is imbalanced (**26.5% churn rate** vs 73.5% retain), **Accuracy is misleading**:
> A naive model predicting "No Churn" for every customer achieves **73.5% Accuracy**, but **0% Recall**—letting 100% of churners leave undetected!

We train cost-sensitive models using `class_weight='balanced'` and `scale_pos_weight` to prioritize catching churners:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** ⭐ | **0.7551** | **0.5256** | **0.7968** | **0.6334** | **0.8446** |
| **Logistic Regression (Baseline)** | 0.7331 | 0.4983 | 0.7914 | 0.6116 | 0.8422 |
| **Random Forest Classifier** | 0.7601 | 0.5336 | 0.7647 | 0.6286 | 0.8387 |

*Winning Model*: **XGBoost Classifier** achieved the top **ROC-AUC (0.8446)** and **Recall (79.68%)**, successfully identifying ~80% of all at-risk customers.

---

## 🔍 Explainable AI (SHAP Insights)

Using SHAP (SHapley Additive exPlanations), we decode both global feature importance and individual customer predictions:

### Key Global Drivers
1. **Contract Type (Month-to-Month)**: The single strongest positive predictor of churn.
2. **Tenure Length**: Customers in their first 12 months exhibit the highest vulnerability.
3. **Fiber Optic Service without Tech Support**: Fiber optic subscribers without active tech support experience a 41.9% churn rate due to service complexity friction.

### Live Customer Prediction & Local Explanation Sample
```python
Sample Customer: Month-to-Month contract, 2 months tenure, Fiber Optic internet, No Tech Support.
Result:
  • Churn Probability: 82.3% (High Risk)
  • Top SHAP Driving Factor 1: Contract Month-To-Month increases churn probability by ~58.0%.
  • Top SHAP Driving Factor 2: Low Tenure increases churn probability by ~39.3%.
  • Top SHAP Driving Factor 3: Absence of Tech Support increases churn probability by ~22.0%.
```

---

## 📈 Estimated Business Impact & Financial ROI

Let's evaluate the business impact for a telecom operator managing **10,000 subscribers**:

### Baseline Assumptions:
- **Annual Customer Churn Rate**: 26.5% (~2,650 churning subscribers per year).
- **Customer Acquisition Cost (CAC)**: $400 per subscriber.
- **Average Revenue Per User (ARPU)**: $65/month ($780/year).
- **Retention Campaign Offer**: $50 contract incentive / free Tech Support offered to flagged high-risk customers.
- **Retention Campaign Acceptance Rate**: 30% success rate among targeted churners.

### Financial Math Calculation:
1. **Model Detection**: XGBoost's **79.68% Recall** catches **2,112 true churners** out of 2,650 total at-risk users.
2. **Targeted Campaign Cost**: Targeting ~4,020 flagged users (true positives + false positives) @ $50 each = **$201,000 campaign investment**.
3. **Retained Customers**: 30% of 2,112 caught churners accept the offer = **633 saved subscribers**.
4. **Saved Replacement CAC**: $633 \times \$400 = \mathbf{\$253,200}$.
5. **Saved Annual Subscription Revenue**: $633 \times \$780 = \mathbf{\$493,740}$.
6. **Total Gross Value**: $\$253,200 + \$493,740 = \mathbf{\$746,940}$.

$$\text{Net Bottom-Line Gain} = \text{Total Gross Value} - \text{Campaign Investment}$$
$$\text{Net Financial Gain} = \$746,940 - \$201,000 = \mathbf{+\$545,940 \text{ per year}}$$

> 💡 **ROI Result**: Implementing this churn intelligence pipeline yields **+$545,940 in net financial value per 10,000 subscribers annually**, generating a **271.6% Return on Investment** for retention marketing spend.

---

## 💻 Streamlit Web Application Interface

The interactive Streamlit portal (`app/app.py`) provides real-time churn scoring, risk status badges, interactive SHAP impact bar charts, and tailored retention recommendations.

```
+-------------------------------------------------------------------------------+
|  📊 Customer Churn Risk Intelligence Portal                                  |
+------------------------------------+------------------------------------------+
|  [ Customer Profile Inputs ]       |  [ Real-Time Churn Analysis ]            |
|  Tenure (Months): [ 2 ]            |  +------------------------------------+  |
|  Contract: [ Month-to-month v ]    |  |  Predicted Probability: 82.3%      |  |
|  Internet: [ Fiber optic     v ]   |  |  STATUS: HIGH RISK                |  |
|  Tech Support: [ No          v ]   |  +------------------------------------+  |
|  Monthly Charges: [ $70.35 ]       |                                          |
|                                    |  💡 Top 3 Driving Factors (SHAP)         |
|  [ 🚀 Predict Churn Risk ]         |   • Month-to-Month Contract (+58.0%)     |
|                                    |   • Low Tenure 2 Months (+39.3%)          |
|                                    |   • No Tech Support Subscribed (+22.0%)  |
+------------------------------------+------------------------------------------+
```

---

## 🛠️ Quick Start & Reproducibility

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
```

### 2. Run Single-Command End-to-End Pipeline
Executes data loading, feature engineering, model training, metric evaluation, artifact saving, and SHAP verification in one step:
```bash
python run_pipeline.py
```

### 3. Launch Streamlit Prediction App
```bash
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`.

---

## 📜 License & Author

- **Author**: Data Science Portfolio Project
- **Dataset Source**: IBM Telco Customer Churn Sample Dataset
- **License**: MIT License
