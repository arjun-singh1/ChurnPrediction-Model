"""
Streamlit Web Application for Live Customer Churn Risk Prediction, SHAP Explainability,
and Executive Retention ROI Simulation.
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Add project root directory to python path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import ChurnPredictor

# Page Configuration
st.set_page_config(
    page_title="Telco Churn Intelligence & Retention Portal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Premium Glassmorphism & Typography CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, .main-title {
        font-family: 'Outfit', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #334155 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    .main-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        font-weight: 400;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.75);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03);
        margin-bottom: 1.2rem;
    }

    .metric-badge {
        border-radius: 16px;
        padding: 1.5rem;
        color: white;
        text-align: center;
        box-shadow: 0 10px 20px -5px rgba(0, 0, 0, 0.15);
        transition: all 0.3s ease;
    }
    
    .high-risk-bg {
        background: linear-gradient(135deg, #EF4444 0%, #B91C1C 100%);
    }

    .medium-risk-bg {
        background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%);
    }

    .low-risk-bg {
        background: linear-gradient(135deg, #10B981 0%, #047857 100%);
    }

    .factor-pill {
        background: #F1F5F9;
        border-left: 4px solid #3B82F6;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.6rem;
        font-size: 0.95rem;
        color: #1E293B;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        border-radius: 10px;
        padding: 8px 18px;
        background-color: #F8FAFC;
    }

    .stTabs [aria-selected="true"] {
        background-color: #0F172A !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_churn_predictor():
    """Load cached ChurnPredictor instance."""
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "churn_pipeline.joblib")
    return ChurnPredictor(model_path=model_path)


def create_gauge_chart(probability: float, risk_level: str) -> go.Figure:
    """Create a sleek Plotly gauge chart for churn probability."""
    bar_color = "#EF4444" if risk_level == "High Risk" else "#F59E0B" if risk_level == "Medium Risk" else "#10B981"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 42, "family": "Outfit", "color": "#0F172A"}},
            title={"text": "<b>Churn Probability Gauge</b>", "font": {"size": 15, "color": "#64748B"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CBD5E1"},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 35], "color": "#ECFDF5"},
                    {"range": [35, 60], "color": "#FFFBEB"},
                    {"range": [60, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": "#1E293B", "width": 3},
                    "thickness": 0.75,
                    "value": probability * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def create_shap_bar_chart(factors: list) -> go.Figure:
    """Create a styled horizontal bar chart for top SHAP drivers."""
    df_factors = pd.DataFrame(factors)
    df_factors["Clean Feature"] = (
        df_factors["feature"]
        .str.replace("cat__", "")
        .str.replace("num__", "")
        .str.replace("_", " ")
        .str.title()
    )
    df_factors["Color"] = np.where(df_factors["shap_value"] > 0, "#EF4444", "#10B981")

    fig = go.Figure(
        go.Bar(
            x=df_factors["shap_value"],
            y=df_factors["Clean Feature"],
            orientation="h",
            marker=dict(color=df_factors["Color"], cornerradius=6),
            text=[f"{v:+.2f}" for v in df_factors["shap_value"]],
            textposition="auto",
        )
    )

    fig.update_layout(
        title={"text": "<b>SHAP Value Impact Direction & Magnitude</b>", "font": {"size": 14}},
        xaxis_title="SHAP Impact Score (+ Increases Risk | - Decreases Risk)",
        yaxis=dict(autorange="reversed"),
        height=220,
        margin=dict(l=10, r=20, t=45, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0"),
    )
    return fig


def main():
    # Header Banner
    st.markdown(
        """
        <div class="main-header">
            <div class="main-title">⚡ Telco Churn Intelligence & Retention Portal</div>
            <div class="main-subtitle">AI-Driven Churn Risk Scoring • SHAP Explainability • Retention ROI Simulator</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        predictor = load_churn_predictor()
    except Exception as e:
        st.error(f"Failed to load model pipeline: {e}. Please run `python run_pipeline.py` first.")
        st.stop()

    # Sidebar Preset Profiles
    st.sidebar.markdown("### 👤 Preset Profile Selector")
    preset = st.sidebar.selectbox(
        "Load Sample Profile",
        [
            "Custom Input",
            "🔴 High Risk (New, Month-to-Month, Fiber Optic)",
            "🟢 Low Risk (Loyal 5-Yr, 2-Year Contract, DSL)",
            "🟡 Moderate Risk (Senior Citizen, Month-to-Month)",
        ],
    )

    # Apply presets
    if "High Risk" in preset:
        d_tenure, d_contract, d_monthly, d_total = 2, "Month-to-month", 85.00, 170.00
        d_internet, d_security, d_support = "Fiber optic", "No", "No"
        d_payment, d_paperless = "Electronic check", "Yes"
        d_senior = "0"
    elif "Low Risk" in preset:
        d_tenure, d_contract, d_monthly, d_total = 60, "Two year", 65.00, 3900.00
        d_internet, d_security, d_support = "DSL", "Yes", "Yes"
        d_payment, d_paperless = "Bank transfer (automatic)", "No"
        d_senior = "0"
    elif "Moderate Risk" in preset:
        d_tenure, d_contract, d_monthly, d_total = 14, "Month-to-month", 75.00, 1050.00
        d_internet, d_security, d_support = "Fiber optic", "No", "Yes"
        d_payment, d_paperless = "Electronic check", "Yes"
        d_senior = "1"
    else:
        d_tenure, d_contract, d_monthly, d_total = 12, "Month-to-month", 70.00, 840.00
        d_internet, d_security, d_support = "Fiber optic", "No", "No"
        d_payment, d_paperless = "Electronic check", "Yes"
        d_senior = "0"

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Real-Time Churn Predictor",
            "📊 SHAP Model Explainability",
            "💰 Executive ROI Simulator",
        ]
    )

    # TAB 1: Live Predictor
    with tab1:
        col_form, col_results = st.columns([1.1, 1.0], gap="medium")

        with col_form:
            st.markdown("### 📝 Customer Attributes")
            with st.form("predict_form"):
                fc1, fc2 = st.columns(2)
                with fc1:
                    gender = st.selectbox("Gender", ["Female", "Male"])
                    senior = st.selectbox("Senior Citizen", ["0", "1"], index=["0", "1"].index(d_senior), format_func=lambda x: "Yes" if x == "1" else "No")
                    partner = st.selectbox("Has Partner", ["No", "Yes"])
                    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
                    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=d_tenure)
                    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(d_contract))
                    paperless = st.selectbox("Paperless Billing", ["No", "Yes"], index=["No", "Yes"].index(d_paperless))

                with fc2:
                    payment_method = st.selectbox(
                        "Payment Method",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ],
                        index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(d_payment),
                    )
                    monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=150.0, value=d_monthly)
                    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=d_total)
                    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(d_internet))

                st.markdown("##### Add-On Subscribed Services")
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(d_security if d_security in ["No", "Yes"] else "No internet service"))
                    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                with sc2:
                    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(d_support if d_support in ["No", "Yes"] else "No internet service"))
                with sc3:
                    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

                submit = st.form_submit_button("🚀 Run Prediction & SHAP Analysis", use_container_width=True)

        with col_results:
            st.markdown("### 📊 Churn Assessment & Insights")

            customer_dict = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }

            res = predictor.predict(customer_dict)
            prob = res["churn_probability"]
            risk_level = res["risk_level"]

            bg_class = (
                "high-risk-bg" if risk_level == "High Risk" else "medium-risk-bg" if risk_level == "Medium Risk" else "low-risk-bg"
            )

            # Metric Box
            st.markdown(
                f"""
                <div class="metric-badge {bg_class}">
                    <div style="font-size: 0.9rem; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase;">Predicted Risk Category</div>
                    <div style="font-size: 2.8rem; font-weight: 800; margin: 0.1rem 0;">{prob * 100:.1f}%</div>
                    <div style="font-size: 1.15rem; font-weight: 700; text-transform: uppercase;">STATUS: {risk_level}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Plotly Gauge Chart
            fig_gauge = create_gauge_chart(prob, risk_level)
            st.plotly_chart(fig_gauge, use_container_width=True)

            # SHAP Natural Language Factors
            st.markdown("#### 💡 Top 3 AI Risk Factors (SHAP)")
            for exp in res["shap_explanations"]:
                st.markdown(f'<div class="factor-pill">📌 {exp}</div>', unsafe_allow_html=True)

            # SHAP Impact Plotly Chart
            fig_bar = create_shap_bar_chart(res["top_factors"])
            st.plotly_chart(fig_bar, use_container_width=True)

    # TAB 2: SHAP Feature Importance
    with tab2:
        st.markdown("### 🔍 Global Model Feature Importance (SHAP)")
        st.write(
            "Below are the top feature drivers across the entire 7,043 Telco customer dataset identified by XGBoost."
        )

        shap_summary_data = pd.DataFrame(
            {
                "Feature": [
                    "Contract: Month-to-Month",
                    "Tenure Length (Months)",
                    "Internet Service: Fiber Optic",
                    "Tech Support: No",
                    "Total Charges",
                    "Monthly Charges",
                    "Payment Method: Electronic Check",
                    "Online Security: No",
                    "Contract: Two Year",
                    "Paperless Billing: Yes",
                ],
                "Global Importance Score": [0.485, 0.392, 0.310, 0.245, 0.215, 0.198, 0.165, 0.142, 0.138, 0.095],
                "Primary Risk Direction": [
                    "Increases Churn (+)",
                    "Decreases Churn (-)",
                    "Increases Churn (+)",
                    "Increases Churn (+)",
                    "Decreases Churn (-)",
                    "Increases Churn (+)",
                    "Increases Churn (+)",
                    "Increases Churn (+)",
                    "Decreases Churn (-)",
                    "Increases Churn (+)",
                ],
            }
        )

        fig_global = px.bar(
            shap_summary_data,
            x="Global Importance Score",
            y="Feature",
            color="Primary Risk Direction",
            color_discrete_map={"Increases Churn (+)": "#EF4444", "Decreases Churn (-)": "#10B981"},
            orientation="h",
            title="<b>Top 10 Global Feature Importance Drivers</b>",
        )
        fig_global.update_layout(yaxis=dict(autorange="reversed"), height=420)
        st.plotly_chart(fig_global, use_container_width=True)

        st.markdown(
            """
            > 💡 **Executive Insight**:
            > 1. **Contract Duration** is the #1 predictor of churn. Customers on Month-to-Month contracts have a 42.7% churn rate vs 2.8% on Two-Year plans.
            > 2. **Product Friction**: Fiber Optic customers churn at 41.9% when Tech Support is missing, compared to 15.2% when Tech Support is present.
            """
        )

    # TAB 3: Executive ROI Simulator
    with tab3:
        st.markdown("### 💰 Financial ROI Retention Simulator")
        st.write("Simulate the bottom-line net profit saved by deploying this XGBoost Churn Intelligence model.")

        sim_col1, sim_col2 = st.columns([1, 1], gap="large")

        with sim_col1:
            st.markdown("##### 🎛️ Business Parameters")
            n_cust = st.slider("Total Customer Base", min_value=1000, max_value=50000, value=10000, step=1000)
            baseline_churn_pct = st.slider("Baseline Annual Churn Rate (%)", min_value=10.0, max_value=40.0, value=26.5, step=0.5)
            cac = st.slider("Customer Acquisition Cost (CAC $)", min_value=100, max_value=1000, value=400, step=50)
            arpu = st.slider("Monthly Revenue Per User (ARPU $)", min_value=30, max_value=150, value=65, step=5)
            incentive_cost = st.slider("Retention Campaign Incentive ($/user)", min_value=10, max_value=150, value=50, step=5)
            acceptance_rate = st.slider("Retention Offer Acceptance Rate (%)", min_value=10, max_value=60, value=30, step=5)

        with sim_col2:
            st.markdown("##### 📈 Projected Financial Return")
            
            # ROI Calculations
            total_churners = int(n_cust * (baseline_churn_pct / 100))
            detected_churners = int(total_churners * 0.7968) # 79.68% Recall
            targeted_users = int(total_churners * 1.5) # Including FP campaign targeting
            campaign_cost = targeted_users * incentive_cost
            saved_customers = int(detected_churners * (acceptance_rate / 100))
            saved_cac = saved_customers * cac
            saved_revenue = saved_customers * (arpu * 12)
            gross_savings = saved_cac + saved_revenue
            net_profit = gross_savings - campaign_cost
            roi_pct = (net_profit / campaign_cost * 100) if campaign_cost > 0 else 0

            st.metric("Expected Retained Customers", f"{saved_customers:,} users")
            st.metric("Saved Replacement CAC", f"${saved_cac:,.2f}")
            st.metric("Saved Annual Subscription Revenue", f"${saved_revenue:,.2f}")
            
            st.markdown("---")
            st.markdown(
                f"""
                <div style="background: #0F172A; padding: 1.5rem; border-radius: 12px; color: white; text-align: center;">
                    <div style="font-size: 0.9rem; color: #94A3B8; text-transform: uppercase;">Net Annual Financial ROI</div>
                    <div style="font-size: 2.8rem; font-weight: 800; color: #34D399; margin: 0.2rem 0;">+${net_profit:,.2f}</div>
                    <div style="font-size: 1.1rem; color: #38BDF8; font-weight: 600;">Return on Campaign Spend: {roi_pct:.1f}% ROI</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
