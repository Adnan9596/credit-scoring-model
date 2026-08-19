"""
Credit Scoring Prediction System - Streamlit Web Application

This interactive web application provides an enterprise-grade creditworthiness
assessment tool powered by the trained machine learning pipeline.
"""

import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Import custom feature engineering logic
from src.preprocessing import engineer_features

# Page Configuration
st.set_page_config(
    page_title="Credit Scoring Prediction System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .card-approved {
        background-color: #ECFDF5;
        border-left: 6px solid #10B981;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .card-rejected {
        background-color: #FEF2F2;
        border-left: 6px solid #EF4444;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #6B7280;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #111827;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_trained_pipeline():
    """Loads the serialized Scikit-learn Joblib pipeline."""
    model_path = os.path.join('models', 'credit_scoring_model.joblib')
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}. Please run training first.")
        st.stop()
    return joblib.load(model_path)


def main():
    # Header Section
    st.markdown('<div class="main-header">💳 Credit Scoring Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Machine Learning based financial risk assessment platform designed to predict individual applicant creditworthiness using historical loan performance data.</div>',
        unsafe_allow_html=True
    )
    
    # Load Machine Learning Model
    pipeline = load_trained_pipeline()
    
    # Sidebar Navigation & Model Info
    st.sidebar.title("ℹ️ Project Info")
    st.sidebar.info("""
    **Model Architecture**: Tuned Random Forest Classifier  
    **Evaluation Metrics**:  
    - Accuracy: 83.7%  
    - F1 Score: 88.1%  
    - ROC-AUC: 86.1%  
    - Precision: 89.2%  
    """)
    st.sidebar.markdown("---")
    st.sidebar.write("⚡ *Powered by Scikit-Learn & Streamlit*")
    
    # Main Form Layout
    col_input, col_output = st.columns([1.1, 0.9], gap="large")
    
    with col_input:
        st.subheader("📋 Applicant Financial Profile")
        with st.form(key="credit_application_form"):
            st.markdown("##### 👤 Personal & Demographics")
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
            with c2:
                married = st.selectbox("Marital Status", ["Yes", "No"], help="Select Yes if married")
            with c3:
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
                
            c4, c5 = st.columns(2)
            with c4:
                education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
            with c5:
                self_employed = st.selectbox("Self Employed", ["No", "Yes"])
                
            st.markdown("##### 💵 Financial & Loan Details")
            f1, f2 = st.columns(2)
            with f1:
                applicant_income = st.number_input(
                    "Applicant Monthly Income ($)",
                    min_value=0,
                    value=5000,
                    step=500,
                    help="Primary applicant monthly income"
                )
            with f2:
                coapplicant_income = st.number_input(
                    "Co-Applicant Monthly Income ($)",
                    min_value=0,
                    value=1500,
                    step=500,
                    help="Secondary co-applicant monthly income"
                )
                
            f3, f4 = st.columns(2)
            with f3:
                loan_amount = st.number_input(
                    "Loan Amount Requested ($ in Thousands)",
                    min_value=1,
                    value=150,
                    step=10,
                    help="Enter 150 for $150,000"
                )
            with f4:
                loan_term = st.selectbox(
                    "Loan Term (Months)",
                    [360, 180, 240, 120, 480, 84, 60, 36, 12],
                    index=0,
                    help="360 months = 30 years"
                )
                
            st.markdown("##### 📜 Credit Record & Property")
            p1, p2 = st.columns(2)
            with p1:
                credit_history_label = st.selectbox(
                    "Credit History Status",
                    ["Good Credit Record (All debts paid)", "Poor Credit Record (Past defaults/delinquencies)"]
                )
                credit_history = 1.0 if "Good" in credit_history_label else 0.0
            with p2:
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
                
            submit_button = st.form_submit_button(
                label="🔍 Predict Creditworthiness",
                use_container_width=True,
                type="primary"
            )
            
    with col_output:
        st.subheader("🎯 Assessment Results")
        
        if submit_button:
            # Input Validation
            if applicant_income + coapplicant_income <= 0:
                st.warning("⚠️ Total income (Applicant + Co-applicant) must be greater than 0.")
            else:
                # Prepare raw input dictionary matching dataset schema
                raw_input = {
                    'Gender': gender,
                    'Married': married,
                    'Dependents': dependents,
                    'Education': education,
                    'Self_Employed': self_employed,
                    'ApplicantIncome': applicant_income,
                    'CoapplicantIncome': coapplicant_income,
                    'LoanAmount': loan_amount,
                    'Loan_Amount_Term': loan_term,
                    'Credit_History': credit_history,
                    'Property_Area': property_area
                }
                
                df_input = pd.DataFrame([raw_input])
                
                # Apply pipeline feature engineering
                df_input_engineered = engineer_features(df_input)
                
                # Model Prediction
                prediction = pipeline.predict(df_input_engineered)[0]
                probabilities = pipeline.predict_proba(df_input_engineered)[0]
                prob_approved = probabilities[1] * 100
                prob_rejected = probabilities[0] * 100
                
                # Display Results
                if prediction == 1:
                    st.markdown(f"""
                    <div class="card-approved">
                        <h2 style="color: #065F46; margin: 0;">✅ Prediction: CREDITWORTHY</h2>
                        <h3 style="color: #047857; margin-top: 0.5rem;">Approval Probability: {prob_approved:.1f}%</h3>
                        <p style="color: #064E3B; margin-top: 0.8rem;">
                            <strong>Risk Assessment: LOW RISK</strong><br>
                            The applicant demonstrates satisfactory creditworthiness based on income stability, ratio profile, and positive credit history.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="card-rejected">
                        <h2 style="color: #991B1B; margin: 0;">❌ Prediction: NOT CREDITWORTHY</h2>
                        <h3 style="color: #B91C1C; margin-top: 0.5rem;">Rejection Risk: {prob_rejected:.1f}%</h3>
                        <p style="color: #7F1D1D; margin-top: 0.8rem;">
                            <strong>Risk Assessment: HIGH RISK</strong><br>
                            The application exhibits high default risk due to adverse credit history, insufficient disposable income balance, or elevated loan-to-income ratio.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.markdown("---")
                st.markdown("#### 📊 Financial Ratio Breakdown")
                
                total_income = df_input_engineered['Total_Income'].iloc[0]
                emi = df_input_engineered['EMI'].iloc[0]
                lti = df_input_engineered['Loan_to_Income_Ratio'].iloc[0]
                balance_inc = df_input_engineered['Balance_Income'].iloc[0]
                
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Total Monthly Income", f"${total_income:,.2f}")
                    st.metric("Estimated Monthly EMI", f"${emi:,.2f}")
                with m2:
                    st.metric("Loan-to-Income Ratio", f"{lti:.2f}%")
                    st.metric("Net Monthly Disposable Balance", f"${balance_inc:,.2f}")
                    
                st.markdown("#### 💡 Decision Factors")
                if credit_history == 1.0:
                    st.success("✔ **Positive Credit History**: Applicant has a clean record of past debt repayments.")
                else:
                    st.error("✖ **Adverse Credit History**: Past defaults heavily impact eligibility.")
                    
                if lti > 40:
                    st.warning("⚠️ **High Debt Ratio**: Loan amount requested is significantly high relative to total income.")
                else:
                    st.success("✔ **Healthy Debt Ratio**: Requested loan amount is well-proportioned to earnings.")
        else:
            st.info("👈 Enter applicant details in the left form and click **'Predict Creditworthiness'** to generate a risk evaluation.")


if __name__ == '__main__':
    main()
