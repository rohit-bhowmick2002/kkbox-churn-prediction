"""
KKBox Churn Prediction - Streamlit Web Application
=================================================
Interactive web app for predicting customer churn probability.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import clean_age_outliers, handle_missing_values
from src.feature_engineering import (
    create_transaction_features, create_user_log_features,
    create_temporal_features, create_member_features
)

# Page configuration
st.set_page_config(
    page_title="KKBox Churn Predictor",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f8ff;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .churn-high {
        color: #e74c3c;
        font-weight: bold;
    }
    .churn-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .churn-low {
        color: #27ae60;
        font-weight: bold;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        border: none;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


def load_model():
    """Load the trained model and feature columns."""
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'lightgbm_best_model.pkl')
    features_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_columns.pkl')
    
    try:
        model = joblib.load(model_path)
        feature_cols = joblib.load(features_path)
        return model, feature_cols
    except FileNotFoundError:
        return None, None


def get_risk_level(probability):
    """Determine risk level based on probability."""
    if probability >= 0.5:
        return "HIGH", "churn-high"
    elif probability >= 0.25:
        return "MEDIUM", "churn-medium"
    else:
        return "LOW", "churn-low"


def main():
    # Header
    st.markdown('<p class="main-header">🎵 KKBox Churn Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict customer churn probability and get retention recommendations</p>', unsafe_allow_html=True)
    
    # Load model
    model, feature_cols = load_model()
    
    if model is None:
        st.warning("⚠️ Model not found. Please train the model first using the training notebook.")
        st.stop()
    
    # Create two columns for input and results
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Customer Information")
        
        # Member Information
        st.markdown("### Member Details")
        
        city = st.selectbox("City", options=list(range(1, 23)), index=0)
        age = st.number_input("Age", min_value=0, max_value=100, value=30)
        gender = st.selectbox("Gender", options=["Male", "Female", "Unknown"], index=0)
        registered_via = st.selectbox("Registration Method", 
                                      options=[1, 3, 4, 7, 9, 13, 16, 19, 22], 
                                      index=0)
        
        # Transaction Information
        st.markdown("### Transaction Details")
        
        num_transactions = st.number_input("Number of Transactions", min_value=1, max_value=100, value=5)
        total_revenue = st.number_input("Total Revenue ($)", min_value=0, max_value=10000, value=100)
        avg_transaction = st.number_input("Avg Transaction Amount ($)", min_value=0, max_value=1000, value=50)
        is_auto_renew = st.selectbox("Auto-Renew Status", options=["OFF", "ON"], index=0)
        num_cancellations = st.number_input("Number of Cancellations", min_value=0, max_value=20, value=0)
        
        # Activity Information
        st.markdown("### Activity Details")
        
        total_listening_hours = st.number_input("Total Listening Hours", min_value=0, max_value=10000, value=100)
        avg_daily_listening = st.number_input("Avg Daily Listening (minutes)", min_value=0, max_value=1440, value=60)
        num_unique_songs = st.number_input("Unique Songs Played", min_value=0, max_value=10000, value=500)
        days_since_last_activity = st.number_input("Days Since Last Activity", min_value=0, max_value=365, value=7)
        
        # Tenure Information
        st.markdown("### Tenure Information")
        
        tenure_days = st.number_input("Tenure (days since registration)", min_value=0, max_value=3650, value=180)
        
        # Predict button
        predict_button = st.button("🔮 Predict Churn Probability")
    
    with col2:
        st.subheader("📊 Prediction Results")
        
        if predict_button:
            # Create feature dictionary
            features = {
                'city': city,
                'bd': age,
                'gender_encoded': {"Male": 0, "Female": 1, "Unknown": 2}[gender],
                'registered_via': registered_via,
                'tenure_days': tenure_days,
                'tenure_months': tenure_days / 30,
                'num_transactions': num_transactions,
                'total_revenue': total_revenue,
                'avg_actual_amount': avg_transaction,
                'num_cancels': num_cancellations,
                'num_auto_renew': 1 if is_auto_renew == "ON" else 0,
                'is_auto_renew_flag': 1 if is_auto_renew == "ON" else 0,
                'total_listening_secs': total_listening_hours * 3600,
                'mean_listening_secs': avg_daily_listening * 60,
                'total_unique_songs': num_unique_songs,
                'days_since_last_activity': days_since_last_activity,
                'is_cancel_flag': 1 if num_cancellations > 0 else 0,
            }
            
            # Create DataFrame
            input_df = pd.DataFrame([features])
            
            # Ensure columns match training
            for col in feature_cols:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Reorder columns
            input_df = input_df[feature_cols]
            
            # Make prediction
            probability = model.predict_proba(input_df)[0][1]
            risk_level, risk_class = get_risk_level(probability)
            
            # Display results
            st.markdown("---")
            
            # Probability gauge
            st.markdown(f"""
            <div class="metric-card">
                <h3>Churn Probability</h3>
                <h1 style="font-size: 4rem; color: #1f77b4;">{probability:.1%}</h1>
                <p class="{risk_class}">Risk Level: {risk_level}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Key factors
            st.markdown("### 🔍 Key Factors")
            
            factors = []
            if is_auto_renew == "OFF":
                factors.append("❌ Auto-renew is disabled - high churn risk")
            if num_cancellations > 0:
                factors.append(f"⚠️ Previous cancellations: {num_cancellations}")
            if days_since_last_activity > 30:
                factors.append(f"⚠️ Inactive for {days_since_last_activity} days")
            if age < 25:
                factors.append("👤 Young customer (may be price-sensitive)")
            if tenure_days < 30:
                factors.append("🆕 New customer - needs engagement")
            if tenure_days > 365:
                factors.append("✅ Long-term customer - loyal")
            if is_auto_renew == "ON":
                factors.append("✅ Auto-renew enabled - lower churn risk")
            if num_transactions > 10:
                factors.append("✅ Active transactor")
            
            for factor in factors:
                st.markdown(f"- {factor}")
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommendations")
            
            if risk_level == "HIGH":
                st.error("🚨 **Immediate Action Required**")
                st.markdown("""
                - Send retention offer (discount or free month)
                - Personal outreach from customer success team
                - Investigate reason for dissatisfaction
                - Consider win-back campaign
                """)
            elif risk_level == "MEDIUM":
                st.warning("⚠️ **Monitor Closely**")
                st.markdown("""
                - Send engagement email with new content
                - Offer loyalty rewards
                - Encourage auto-renew enrollment
                - Monitor activity over next 2 weeks
                """)
            else:
                st.success("✅ **Low Risk - Maintain Engagement**")
                st.markdown("""
                - Continue regular engagement
                - Cross-sell premium features
                - Invite to referral program
                - Send appreciation message
                """)
            
            # Technical details (expandable)
            with st.expander("📋 Technical Details"):
                st.write(f"Model: LightGBM")
                st.write(f"Number of features: {len(feature_cols)}")
                st.write(f"Input features: {input_df.shape}")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        **KKBox Churn Predictor** helps identify customers at risk of churning.
        
        **How it works:**
        1. Enter customer details
        2. Click "Predict"
        3. View churn probability
        4. Take action!
        
        **Model Info:**
        - Type: LightGBM Classifier
        - Metric: ROC-AUC ≥ 0.85
        - Top Features: Auto-renew, Tenure, Revenue
        """)
        
        st.header("📊 Statistics")
        st.markdown("""
        - **Churn Rate:** ~6%
        - **Imbalance Ratio:** 16:1
        - **Accuracy Target:** ROC-AUC ≥ 0.85
        """)
        
        st.header("🔗 Links")
        st.markdown("""
        - [Kaggle Competition](https://www.kaggle.com/c/kkbox-churn-prediction-challenge)
        - [Project Repository](https://github.com/yourusername/kkbox-churn-prediction)
        """)


if __name__ == "__main__":
    main()
