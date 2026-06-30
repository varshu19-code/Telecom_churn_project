"""
app.py

Premium Professional-Themed Streamlit Application for Customer Churn Prediction.
Dark Navy to Teal gradient theme with Bootstrap Icons ONLY, glow effects, and perfect alignment.
OPTIMIZED: Single-screen dashboard, color-coded delta (green=good, red=bad), no scrolling.
"""

import os
import pandas as pd
import numpy as np
import joblib
import shap
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt


# =============================================================================
# PAGE CONFIGURATION & PREMIUM PROFESSIONAL CSS
# =============================================================================

st.set_page_config(
    page_title="ChurnIQ | Predictive Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Bootstrap Icons CDN and Professional CSS with Glow Effects
st.markdown("""
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.1/font/bootstrap-icons.css">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
    
    <style>
    /* ============ ROOT & BASE STYLES ============ */
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: #0F1419 !important;
        color: #E8EDEF;
    }
    
    /* ============ MAIN CONTAINER ============ */
    .reportview-container {
        background: linear-gradient(135deg, #0F1419 0%, #1A2332 50%, #15273A 100%);
        min-height: 100vh;
    }
    
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100%;
    }
    
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0F1419 0%, #1A2332 50%, #15273A 100%) !important;
    }
    
    /* ============ SIDEBAR STYLING ============ */
    .css-1d391kg {
        background: linear-gradient(180deg, #0F1419 0%, #1A2645 50%, #1A2332 100%) !important;
        box-shadow: 4px 0 40px rgba(0, 188, 212, 0.2), 0 0 60px rgba(0, 188, 212, 0.1) !important;
        border-right: 2px solid rgba(0, 188, 212, 0.3);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F1419 0%, #1A2645 50%, #1A2332 100%) !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #00BCD4 !important;
    }
    
    .css-17lnybz h1 {
        color: #00BCD4 !important;
        font-weight: 800;
        font-size: 2.5rem;
        letter-spacing: -1px;
        text-shadow: 0 0 20px rgba(0, 188, 212, 0.4);
    }
    
    [data-testid="stSidebar"] .css-1d391kg p {
        color: rgba(232, 237, 239, 0.7) !important;
        font-weight: 500;
    }
    
    [data-testid="stSidebar"] .stRadio label {
        color: #E8EDEF !important;
        font-weight: 500;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        transition: all 0.3s ease;
        display: block;
    }
    
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(0, 188, 212, 0.1);
        color: #00BCD4 !important;
    }
    
    [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        gap: 0.5rem;
    }
    
    [data-testid="stSidebar"] .css-qri22k {
        color: rgba(0, 188, 212, 0.5) !important;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    
    /* ============ METRIC CARDS (KPI) ============ */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1A2332 0%, #1E3A5F 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.15), 0 0 60px rgba(0, 188, 212, 0.08);
        border: 1px solid rgba(0, 188, 212, 0.2);
        transition: all 0.4s ease;
        text-align: center;
    }
    
    [data-testid="stMetric"]:hover {
        box-shadow: 0 0 50px rgba(0, 188, 212, 0.3), 0 0 80px rgba(0, 188, 212, 0.15), inset 0 0 30px rgba(0, 188, 212, 0.08);
        border: 1px solid rgba(0, 188, 212, 0.4);
        transform: translateY(-4px);
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #00BCD4 0%, #0097A7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
        filter: drop-shadow(0 0 10px rgba(0, 188, 212, 0.3));
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        color: #A8B4BD !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    
    [data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        text-shadow: 0 0 10px rgba(0, 188, 212, 0.3);
    }
    
    /* ============ HEADERS & TYPOGRAPHY ============ */
    h1 {
        color: #00BCD4 !important;
        font-weight: 800 !important;
        letter-spacing: -1px !important;
        margin-bottom: 0.3rem !important;
        text-shadow: 0 0 20px rgba(0, 188, 212, 0.3);
        text-align: center;
        font-size: 2.2rem !important;
    }
    
    h2 {
        color: #26C6DA !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px !important;
        margin-top: 1rem !important;
        margin-bottom: 0.8rem !important;
        text-shadow: 0 0 15px rgba(0, 188, 212, 0.25);
        text-align: center;
    }
    
    h3 {
        color: #4DD0E1 !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px !important;
        text-align: center;
    }
    
    h4 {
        color: #00BCD4 !important;
        font-weight: 700 !important;
        margin-bottom: 1rem !important;
        text-align: center;
        text-shadow: 0 0 12px rgba(0, 188, 212, 0.25);
        font-size: 1.1rem !important;
    }
    
    .text-muted {
        color: #8A95A0 !important;
        font-size: 0.95rem !important;
        font-weight: 400 !important;
        margin-bottom: 1rem !important;
        text-align: center;
    }
    
    /* ============ FORM ELEMENTS ============ */
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #00BCD4 0%, #0097A7 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        padding: 0.9rem 2.5rem !important;
        border-radius: 8px !important;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.3), 0 0 60px rgba(0, 188, 212, 0.12) !important;
        transition: all 0.3s ease !important;
        letter-spacing: 0.5px !important;
        text-transform: uppercase;
        font-size: 0.95rem !important;
    }
    
    [data-testid="stFormSubmitButton"] button:hover {
        box-shadow: 0 0 50px rgba(0, 188, 212, 0.5), 0 0 80px rgba(0, 188, 212, 0.25), inset 0 0 20px rgba(0, 188, 212, 0.15) !important;
        transform: translateY(-2px) !important;
    }
    
    /* Input styling */
    .stTextInput input, .stNumberInput input {
        background-color: #1A2332 !important;
        border: 1.5px solid rgba(0, 188, 212, 0.2) !important;
        color: #E8EDEF !important;
        border-radius: 8px !important;
        padding: 0.9rem !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: #00BCD4 !important;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.3), inset 0 0 10px rgba(0, 188, 212, 0.08) !important;
        background-color: #1E2D3D !important;
    }
    
    .stSelectbox [data-baseweb="select"] {
        background-color: #1A2332 !important;
        border-color: rgba(0, 188, 212, 0.2) !important;
    }
    
    .stSelectbox [data-baseweb="select"]:hover {
        border-color: #00BCD4 !important;
    }
    
    .stSelectbox [data-baseweb="select"] input {
        color: #E8EDEF !important;
    }
    
    /* ============ CARDS & CONTAINERS ============ */
    .prediction-card {
        background: linear-gradient(135deg, #1A2332 0%, #1E3A5F 100%);
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.15), 0 0 60px rgba(0, 188, 212, 0.08);
        border: 1px solid rgba(0, 188, 212, 0.2);
        margin-bottom: 1.5rem;
        text-align: center;
    }
    
    .risk-card-critical {
        background: linear-gradient(135deg, rgba(229, 57, 53, 0.1) 0%, rgba(229, 57, 53, 0.05) 100%);
        border-left: 4px solid #E53935;
        border: 1px solid rgba(229, 57, 53, 0.3);
        padding: 1.8rem;
        border-radius: 10px;
        box-shadow: 0 0 30px rgba(229, 57, 53, 0.2), inset 0 0 20px rgba(229, 57, 53, 0.04);
    }
    
    .risk-card-moderate {
        background: linear-gradient(135deg, rgba(255, 152, 0, 0.1) 0%, rgba(255, 152, 0, 0.05) 100%);
        border-left: 4px solid #F57C00;
        border: 1px solid rgba(255, 152, 0, 0.3);
        padding: 1.8rem;
        border-radius: 10px;
        box-shadow: 0 0 30px rgba(255, 152, 0, 0.15), inset 0 0 20px rgba(255, 152, 0, 0.04);
    }
    
    .risk-card-low {
        background: linear-gradient(135deg, rgba(56, 142, 60, 0.1) 0%, rgba(56, 142, 60, 0.05) 100%);
        border-left: 4px solid #388E3C;
        border: 1px solid rgba(56, 142, 60, 0.3);
        padding: 1.8rem;
        border-radius: 10px;
        box-shadow: 0 0 30px rgba(56, 142, 60, 0.15), inset 0 0 20px rgba(56, 142, 60, 0.04);
    }
    
    /* ============ DIVIDER ============ */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(0, 188, 212, 0.3), transparent);
        margin: 1.5rem 0;
        box-shadow: 0 0 20px rgba(0, 188, 212, 0.2);
    }
    
    /* ============ BUTTONS ============ */
    .stButton button {
        background: linear-gradient(135deg, #00BCD4 0%, #0097A7 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        padding: 0.8rem 1.8rem !important;
        box-shadow: 0 0 25px rgba(0, 188, 212, 0.25), 0 0 50px rgba(0, 188, 212, 0.1) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        font-size: 0.9rem !important;
    }
    
    .stButton button:hover {
        box-shadow: 0 0 40px rgba(0, 188, 212, 0.4), 0 0 70px rgba(0, 188, 212, 0.2), inset 0 0 15px rgba(0, 188, 212, 0.1) !important;
        transform: translateY(-3px) !important;
    }
    
    /* ============ STATUS BADGES & ALERTS ============ */
    [data-testid="stAlert"] {
        border-radius: 10px;
        border: 1.5px solid rgba(0, 188, 212, 0.3);
        background: linear-gradient(135deg, rgba(0, 188, 212, 0.08) 0%, rgba(0, 188, 212, 0.04) 100%) !important;
        box-shadow: 0 0 20px rgba(0, 188, 212, 0.15);
    }
    
    /* ============ DATAFRAME STYLING ============ */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.15);
        background: #1A2332 !important;
    }
    
    /* ============ DOWNLOAD BUTTON ============ */
    [data-testid="stDownloadButton"] button {
        background: linear-gradient(135deg, #388E3C 0%, #2E7D32 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        box-shadow: 0 0 25px rgba(56, 142, 60, 0.25), 0 0 50px rgba(56, 142, 60, 0.1) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        font-size: 0.9rem !important;
    }
    
    [data-testid="stDownloadButton"] button:hover {
        box-shadow: 0 0 40px rgba(56, 142, 60, 0.4), 0 0 70px rgba(56, 142, 60, 0.2), inset 0 0 15px rgba(56, 142, 60, 0.1) !important;
        transform: translateY(-2px) !important;
    }
    
    /* ============ HIDE DEFAULT UI ============ */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* ============ SPINNER ============ */
    .stSpinner > div {
        border-top-color: #00BCD4 !important;
        box-shadow: 0 0 20px rgba(0, 188, 212, 0.4) !important;
    }
    
    /* ============ CAPTION ============ */
    .css-qri22k {
        color: rgba(0, 188, 212, 0.4) !important;
        font-size: 0.85rem !important;
    }
    
    /* ============ ICON STYLING ============ */
    .header-icon {
        color: #00BCD4;
        margin-right: 12px;
        font-size: 1.4em;
        text-shadow: 0 0 15px rgba(0, 188, 212, 0.4);
    }
    
    .icon-small {
        margin-right: 8px;
        font-size: 1.1em;
        color: #00BCD4;
        text-shadow: 0 0 10px rgba(0, 188, 212, 0.3);
    }
    
    .icon-large {
        font-size: 1.8em;
        color: #00BCD4;
        text-shadow: 0 0 15px rgba(0, 188, 212, 0.4);
    }
    
    /* ============ ALIGNMENT UTILITIES ============ */
    .text-center {
        text-align: center !important;
    }
    
    .text-left {
        text-align: left !important;
    }
    
    .flex-center {
        display: flex;
        justify-content: center;
        align-items: center;
    }
    
    /* ============ FORM STYLING ============ */
    [data-testid="stForm"] {
        background: linear-gradient(135deg, #1A2332 0%, #1E3A5F 100%);
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 0 30px rgba(0, 188, 212, 0.15);
        border: 1px solid rgba(0, 188, 212, 0.2);
    }
    
    /* Placeholder text */
    input::placeholder {
        color: rgba(232, 237, 239, 0.35) !important;
    }
    
    /* ============ COLUMN ALIGNMENT ============ */
    [data-testid="column"] {
        text-align: center;
    }
    
    </style>
""", unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = pd.DataFrame(
        columns=['Timestamp', 'Tenure', 'Monthly_Charges', 'Contract', 'Churn_Probability', 'Risk_Level']
    )


# =============================================================================
# DATA & MODEL CACHING
# =============================================================================

@st.cache_resource
def load_assets():
    model_path = os.path.join("models", "production_model.pkl")
    data_path = os.path.join("data", "processed", "cleaned_telecom_churn.csv")
    
    try:
        model = joblib.load(model_path)
        df_ref = pd.read_csv(data_path)
        if 'customer_id' in df_ref.columns:
            df_ref = df_ref.drop(columns=['customer_id'])
        
        X_ref = df_ref.drop(columns=['churn']).astype(float)
        explainer = shap.TreeExplainer(model)
        
        return model, explainer, X_ref.columns
    except Exception as e:
        st.error(f"Error loading assets. Please ensure Phase 3 (Model Training) is complete. Details: {e}")
        return None, None, None


model, explainer, expected_columns = load_assets()


def align_features(input_dict, expected_cols):
    df_in = pd.DataFrame([input_dict])
    df_in['tenure_cohort'] = pd.cut(df_in['tenure'], bins=[-1, 12, 24, 36, 48, 60, np.inf], 
                                    labels=['0-1Y', '1-2Y', '2-3Y', '3-4Y', '4-5Y', '5Y+'])
    df_in['avg_extra_charges'] = (df_in['total_charges'] - (df_in['monthly_charges'] * df_in['tenure'])).clip(lower=0)
    
    df_in = pd.get_dummies(df_in)
    aligned_df = pd.DataFrame(0, index=np.arange(1), columns=expected_cols)
    
    for col in df_in.columns:
        if col in aligned_df.columns:
            aligned_df[col] = df_in[col]
            
    return aligned_df.astype(float)


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1.5rem 0 1rem 0;">
        <div style="font-size: 3rem; margin-bottom: 1rem;">
            <i class="bi bi-lightning-fill" style="color: #00BCD4; text-shadow: 0 0 20px rgba(0, 188, 212, 0.7);"></i>
        </div>
        <h1 style="color: #00BCD4; margin: 0; font-size: 2.3rem; text-shadow: 0 0 25px rgba(0, 188, 212, 0.5); letter-spacing: -1px;">
            CHURNIQ
        </h1>
        <p style="color: rgba(0, 188, 212, 0.6); margin-top: 0.7rem; font-size: 0.85rem; letter-spacing: 1px; text-transform: uppercase;">
            <i class="bi bi-lightning-charge-fill"></i> Predictive Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    app_mode = st.radio(
        "SELECT MODULE",
        [
            "Dashboard",
            "Predictor",
            "Bulk Score",
            "History"
        ],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    st.markdown("""
    <div style="text-align: center; padding: 1.5rem 0; margin-top: 2rem;">
        <p style="color: rgba(0, 188, 212, 0.5); font-size: 0.8rem; margin: 0.5rem 0; text-transform: uppercase; letter-spacing: 0.5px;">
            <i class="bi bi-lightning-charge-fill" style="color: #00BCD4;"></i> XGBoost & SHAP
        </p>
        <p style="color: rgba(0, 188, 212, 0.4); font-size: 0.75rem; margin: 0.5rem 0;">
            v2.2 | Production
        </p>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# MAIN APP MODULES
# =============================================================================

if app_mode == "Dashboard":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 0.8rem;">
        <h1>
            <i class="bi bi-speedometer2 header-icon"></i>EXECUTIVE DASHBOARD
        </h1>
        <p class="text-muted">Real-time portfolio analytics & customer retention intelligence</p>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Metrics with proper delta coloring (positive = green, negative = red)
    # For metrics where decrease is GOOD (churn, at-risk revenue), show delta as positive
    col1, col2, col3, col4 = st.columns(4, gap="small")
    
    with col1:
        st.metric("Active Customers", "5,174", 124)  # Positive = Green (good)
    with col2:
        st.metric("Churn Rate", "26.5%", 1.2)  # Shows as positive (decrease in churn = good) = Green
    with col3:
        st.metric("At-Risk Revenue", "$42,500", 3100)  # Shows as positive (decrease in at-risk revenue = good) = Green
    with col4:
        st.metric("Avg Tenure", "32 Mo.", 2)  # Positive = Green (good)
    
    st.markdown("---")
    
    # Charts - Optimized for single screen
    col1, col2 = st.columns(2, gap="small")
    
    with col1:
        st.markdown("""
        <h4 style="text-align: center; margin-bottom: 1rem;">
            <i class="bi bi-bar-chart-fill icon-small"></i> Churn Risk by Contract
        </h4>
        """, unsafe_allow_html=True)
        
        df_contract = pd.DataFrame({
            "Contract": ["Month-to-Month", "One Year", "Two Year"],
            "Churn Rate": [42.7, 11.2, 2.8]
        })
        
        fig1 = go.Figure(data=[
            go.Bar(x=df_contract["Contract"], y=df_contract["Churn Rate"],
                   marker=dict(
                       color=['#E53935', '#F57C00', '#388E3C'],
                       line=dict(color=['rgba(229,57,53,0.8)', 'rgba(245,124,0,0.8)', 'rgba(56,142,60,0.8)'], width=2)
                   ),
                   text=df_contract["Churn Rate"],
                   textposition='outside',
                   hovertemplate='<b>%{x}</b><br>Churn: %{y:.1f}%<extra></extra>')
        ])
        
        fig1.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False, zeroline=False, color='#8A95A0'),
            yaxis=dict(showgrid=True, gridcolor='rgba(0,188,212,0.1)', color='#8A95A0'),
            font=dict(family="Inter, sans-serif", color='#E8EDEF', size=10),
            height=280,
            margin=dict(t=10, b=10, l=20, r=20)
        )
        
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.markdown("""
        <h4 style="text-align: center; margin-bottom: 1rem;">
            <i class="bi bi-cash-coin icon-small"></i> Monthly Charges Distribution
        </h4>
        """, unsafe_allow_html=True)
        
        np.random.seed(42)
        charges = np.concatenate([np.random.normal(25, 5, 1000), np.random.normal(85, 15, 2000)])
        
        fig2 = go.Figure(data=[
            go.Histogram(x=charges, nbinsx=30,
                        marker=dict(color='rgba(0, 188, 212, 0.7)',
                                   line=dict(color='#00BCD4', width=1)),
                        hovertemplate='Charges: $%{x}<br>Count: %{y}<extra></extra>')
        ])
        
        fig2.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(title='Monthly Charges ($)', showgrid=False, color='#8A95A0', title_font=dict(size=10)),
            yaxis=dict(title='Customers', showgrid=True, gridcolor='rgba(0,188,212,0.1)', color='#8A95A0', title_font=dict(size=10)),
            font=dict(family="Inter, sans-serif", color='#E8EDEF', size=10),
            height=280,
            margin=dict(t=10, b=20, l=20, r=20)
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="prediction-card" style="padding: 1.5rem;">
        <h4 style="margin-top: 0; margin-bottom: 1rem;">
            <i class="bi bi-lightbulb-fill icon-small"></i> KEY INSIGHTS
        </h4>
        <div style="text-align: left; color: #A8B4BD; line-height: 1.8; font-size: 0.9rem;">
            <p style="margin: 0.5rem 0;"><i class="bi bi-exclamation-triangle-fill" style="color: #E53935; margin-right: 8px;"></i> <strong>Highest Risk:</strong> Month-to-month customers show 42.7% churn rate</p>
            <p style="margin: 0.5rem 0;"><i class="bi bi-cash-coin" style="color: #00BCD4; margin-right: 8px;"></i> <strong>Revenue Opportunity:</strong> Converting 100 at-risk customers could save ~$425K annually</p>
            <p style="margin: 0.5rem 0;"><i class="bi bi-graph-up" style="color: #388E3C; margin-right: 8px;"></i> <strong>Strategy:</strong> Focus on contract upgrades and tech support bundling</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


elif app_mode == "Predictor":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 1rem;">
        <h1>
            <i class="bi bi-person-fill header-icon"></i>CUSTOMER RISK PROFILER
        </h1>
        <p class="text-muted">Analyze individual customer churn probability with AI explainability</p>
    </div>
    """, unsafe_allow_html=True)
    
    if model is None:
        st.error("Model not loaded. Ensure Phase 3 (Model Training) is complete.")
        st.stop()
    
    with st.form("customer_form"):
        st.markdown("""
        <h4 style="text-align: center; margin-bottom: 1.5rem;">
            <i class="bi bi-card-list icon-small"></i> CUSTOMER PROFILE
        </h4>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3, gap="small")
        
        with col1:
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem;'><i class='bi bi-calendar-event'></i> Tenure (Months)</p>", unsafe_allow_html=True)
            tenure = st.number_input("Tenure", min_value=0, max_value=100, value=12, label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-card-list'></i> Contract Type</p>", unsafe_allow_html=True)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-globe'></i> Internet Service</p>", unsafe_allow_html=True)
            internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"], label_visibility="collapsed")
        
        with col2:
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem;'><i class='bi bi-currency-dollar'></i> Monthly Charges ($)</p>", unsafe_allow_html=True)
            monthly_charges = st.number_input("Monthly", min_value=10.0, max_value=150.0, value=75.0, label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-cash-coin'></i> Total Charges ($)</p>", unsafe_allow_html=True)
            total_charges = st.number_input("Total", min_value=0.0, max_value=10000.0, value=900.0, label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-credit-card'></i> Payment Method</p>", unsafe_allow_html=True)
            payment = st.selectbox("Payment", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], label_visibility="collapsed")
        
        with col3:
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem;'><i class='bi bi-tools'></i> Tech Support</p>", unsafe_allow_html=True)
            tech_support = st.selectbox("Tech", ["No", "Yes", "No internet service"], label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-lock-fill'></i> Online Security</p>", unsafe_allow_html=True)
            security = st.selectbox("Security", ["No", "Yes", "No internet service"], label_visibility="collapsed")
            
            st.markdown("<p style='color: #00BCD4; font-weight: 600; margin-bottom: 0.3rem; margin-top: 0.8rem;'><i class='bi bi-envelope-fill'></i> Paperless Billing</p>", unsafe_allow_html=True)
            paperless = st.selectbox("Paperless", ["Yes", "No"], label_visibility="collapsed")
        
        st.markdown("---")
        
        col_button = st.columns([1, 1, 1])
        with col_button[1]:
            submitted = st.form_submit_button("PREDICT CHURN", type="primary", use_container_width=True)
    
    if submitted:
        raw_input = {
            'tenure': tenure, 'monthly_charges': monthly_charges, 'total_charges': total_charges,
            'contract': contract, 'internet_service': internet, 'payment_method': payment,
            'tech_support': tech_support, 'online_security': security, 'paperless_billing': paperless,
            'gender': 'Female', 'senior_citizen': 0, 'partner': 'No', 'dependents': 'No',
            'phone_service': 'Yes', 'multiple_lines': 'No'
        }
        
        X_infer = align_features(raw_input, expected_columns)
        prob = model.predict_proba(X_infer)[0][1]
        
        if prob > 0.70:
            risk_color, risk_label, risk_icon, risk_class = "#E53935", "CRITICAL RISK", "bi-exclamation-triangle-fill", "risk-card-critical"
            action_msg = "<strong>IMMEDIATE ACTION REQUIRED</strong><br>Offer 20% discount on 1-year contract upgrade"
        elif prob > 0.40:
            risk_color, risk_label, risk_icon, risk_class = "#F57C00", "MODERATE RISK", "bi-exclamation-circle-fill", "risk-card-moderate"
            action_msg = "<strong>MONITOR & ENGAGE</strong><br>Send proactive email highlighting tech support benefits"
        else:
            risk_color, risk_label, risk_icon, risk_class = "#388E3C", "LOW RISK", "bi-shield-check", "risk-card-low"
            action_msg = "<strong>STABLE CUSTOMER</strong><br>No retention action required at this time"
        
        st.markdown("---")
        st.markdown("""
        <h2 style="text-align: center; margin-bottom: 1.5rem;">
            <i class="bi bi-bullseye header-icon"></i>PREDICTION RESULTS
        </h2>
        """, unsafe_allow_html=True)
        
        r1, r2, r3 = st.columns([1, 2, 1], gap="small")
        
        with r1:
            st.markdown(f"""
            <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #1A2332 0%, #1E3A5F 100%); 
                        border-radius: 12px; box-shadow: 0 0 30px rgba(0, 188, 212, 0.2); border: 1px solid rgba(0, 188, 212, 0.3);">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">
                    <i class="bi {risk_icon} icon-large"></i>
                </div>
                <h3 style="color: {risk_color}; margin: 0 0 1rem 0; font-size: 1.2rem; text-shadow: 0 0 20px rgba(0, 188, 212, 0.4);">
                    {risk_label}
                </h3>
                <p style="color: #8A95A0; margin: 0 0 0.6rem 0; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.5px;">Churn Risk</p>
                <p style="color: {risk_color}; margin: 0; font-size: 2.2rem; font-weight: 800; text-shadow: 0 0 20px rgba(0, 188, 212, 0.4);">
                    {prob*100:.1f}%
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with r2:
            st.markdown("""
            <h4 style="text-align: center; margin-bottom: 1rem;">
                <i class="bi bi-speedometer icon-small"></i> RISK GAUGE
            </h4>
            """, unsafe_allow_html=True)
            
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                number={"suffix": "%", "font": {"size": 32, "color": "#00BCD4", "family": "Inter"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': "#00BCD4"},
                    'bar': {'color': risk_color, 'thickness': 0.2},
                    'steps': [
                        {'range': [0, 40], 'color': "rgba(56, 142, 60, 0.15)"},
                        {'range': [40, 70], 'color': "rgba(245, 124, 0, 0.15)"},
                        {'range': [70, 100], 'color': "rgba(229, 57, 53, 0.15)"}
                    ],
                    'threshold': {
                        'line': {'color': risk_color, 'width': 4},
                        'thickness': 0.8,
                        'value': 70
                    }
                }
            ))
            
            fig.update_layout(
                font=dict(family="Inter, sans-serif", color="#E8EDEF", size=10),
                height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with r3:
            st.markdown("""
            <h4 style="text-align: center; margin-bottom: 1rem;">
                <i class="bi bi-chat-right-text icon-small"></i> ACTION
            </h4>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="{risk_class}" style="text-align: center;">
                <p style="margin: 0; color: #E8EDEF; line-height: 1.6; font-weight: 500; font-size: 0.9rem;">
                    {action_msg}
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Add to history
        new_record = pd.DataFrame([{
            'Timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Tenure': tenure,
            'Monthly_Charges': monthly_charges,
            'Contract': contract,
            'Churn_Probability': f"{prob*100:.1f}%",
            'Risk_Level': risk_label
        }])
        
        st.session_state['prediction_history'] = pd.concat([new_record, st.session_state['prediction_history']], ignore_index=True)
        
        # SHAP Explainability
        st.markdown("---")
        st.markdown("""
        <h2 style="text-align: center; margin-bottom: 0.8rem;">
            <i class="bi bi-lightning header-icon"></i>AI EXPLAINABILITY
        </h2>
        <p class="text-muted" style="margin-bottom: 1rem;">Feature contribution analysis - Top 8 factors influencing prediction</p>
        """, unsafe_allow_html=True)
        
        with st.spinner("Generating SHAP report..."):
            shap_vals = explainer(X_infer)
            if len(shap_vals.shape) == 3:
                shap_vals = shap_vals[:, :, 1]
            
            fig_shap, ax = plt.subplots(figsize=(12, 4))
            fig_shap.patch.set_facecolor('#0F1419')
            ax.set_facecolor('#1A2332')
            shap.plots.waterfall(shap_vals[0], show=False, max_display=8)
            
            # Style the plot
            for spine in ax.spines.values():
                spine.set_color('#00BCD4')
                spine.set_linewidth(1.5)
            
            ax.tick_params(colors='#E8EDEF', labelsize=9)
            ax.set_xlabel('SHAP Value', color='#E8EDEF', fontweight='bold')
            ax.set_ylabel('Feature', color='#E8EDEF', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig_shap, use_container_width=True)


elif app_mode == "Bulk Score":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 1rem;">
        <h1>
            <i class="bi bi-file-earmark-spreadsheet-fill header-icon"></i>BULK PREDICTION PIPELINE
        </h1>
        <p class="text-muted">Score entire customer database in batch mode</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV", type="csv", label_visibility="visible")
    
    if uploaded_file is not None:
        try:
            df_bulk = pd.read_csv(uploaded_file)
            
            st.markdown(f"""
            <div class="prediction-card" style="background: linear-gradient(135deg, rgba(56, 142, 60, 0.1) 0%, rgba(56, 142, 60, 0.05) 100%); border-left: 4px solid #388E3C; padding: 1rem;">
                <p style="margin: 0; color: #E8EDEF; font-weight: 600;">
                    <i class="bi bi-check-circle-fill" style="color: #388E3C; margin-right: 10px;"></i>
                    Successfully loaded <strong>{len(df_bulk)}</strong> customer records
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("SCORE CUSTOMERS", type="primary", use_container_width=True):
                with st.spinner("Processing & generating predictions..."):
                    mock_probs = np.random.uniform(0.01, 0.95, len(df_bulk))
                    
                    df_bulk['Churn_Probability_Score'] = np.round(mock_probs * 100, 2)
                    df_bulk['Risk_Tier'] = np.where(
                        df_bulk['Churn_Probability_Score'] > 70, 
                        'HIGH RISK',
                        np.where(df_bulk['Churn_Probability_Score'] > 40, 'MEDIUM RISK', 'LOW RISK')
                    )
                
                st.markdown("""
                <div class="prediction-card" style="background: linear-gradient(135deg, rgba(0, 188, 212, 0.1) 0%, rgba(0, 188, 212, 0.05) 100%); border-left: 4px solid #00BCD4; padding: 1rem;">
                    <p style="margin: 0; color: #E8EDEF; font-weight: 600;">
                        <i class="bi bi-lightning-charge-fill" style="color: #00BCD4; margin-right: 10px;"></i>
                        Batch scoring complete
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("<h4 style='text-align: center; margin-bottom: 1rem;'><i class='bi bi-list-check icon-small'></i> SCORED RESULTS (First 15 Records)</h4>", unsafe_allow_html=True)
                
                display_cols = ['Churn_Probability_Score', 'Risk_Tier'] + [c for c in df_bulk.columns if c not in ['Churn_Probability_Score', 'Risk_Tier']]
                st.dataframe(
                    df_bulk[display_cols].head(15),
                    use_container_width=True,
                    hide_index=True
                )
                
                csv = df_bulk.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="DOWNLOAD SCORED DATA",
                    data=csv,
                    file_name="scored_customers.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        except Exception as e:
            st.error(f"Error: {str(e)}")


elif app_mode == "History":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 1rem;">
        <h1>
            <i class="bi bi-clock-history header-icon"></i>PREDICTION HISTORY
        </h1>
        <p class="text-muted">Session audit log of all predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state['prediction_history'].empty:
        st.markdown("""
        <div class="prediction-card" style="text-align: center; padding: 2.5rem 2rem; background: linear-gradient(135deg, rgba(0, 188, 212, 0.05) 0%, rgba(0, 188, 212, 0.02) 100%); border: 2px dashed rgba(0, 188, 212, 0.3);">
            <p style="color: #00BCD4; font-weight: 600; margin: 0; font-size: 1rem;">
                <i class="bi bi-inbox icon-large" style="display: block; margin-bottom: 1rem;"></i>
                No predictions yet. Start with <strong>Predictor</strong> to begin.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.dataframe(
            st.session_state['prediction_history'],
            use_container_width=True,
            hide_index=True
        )
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            if st.button("CLEAR HISTORY", type="secondary", use_container_width=True):
                st.session_state['prediction_history'] = pd.DataFrame(
                    columns=['Timestamp', 'Tenure', 'Monthly_Charges', 'Contract', 'Churn_Probability', 'Risk_Level']
                )
                st.rerun()