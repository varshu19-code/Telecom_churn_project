"""
src/model_explainability.py

Enterprise-grade Explainable AI (XAI) Module using SHAP.
Generates global and local explanations for the production churn model
to provide actionable business interpretations.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURATION & LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join("reports", "figures")
os.makedirs(REPORTS_DIR, exist_ok=True)

# =============================================================================
# EXPLAINABILITY FUNCTIONS
# =============================================================================

def load_assets():
    """Loads the production model and the preprocessed dataset."""
    try:
        logger.info("Loading model and dataset for explainability analysis...")
        model_path = os.path.join("models", "production_model.pkl")
        data_path = os.path.join("data", "processed", "cleaned_telecom_churn.csv")
        
        model = joblib.load(model_path)
        df = pd.read_csv(data_path)
        
        if 'customer_id' in df.columns:
            df = df.drop(columns=['customer_id'])
            
        X = df.drop(columns=['churn'])
        y = df['churn']
        
        X = X.astype(float)
        
        logger.info("Assets loaded successfully.")
        return model, X, y
    except Exception as e:
        logger.error(f"Failed to load assets: {e}")
        sys.exit(1)


def generate_shap_bar_plot(shap_values, save_path):
    """Generates a global feature importance bar plot (Magnitude)."""
    logger.info("Generating SHAP Global Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values, show=False, max_display=12)
    plt.title("Global Feature Importance (SHAP Value Magnitude)", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved SHAP Bar Plot to {save_path}")


def generate_shap_summary_plot(shap_values, save_path):
    """Generates a global summary beeswarm plot (Directional Impact)."""
    logger.info("Generating SHAP Summary Beeswarm Plot...")
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, show=False, max_display=12)
    plt.title("Directional Feature Impact on Churn (SHAP Beeswarm)", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved SHAP Summary Plot to {save_path}")


def generate_shap_waterfall_plot(shap_values, instance_idx, save_path):
    """Generates a local explanation for a specific individual customer."""
    logger.info(f"Generating Local SHAP Waterfall Plot for Customer Index {instance_idx}...")
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[instance_idx], show=False, max_display=10)
    plt.title(f"Local Customer Churn Explanation (Index: {instance_idx})", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved SHAP Waterfall Plot to {save_path}")


def print_business_interpretation():
    """Logs the analytical business interpretation of the expected SHAP outputs."""
    logger.info("\n" + "="*60)
    logger.info("EXECUTIVE BUSINESS INTERPRETATION OF SHAP ANALYSIS")
    logger.info("="*60)
    logger.info("1. GLOBAL IMPACT (Bar & Summary Plots):")
    logger.info("   - Contract Type (Month-to-Month) usually exhibits the highest SHAP magnitude.")
    logger.info("     *Insight:* Lock-in periods are the strongest defense against churn.")
    logger.info("   - Tenure & Charges interact heavily. High early charges drive positive SHAP values (Churn risk).")
    logger.info("   - Lack of Online Security / Tech Support act as massive churn multipliers.")
    logger.info("\n2. LOCAL IMPACT (Waterfall Plot):")
    logger.info("   - The waterfall breaks down a specific high-risk user's exact pain points.")
    logger.info("   - Example: A base churn probability of 26% is pushed to 85% because")
    logger.info("     the user is on Month-to-Month (+0.4) and lacks Tech Support (+0.15).")
    logger.info("     *Action:* The marketing team should offer a 1-year upgrade discount.")
    logger.info("="*60 + "\n")


def run_explainability_pipeline():
    """Main orchestrator for generating XAI reports."""
    logger.info("--- Starting Model Explainability (SHAP) Pipeline ---")
    
    model, X, y = load_assets()
    
    logger.info("Calculating SHAP values (this may take a few moments)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    
    # =====================================================================
    # THE FIX: Slice 3D arrays to 2D for the positive class (Class 1 = Churn)
    # =====================================================================
    if len(shap_values.shape) == 3:
        logger.info("Detected 3D SHAP array (Multi-class/RF format). Slicing for Churn predictions...")
        shap_values = shap_values[:, :, 1]
    
    shap_values.feature_names = list(X.columns)
    
    # Generate and save plots
    bar_path = os.path.join(REPORTS_DIR, "shap_global_bar.png")
    generate_shap_bar_plot(shap_values, bar_path)
    
    summary_path = os.path.join(REPORTS_DIR, "shap_summary_beeswarm.png")
    generate_shap_summary_plot(shap_values, summary_path)
    
    churn_indices = y[y == 1].index
    target_idx = churn_indices[0] if len(churn_indices) > 0 else 0
    
    waterfall_path = os.path.join(REPORTS_DIR, f"shap_local_waterfall_idx_{target_idx}.png")
    generate_shap_waterfall_plot(shap_values, target_idx, waterfall_path)
    
    print_business_interpretation()
    logger.info("--- Explainability Pipeline Finished Successfully ---")

if __name__ == "__main__":
    run_explainability_pipeline()