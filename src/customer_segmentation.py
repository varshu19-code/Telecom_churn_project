"""
src/customer_segmentation.py

Enterprise-grade Customer Segmentation Module.
Combines XGBoost churn probabilities with business rules (Tenure, Charges, Contract)
to group the customer base into actionable marketing cohorts.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# CONFIGURATION & LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Ensure output directories exist
SEGMENTS_DIR = os.path.join("data", "processed", "segments")
REPORTS_DIR = os.path.join("reports", "figures")
os.makedirs(SEGMENTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# =============================================================================
# SEGMENTATION FUNCTIONS
# =============================================================================

def load_data_and_model():
    """Loads the preprocessed dataset and the production machine learning model."""
    try:
        logger.info("Loading preprocessed data and production model...")
        data_path = os.path.join("data", "processed", "cleaned_telecom_churn.csv")
        model_path = os.path.join("models", "production_model.pkl")
        
        # Load dataset and set customer_id as index if it exists in columns
        df = pd.read_csv(data_path)
        if 'customer_id' in df.columns:
            df.set_index('customer_id', inplace=True)
            
        model = joblib.load(model_path)
        
        logger.info("Assets loaded successfully.")
        return df, model
    except Exception as e:
        logger.error(f"Failed to load assets: {e}")
        sys.exit(1)


def generate_churn_probabilities(df: pd.DataFrame, model) -> pd.DataFrame:
    """Uses the production model to score the entire customer base."""
    logger.info("Scoring customer base to generate churn probabilities...")
    
    # Isolate features (drop target if it exists in this dataset)
    X = df.drop(columns=['churn']) if 'churn' in df.columns else df.copy()
    
    # Ensure datatypes match the model's expectations (float)
    X = X.astype(float)
    
    # Extract probability of Class 1 (Churn)
    probabilities = model.predict_proba(X)[:, 1]
    df['churn_probability'] = probabilities
    
    logger.info("Churn probabilities appended to dataset.")
    return df


def apply_business_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies logic based on Tenure, Charges, Contract, and ML Probability 
    to assign customers to specific segments.
    """
    logger.info("Applying business segmentation rules...")
    
    # Define conditions based on project EDA and ML thresholds
    # Note: Using .get() for contract types to safely handle one-hot encoded columns
    
    conditions = [
        # 1. At Risk: High probability of churn (> 60%)
        (df['churn_probability'] >= 0.60),
        
        # 2. Loyal Customers: Low churn probability (< 20%) AND High Tenure (> 24 months)
        (df['churn_probability'] < 0.20) & (df['tenure'] >= 24),
        
        # 3. Dormant/Low-Value: Low probability, long tenure, but basic/cheap plans (< $30/mo)
        (df['churn_probability'] < 0.50) & (df['tenure'] > 12) & (df['monthly_charges'] < 30.0)
    ]
    
    choices = [
        'At Risk (Flight Risk)',
        'Loyal (VIP)',
        'Dormant (Basic Tier)'
    ]
    
    # Apply rules, defaulting to 'Standard' if no conditions are met
    df['customer_segment'] = np.select(conditions, choices, default='Standard (Needs Nurturing)')
    
    segment_counts = df['customer_segment'].value_counts().to_dict()
    logger.info(f"Segmentation complete. Distribution: {segment_counts}")
    
    return df


def generate_segmentation_visualizations(df: pd.DataFrame):
    """Generates business-facing plots of the new customer segments."""
    logger.info("Generating segment visualizations...")
    sns.set_theme(style="whitegrid", palette="muted")
    
    # 1. Segment Distribution (Count Plot)
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, y='customer_segment', order=df['customer_segment'].value_counts().index, palette='Set2')
    plt.title("Customer Segment Distribution", pad=15)
    plt.xlabel("Number of Customers")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "segment_distribution.png"), dpi=300)
    plt.close()
    
    # 2. Churn Probability Boxplot by Segment
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='churn_probability', y='customer_segment', palette='Set2')
    plt.title("Churn Probability Spread by Customer Segment", pad=15)
    plt.xlabel("ML Churn Probability")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "segment_probability_spread.png"), dpi=300)
    plt.close()
    
    # 3. Tenure vs Monthly Charges colored by Segment
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='tenure', y='monthly_charges', hue='customer_segment', alpha=0.6, palette='Set2')
    plt.title("Segment Landscape: Tenure vs. Monthly Charges", pad=15)
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Monthly Charges ($)")
    plt.legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "segment_landscape_scatter.png"), dpi=300)
    plt.close()
    
    logger.info("Visualizations saved to reports/figures/ directory.")


def export_segments_to_csv(df: pd.DataFrame):
    """Splits the dataframe by segment and exports them to individual CSV files."""
    logger.info(f"Exporting targeted CSV files to {SEGMENTS_DIR}...")
    
    # Export the master file with segments and probabilities attached
    master_path = os.path.join(SEGMENTS_DIR, "master_segmented_customers.csv")
    df.to_csv(master_path)
    
    # Export individual lists for targeted campaigns
    segments = df['customer_segment'].unique()
    
    for segment in segments:
        # Create a safe filename (e.g., "At Risk (Flight Risk)" -> "at_risk_flight_risk.csv")
        safe_name = segment.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".csv"
        file_path = os.path.join(SEGMENTS_DIR, safe_name)
        
        segment_df = df[df['customer_segment'] == segment]
        
        # Sort by churn probability (highest risk at top for 'At Risk', lowest risk at top for 'Loyal')
        ascending_sort = False if "At Risk" in segment else True
        segment_df = segment_df.sort_values(by='churn_probability', ascending=ascending_sort)
        
        segment_df.to_csv(file_path)
        logger.info(f"Exported {len(segment_df)} records to {safe_name}")


def run_segmentation_pipeline():
    """Main orchestrator for the segmentation module."""
    logger.info("--- Starting Customer Segmentation Pipeline ---")
    
    df, model = load_data_and_model()
    df = generate_churn_probabilities(df, model)
    df = apply_business_rules(df)
    
    generate_segmentation_visualizations(df)
    export_segments_to_csv(df)
    
    logger.info("--- Customer Segmentation Pipeline Finished Successfully ---")

if __name__ == "__main__":
    run_segmentation_pipeline()