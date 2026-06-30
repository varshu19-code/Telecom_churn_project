"""
src/data_preprocessing.py

Enterprise-grade Data Preprocessing Pipeline for Customer Churn Analysis.
Handles ingestion, cleaning, transformation, feature engineering, and saving of the dataset.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np

# =============================================================================
# CONFIGURATION & LOGGING SETUP
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# =============================================================================
# PREPROCESSING MODULES
# =============================================================================

def load_dataset(file_path: str) -> pd.DataFrame:
    """Loads the dataset from a given CSV file path."""
    try:
        logger.info(f"Attempting to load dataset from {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found at path: {file_path}")
        
        df = pd.read_csv(file_path)
        logger.info(f"Dataset loaded successfully. Shape: {df.shape}")
        return df
    
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        sys.exit(1)


def remove_duplicates(df: pd.DataFrame, subset_cols: list = None) -> pd.DataFrame:
    """Removes duplicate rows from the dataframe."""
    try:
        initial_shape = df.shape[0]
        df = df.drop_duplicates(subset=subset_cols)
        final_shape = df.shape[0]
        
        logger.info(f"Removed {initial_shape - final_shape} duplicate rows.")
        return df
    
    except Exception as e:
        logger.error(f"Error removing duplicates: {str(e)}")
        raise


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handles missing or incorrectly formatted values."""
    try:
        logger.info("Checking for missing values...")
        
        # Specific fix for Telco dataset: TotalCharges has blank spaces for new customers
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = df['TotalCharges'].replace([' ', ''], np.nan)
            missing_count = df['TotalCharges'].isna().sum()
            logger.info(f"Found {missing_count} missing values in TotalCharges. Imputing with 0.0.")
            df['TotalCharges'] = df['TotalCharges'].fillna(0.0)

        # Generic missing value imputation for other numerical/categorical columns
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns

        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        df[cat_cols] = df[cat_cols].fillna('Unknown')
        
        logger.info("Missing values handled successfully.")
        return df
    
    except Exception as e:
        logger.error(f"Error handling missing values: {str(e)}")
        raise


def convert_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Casts columns to their appropriate data types."""
    try:
        logger.info("Converting data types...")
        
        # Standardizing column names to lowercase snake_case
        df.columns = (df.columns
                      .str.replace('(?<=[a-z])(?=[A-Z])', '_', regex=True)
                      .str.lower())
        
        # Convert specific numeric columns if they are strings
        if 'total_charges' in df.columns:
            df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
            
        logger.info("Data types converted successfully.")
        return df
    
    except Exception as e:
        logger.error(f"Error converting data types: {str(e)}")
        raise


def detect_and_treat_outliers(df: pd.DataFrame, columns: list, multiplier: float = 1.5) -> pd.DataFrame:
    """
    Detects and clips outliers using the Interquartile Range (IQR) method.
    """
    try:
        logger.info(f"Treating outliers for columns: {columns}")
        
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - (multiplier * IQR)
                upper_bound = Q3 + (multiplier * IQR)
                
                # Count outliers
                outliers_count = df[(df[col] < lower_bound) | (df[col] > upper_bound)].shape[0]
                logger.info(f"Column '{col}': Capping {outliers_count} outliers.")
                
                # Clip values to bounds
                df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
                df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
                
        return df
    
    except Exception as e:
        logger.error(f"Error treating outliers: {str(e)}")
        raise


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers new features based on business logic."""
    try:
        logger.info("Engineering new features...")
        
        # 1. Tenure Cohorts
        if 'tenure' in df.columns:
            df['tenure_cohort'] = pd.cut(
                df['tenure'], 
                bins=[-1, 12, 24, 36, 48, 60, np.inf], 
                labels=['0-1Y', '1-2Y', '2-3Y', '3-4Y', '4-5Y', '5Y+']
            )
            
        # 2. Service Complexity Score
        service_cols = ['online_security', 'online_backup', 'device_protection', 
                        'tech_support', 'streaming_tv', 'streaming_movies']
        available_services = [col for col in service_cols if col in df.columns]
        
        if available_services:
            # Count how many services are 'Yes'
            df['service_complexity'] = df[available_services].apply(lambda x: (x == 'Yes').sum(), axis=1)

        # 3. Average Extra Charges (Hidden fees/overages)
        if all(c in df.columns for c in ['total_charges', 'monthly_charges', 'tenure']):
            df['avg_extra_charges'] = df['total_charges'] - (df['monthly_charges'] * df['tenure'])
            # Round and cap to 0 for slight negative variations due to prorated billing
            df['avg_extra_charges'] = df['avg_extra_charges'].clip(lower=0).round(2)
            
        logger.info("Feature engineering complete.")
        return df
    
    except Exception as e:
        logger.error(f"Error engineering features: {str(e)}")
        raise


def encode_categorical_variables(df: pd.DataFrame, target_col: str = 'churn') -> pd.DataFrame:
    """Encodes categorical variables for machine learning models."""
    try:
        logger.info("Encoding categorical variables...")
        
        # Drop ID columns before encoding
        if 'customer_id' in df.columns:
            df = df.set_index('customer_id')

        # Encode Target Variable (Binary)
        if target_col in df.columns:
            df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
            
        # Identify binary vs multi-class categorical columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        
        binary_cols = [col for col in cat_cols if df[col].nunique() == 2]
        multi_cols = [col for col in cat_cols if df[col].nunique() > 2]
        
        # Label encode binary variables
        for col in binary_cols:
            df[col] = pd.factorize(df[col])[0]
            
        # One-Hot Encode multi-class variables
        if multi_cols:
            df = pd.get_dummies(df, columns=multi_cols, drop_first=True)
            
        logger.info(f"Encoding complete. New dataset shape: {df.shape}")
        return df
    
    except Exception as e:
        logger.error(f"Error encoding variables: {str(e)}")
        raise


def save_dataset(df: pd.DataFrame, output_path: str) -> None:
    """Saves the cleaned and transformed dataset."""
    try:
        logger.info(f"Saving processed dataset to {output_path}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=True) # Keep index since it contains customer_id
        logger.info("Dataset saved successfully.")
        
    except Exception as e:
        logger.error(f"Error saving dataset: {str(e)}")
        raise

# =============================================================================
# PIPELINE ORCHESTRATION
# =============================================================================

def run_preprocessing_pipeline(input_path: str, output_path: str) -> None:
    """Main orchestrator for the preprocessing ETL."""
    logger.info("--- Starting Data Preprocessing Pipeline ---")
    
    df = load_dataset(input_path)
    df = remove_duplicates(df, subset_cols=['customerID']) if 'customerID' in df.columns else df
    df = convert_data_types(df)
    df = handle_missing_values(df)
    df = detect_and_treat_outliers(df, columns=['monthly_charges', 'total_charges'])
    df = engineer_features(df)
    df = encode_categorical_variables(df, target_col='churn')
    save_dataset(df, output_path)
    
    logger.info("--- Data Preprocessing Pipeline Finished Successfully ---")

if __name__ == "__main__":
    # Define standard paths based on the project architecture
    RAW_DATA_PATH = os.path.join("data", "raw", "dataset.csv")
    PROCESSED_DATA_PATH = os.path.join("data", "processed", "cleaned_telecom_churn.csv")
    
    run_preprocessing_pipeline(RAW_DATA_PATH, PROCESSED_DATA_PATH)