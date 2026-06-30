import os
import pandas as pd
from config import engine

def run_etl():
    """Extracts raw CSV, transforms data, and loads into PostgreSQL."""
    
    # 1. EXTRACT
    print("Extracting data from CSV...")
    # Update this filename if you kept the original Kaggle name (WA_Fn-UseC_-Telco-Customer-Churn.csv)
    file_path = os.path.join("data", "raw", "dataset.csv") 
    
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}. Please check the file name and location.")
        return

    # 2. TRANSFORM
    print("Transforming data (formatting columns and handling nulls)...")
    
    # Convert CamelCase headers to snake_case (e.g., SeniorCitizen -> senior_citizen)
    df.columns = (df.columns
                  .str.replace('(?<=[a-z])(?=[A-Z])', '_', regex=True)
                  .str.lower())
    
    # Manually fix specific column names to perfectly match our schema
    df.rename(columns={
        'customer_i_d': 'customer_id', 
        'tenure': 'tenure_months', 
        'churn': 'churn_label',
        'streaming_t_v': 'streaming_tv'
    }, inplace=True)

    # Handle the blank space issue in total_charges for new customers
    # Force spaces to NaN, convert to float, then fill NaNs with 0
    df['total_charges'] = pd.to_numeric(df['total_charges'].replace(' ', ''), errors='coerce').fillna(0)

    # Split the massive DataFrame into our three normalized database tables
    customers_df = df[['customer_id', 'gender', 'senior_citizen', 'partner', 'dependents']]
    
    services_df = df[['customer_id', 'phone_service', 'multiple_lines', 'internet_service', 
                      'online_security', 'online_backup', 'device_protection', 'tech_support', 
                      'streaming_tv', 'streaming_movies']]
    
    billing_df = df[['customer_id', 'contract', 'paperless_billing', 'payment_method', 
                     'monthly_charges', 'total_charges', 'tenure_months', 'churn_label']]

    # 3. LOAD
    print("Loading tables into PostgreSQL database...")
    try:
        # Push to DB. if_exists='replace' ensures you can safely re-run this script
        customers_df.to_sql('customers', con=engine, if_exists='replace', index=False)
        services_df.to_sql('services', con=engine, if_exists='replace', index=False)
        billing_df.to_sql('billing', con=engine, if_exists='replace', index=False)
        
        print("Success! ETL Pipeline complete. The database is now populated.")
        
    except Exception as e:
        print(f"Database load failed. Ensure your local PostgreSQL server is running. Error: {e}")

if __name__ == "__main__":
    run_etl()