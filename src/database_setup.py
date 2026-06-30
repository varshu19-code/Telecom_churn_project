import sqlite3
import pandas as pd
import os

def setup_database(csv_path='data/raw/dataset.csv', db_path='telecom_churn.db'):
    """Creates SQLite database, defines schema, and imports CSV data."""
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please ensure the CSV is in the same directory.")
        return

    # 1. Extract & Transform
    print("Reading and cleaning data...")
    df = pd.read_csv(csv_path)
    
    # Standardize column names
    df.columns = (df.columns.str.replace('(?<=[a-z])(?=[A-Z])', '_', regex=True).str.lower())
    df.rename(columns={'customer_i_d': 'customer_id', 'streaming_t_v': 'streaming_tv'}, inplace=True)
    
    # Handle blank strings in total_charges by converting to 0
    df['total_charges'] = pd.to_numeric(df['total_charges'].replace(' ', ''), errors='coerce').fillna(0)

    # 2. Connect to SQLite
    print(f"Connecting to SQLite database: {db_path}...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 3. Define Schema and Create Table
    print("Generating schema...")
    create_table_query = """
    DROP TABLE IF EXISTS telco_churn;
    CREATE TABLE telco_churn (
        customer_id TEXT PRIMARY KEY,
        gender TEXT,
        senior_citizen INTEGER,
        partner TEXT,
        dependents TEXT,
        tenure INTEGER,
        phone_service TEXT,
        multiple_lines TEXT,
        internet_service TEXT,
        online_security TEXT,
        online_backup TEXT,
        device_protection TEXT,
        tech_support TEXT,
        streaming_tv TEXT,
        streaming_movies TEXT,
        contract TEXT,
        paperless_billing TEXT,
        payment_method TEXT,
        monthly_charges REAL,
        total_charges REAL,
        churn TEXT
    );
    """
    cursor.executescript(create_table_query)

    # 4. Load Data
    print("Loading data into SQLite...")
    df.to_sql('telco_churn', conn, if_exists='append', index=False)
    
    print("Database setup complete!")
    conn.close()

if __name__ == "__main__":
    setup_database()