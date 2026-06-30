import os
from dotenv import load_dotenv
from sqlalchemy import create_engine

# 1. Load the environment variables from your .env file
load_dotenv()

# 2. Securely retrieve the database credentials
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")

# 3. Construct the SQLAlchemy connection string
# Standard PostgreSQL URL format: postgresql://user:password@host:port/dbname
DATABASE_URI = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# 4. Create the SQLAlchemy engine
# This is the central connection object your other scripts will import and use
try:
    engine = create_engine(DATABASE_URI)
    print("Database engine successfully created.")
except Exception as e:
    print(f"Error creating database engine: {e}")