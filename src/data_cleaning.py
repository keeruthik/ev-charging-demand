import pandas as pd
import numpy as np
import os

def load_and_clean_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    print(f"Original shape: {df.shape}")
    
    # 1. Drop exact duplicates
    initial_len = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {initial_len - len(df)} duplicate rows.")
    
    # 2. Handle Missing Values
    # Fill missing EndDatetime/EndTime if any by constructing from EndDay + EndTime
    if 'EndDatetime' in df.columns and df['EndDatetime'].isna().any():
        df['EndDatetime'] = df['EndDatetime'].fillna(df['EndDay'].astype(str) + ' ' + df['EndTime'].astype(str))
        
    # 3. Parse Datetimes
    # The screenshot showed StartDatetime has seconds, EndDatetime might not.
    # pd.to_datetime format='mixed' handles varying formats robustly in pandas 2.0+
    # If you are on older pandas, use infer_datetime_format=True
    print("Parsing datetime columns...")
    
    # Combine StartDay + StartTime just in case StartDatetime has missing values
    df['StartDatetime'] = pd.to_datetime(
        df['StartDatetime'].fillna(df['StartDay'].astype(str) + ' ' + df['StartTime'].astype(str)),
        errors='coerce'
    )
    
    df['EndDatetime'] = pd.to_datetime(
        df['EndDatetime'].fillna(df['EndDay'].astype(str) + ' ' + df['EndTime'].astype(str)),
        errors='coerce'
    )
    
    # 4. Recalculate Duration to ensure correctness (especially across midnight)
    # This avoids issues if the raw 'Duration' column has errors.
    calculated_duration = (df['EndDatetime'] - df['StartDatetime']).dt.total_seconds() / 60.0
    
    # Check if raw duration matches calculated duration (with a small tolerance)
    # If 'Duration' is in the dataset, we can overwrite it with the exact calculation
    df['Duration'] = calculated_duration
    
    # Drop rows where Start or End is NaT (failed parsing)
    df = df.dropna(subset=['StartDatetime', 'EndDatetime', 'Duration'])
    
    # Remove negative durations (data errors)
    df = df[df['Duration'] > 0]
    
    # 5. Data Type Conversions
    # Convert Location, ChargerType, ChargerCompany to category for memory efficiency
    cat_cols = ['Location', 'ChargerType', 'ChargerCompany']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')
            
    # Ensure UserID and ChargerID are integers
    if 'UserID' in df.columns:
        df['UserID'] = df['UserID'].astype(int)
    if 'ChargerID' in df.columns:
        df['ChargerID'] = df['ChargerID'].astype(int)
        
    # Drop redundant columns (we now have parsed Datetimes)
    cols_to_drop = ['StartDay', 'StartTime', 'EndDay', 'EndTime']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    print(f"Cleaned shape: {df.shape}")
    print("\nCleaned Data Info:")
    print(df.dtypes)
    
    # 6. Save the processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nCleaned data saved to {output_path}")

if __name__ == "__main__":
    # Define paths relative to the project root
    INPUT_FILE = "data/raw/charging_records.csv"
    OUTPUT_FILE = "data/processed/clean.csv"
    
    load_and_clean_data(INPUT_FILE, OUTPUT_FILE)