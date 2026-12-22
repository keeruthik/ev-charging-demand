import pandas as pd
import numpy as np
import os

def create_features(input_path, output_path):
    print(f"Loading cleaned data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Ensure StartDatetime is datetime type
    df['StartDatetime'] = pd.to_datetime(df['StartDatetime'])
    
    print("Extracting time-based features...")
    # 1. Basic time features
    df['Hour'] = df['StartDatetime'].dt.hour
    df['DayOfWeek'] = df['StartDatetime'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['Month'] = df['StartDatetime'].dt.month
    df['Day'] = df['StartDatetime'].dt.day
    
    # 2. Is Weekend? (Saturday=5, Sunday=6)
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # 3. Time of Day Binning
    def get_time_of_day(hour):
        if 5 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 17:
            return 'Afternoon'
        elif 17 <= hour < 21:
            return 'Evening'
        else:
            return 'Night'
            
    df['TimeOfDay'] = df['Hour'].apply(get_time_of_day)
    
    # 4. Cyclical Encoding (Optional but highly recommended for time features)
    # This helps models understand that Hour 23 is close to Hour 0
    df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    
    # Ensure categoricals are strings so they can be one-hot encoded later
    cat_cols = ['Location', 'ChargerType', 'ChargerCompany', 'TimeOfDay']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
            
    # Drop columns that cause data leakage or aren't needed for base features
    # We drop EndDatetime because it's in the future relative to StartDatetime
    # We keep 'Duration' for now (we can decide to drop it in regression later if Demand = Duration * Power)
    cols_to_drop = ['EndDatetime']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    print(f"Feature engineering complete. New shape: {df.shape}")
    print("\nSample of new features:")
    print(df[['StartDatetime', 'Hour', 'DayOfWeek', 'IsWeekend', 'TimeOfDay']].head())
    
    # Save the processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nFeature-engineered data saved to {output_path}")

if __name__ == "__main__":
    INPUT_FILE = "data/processed/clean.csv"
    OUTPUT_FILE = "data/processed/features.csv"
    
    create_features(INPUT_FILE, OUTPUT_FILE)