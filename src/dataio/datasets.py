import pandas as pd
import os
from src.config.settings import RAW_DATA_DIR

def load_heart_failure_data(filename="heart_failure_prediction_dataset.csv"):
    filepath = os.path.join(RAW_DATA_DIR, filename)
    return pd.read_csv(filepath)

def select_continuous_features(df, features=None):
    if features is None:
        features = [
            'Age',
            'RestingBP',
            'Cholesterol',
            'MaxHR',
            'FastingBS',
            'Oldpeak' 
        ]
    
    existing_features = [f for f in features if f in df.columns]
    if len(existing_features) < len(features):
        missing = set(features) - set(existing_features)
        print(f"Warning: Some specified features were not found in the dataset: {list(missing)}")
    
    return df[existing_features]


if __name__ == '__main__':
    try:
        df = load_heart_failure_data()
        print(f"Loaded dataset with shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        continuous_df = select_continuous_features(df)
        print(f"\nContinuous features selected: {continuous_df.columns.tolist()}")
        print(f"Shape: {continuous_df.shape}")
        print("\nFirst 5 rows:")
        print(continuous_df.head())
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure the dataset is available in the raw data directory.")
