import pandas as pd
import numpy as np
import os
import hashlib
import json
from datetime import datetime
from src.config.settings import SYNTH_DATA_DIR

def generate_synthetic_data(base_df, num_records, filename_prefix="synthetic_data"):
    if num_records == 0:
        return pd.DataFrame(columns=base_df.columns)

    synthetic_df = base_df.sample(n=num_records, replace=True, random_state=42)
    
    for col in synthetic_df.select_dtypes(include=np.number).columns:
        std_dev = base_df[col].std()
        if std_dev > 0:
            noise = np.random.normal(0, std_dev * 0.05, num_records)
            synthetic_df[col] = synthetic_df[col] + noise
            synthetic_df[col] = synthetic_df[col].apply(lambda x: max(0, x))
    
    synthetic_df = synthetic_df.round(2)

    filename = f"{filename_prefix}_{num_records}.csv"
    filepath = os.path.join(SYNTH_DATA_DIR, filename)
    synthetic_df.to_csv(filepath, index=False)
    
    file_hash = hashlib.sha256(open(filepath, 'rb').read()).hexdigest()
    
    return filepath, file_hash

def write_metadata(metadata_path, new_entry):
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    if 'synthetic_datasets' not in metadata:
        metadata['synthetic_datasets'] = []

    metadata['synthetic_datasets'].append(new_entry)

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)


if __name__ == '__main__':
    from src.dataio.datasets import load_heart_failure_data, select_continuous_features
    from src.config.settings import DATA_DIR

    raw_data_path = os.path.join(DATA_DIR, 'raw', 'heart_failure_prediction_dataset.csv')
    if not os.path.exists(raw_data_path):
        print(f"Creating dummy raw data at {raw_data_path}")
        dummy_data = pd.DataFrame({
            'age': np.random.randint(20, 80, 100),
            'resting_bp_s': np.random.randint(90, 180, 100),
            'cholesterol': np.random.randint(120, 300, 100),
            'max_hr': np.random.randint(60, 200, 100),
            'fasting_bs': np.random.randint(0, 2, 100)
        })
        dummy_data.to_csv(raw_data_path, index=False)

    base_df = load_heart_failure_data()
    continuous_df = select_continuous_features(base_df)

    sizes = [1000, 10000, 100000]
    metadata_file = os.path.join(DATA_DIR, 'metadata.json')

    for size in sizes:
        print(f"Generating synthetic data for {size} records...")
        filepath, file_hash = generate_synthetic_data(continuous_df, size)
        print(f"Generated {filepath} with hash {file_hash}")
        
        metadata_entry = {
            "filename": os.path.basename(filepath),
            "num_records": size,
            "generation_method": "sampling_with_noise",
            "timestamp": datetime.now().isoformat(),
            "sha256_hash": file_hash
        }
        write_metadata(metadata_file, metadata_entry)
        print(f"Metadata updated for {size} records.")

    print("Synthetic data generation complete.")
    with open(metadata_file, 'r') as f:
        print("Current metadata.json:")
        print(json.dumps(json.load(f), indent=4))


