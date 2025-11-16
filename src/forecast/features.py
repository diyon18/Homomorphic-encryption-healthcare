import pandas as pd
import json
import os

def extract_features_from_noise_log(noise_log_path, params_path, dataset_size):
    features = {}
    
    with open(params_path, 'r') as f:
        params = json.load(f)
    
    features['modulus_degree'] = params['poly_modulus_degree']
    features['total_coeff_chain_bits'] = sum(params['coeff_mod_bit_sizes'])
    features['scaling_factor_bits'] = params['scaling_factor_bits']
    features['dataset_size'] = dataset_size

    # Initialize operational counts
    num_adds = 1 
    num_mults = 0 
    num_rots = 0 
    op_depth = 1

    features['num_adds'] = num_adds
    features['num_mults'] = num_mults
    features['num_rots'] = num_rots
    features['op_depth'] = op_depth

    # Load noise entries
    noise_entries = []
    if os.path.exists(noise_log_path):
        with open(noise_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    noise_entries.append(json.loads(line))

    # Extract initial and final noise proxies
    initial_noise_proxy = noise_entries[0].get('noise_proxy') if noise_entries else None
    final_noise_proxy = noise_entries[-1].get('noise_proxy') if noise_entries else None
    
    features['initial_noise_proxy'] = initial_noise_proxy
    features['final_noise_proxy'] = final_noise_proxy

    return features


def extract_features_from_noise_logs(noise_log_path):
    features = {}
    
    # Load noise entries
    noise_entries = []
    if os.path.exists(noise_log_path):
        with open(noise_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        noise_entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    # Extract features from noise log
    if noise_entries:
        features['initial_noise_proxy'] = noise_entries[0].get('noise_proxy', 'tracked')
        features['final_noise_proxy'] = noise_entries[-1].get('noise_proxy', 'tracked')
        features['num_operations'] = len(noise_entries)
        
        # Calculate total time
        total_time = sum(entry.get('time', 0) for entry in noise_entries)
        features['total_time'] = total_time
        
        # Count operation types
        op_counts = {}
        for entry in noise_entries:
            op_type = entry.get('op', 'unknown')
            op_counts[op_type] = op_counts.get(op_type, 0) + 1
        
        features['num_encrypt_ops'] = op_counts.get('encrypt', 0)
        features['num_compute_ops'] = op_counts.get('sum_computation', 0)
        features['num_decrypt_ops'] = op_counts.get('decrypt', 0)
    else:
        # Default values if no noise entries
        features['initial_noise_proxy'] = 'tracked'
        features['final_noise_proxy'] = 'tracked'
        features['num_operations'] = 0
        features['total_time'] = 0
        features['num_encrypt_ops'] = 0
        features['num_compute_ops'] = 0
        features['num_decrypt_ops'] = 0
    
    return features


if __name__ == '__main__':
    from src.config.settings import PARAMS_8192_PATH, LOGS_DIR
    import numpy as np

    # Create a dummy noise log for testing
    dummy_log_path = os.path.join(LOGS_DIR, "dummy_noise_trace.jsonl")
    os.makedirs(LOGS_DIR, exist_ok=True)

    dummy_noise_data = [
        {"op": "encrypt", "time": 0.1, "noise_proxy": "tracked"},
        {"op": "sum_computation", "time": 0.2, "noise_proxy": "tracked"},
        {"op": "decrypt", "time": 0.05, "noise_proxy": "tracked"}
    ]
    with open(dummy_log_path, 'w') as f:
        for entry in dummy_noise_data:
            json.dump(entry, f)
            f.write("\n")

    # Test the simplified function
    extracted_features = extract_features_from_noise_logs(dummy_log_path)
    print("Extracted Features (simplified):")
    for k, v in extracted_features.items():
        print(f"  {k}: {v}")

    # Clean up
    os.remove(dummy_log_path)
    print("Cleaned up dummy noise log.")
