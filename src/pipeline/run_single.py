import tenseal as ts
import pandas as pd
import numpy as np
import time
import json
import os

from src.he.context import create_tenseal_context
from src.he.keys import generate_and_save_keys, load_keys_and_context
from src.he.encrypt import encrypt_vector
from src.he.ops import encrypted_mean
from src.he.noise import get_noise_budget_proxy
from src.utils.timers import time_function
from src.utils.memory import track_memory_usage
from src.config.settings import OUTPUTS_DIR, METRICS_DIR, LOGS_DIR

def run_single_experiment(
    data_vector,
    param_set_path,
    run_id,
    output_prefix="single_run",
    save_keys=False,
    keys_dir=None
):
    metrics = {
        "run_id": run_id,
        "param_set": os.path.basename(param_set_path),
        "data_size": len(data_vector),
        "encryption_time": None,
        "computation_time": None,
        "decryption_time": None,
        "initial_noise_proxy": None,
        "final_noise_proxy": None,
        "plaintext_mean": np.mean(data_vector),
        "decrypted_mean": None,
        "error": None,
        "memory_peak_mb": None
    }
    noise_trace = []

    start_mem = track_memory_usage()

    try:
        # Context Creation
        context = create_tenseal_context(param_set_path)
        metrics["initial_noise_proxy"] = None

        # Key Generation 
        if save_keys:
            if keys_dir is None:
                keys_dir = os.path.join(OUTPUTS_DIR, "keys", f"run_{run_id}")
                os.makedirs(keys_dir, exist_ok=True)
            generate_and_save_keys(context, keys_dir)
        
        # Encryption
        enc_vector, enc_time = time_function(encrypt_vector, context, data_vector)
        metrics["encryption_time"] = enc_time
        initial_noise = get_noise_budget_proxy(enc_vector)
        metrics["initial_noise_proxy"] = initial_noise
        noise_trace.append({"op": "encrypt", "time": enc_time, "noise_proxy": initial_noise})

        # Homomorphic Computation
        encrypted_sum_vector, comp_time = time_function(encrypted_mean, enc_vector, len(data_vector))
        metrics["computation_time"] = comp_time
        noise_trace.append({"op": "sum_computation", "time": comp_time, "noise_proxy": get_noise_budget_proxy(encrypted_sum_vector)})

        # Decryption
        decrypted_sum_val, dec_time = time_function(lambda x: x.decrypt()[0], encrypted_sum_vector)
        metrics["decryption_time"] = dec_time
        
        # Caclutating the Mean
        decrypted_avg_val = decrypted_sum_val / len(data_vector)
        
        metrics["decrypted_mean"] = decrypted_avg_val
        metrics["final_noise_proxy"] = get_noise_budget_proxy(encrypted_sum_vector)
        noise_trace.append({"op": "decrypt", "time": dec_time, "noise_proxy": get_noise_budget_proxy(encrypted_sum_vector)})

        # Error Calculation 
        metrics["error"] = abs((metrics["plaintext_mean"] - metrics["decrypted_mean"]) / metrics["plaintext_mean"]) \
                            if metrics["plaintext_mean"] != 0 else abs(metrics["decrypted_mean"])

    except Exception as e:
        metrics["error"] = str(e)
        print(f"Error in run {run_id}: {e}")

    finally:
        end_mem = track_memory_usage()
        metrics["memory_peak_mb"] = end_mem - start_mem

        # Save noise trace
        noise_log_path = os.path.join(LOGS_DIR, f"{output_prefix}_noise_trace_{run_id}.jsonl")
        with open(noise_log_path, "w") as f:
            for entry in noise_trace:
                json.dump(entry, f)
                f.write("\n")

        return metrics, noise_log_path
