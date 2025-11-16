import tenseal as ts
import json
import os

def get_noise_budget_proxy(ciphertext):
    if isinstance(ciphertext, ts.CKKSVector):
        return "tracked"
    return None

def log_noise_step(log_file, step_name, ciphertext, operation_type="unknown"):
    noise_proxy = get_noise_budget_proxy(ciphertext)
    log_entry = {
        "step": step_name,
        "operation_type": operation_type,
        "noise_proxy": noise_proxy
    }
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
