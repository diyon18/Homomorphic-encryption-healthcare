import tenseal as ts
import json
import os

def create_tenseal_context(params_path):
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"Parameters file not found at {params_path}")

    with open(params_path, 'r') as f:
        params = json.load(f)

    # CKKS parameters
    poly_mod_degree = params["poly_modulus_degree"]
    coeff_mod_bit_sizes = params["coeff_mod_bit_sizes"]
    scaling_factor_bits = params["scaling_factor_bits"]

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_mod_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes
    )

    context.global_scale = 2**scaling_factor_bits

    context.generate_galois_keys()

    return context


if __name__ == '__main__':
    from src.config.settings import PARAMS_8192_PATH, PARAMS_16384_PATH

    print("Creating context with 8192 parameters...")
    context_8192 = create_tenseal_context(PARAMS_8192_PATH)
    print("Context 8192 created successfully.")
    print(f"Poly Modulus Degree: {context_8192.poly_modulus_degree}")
    print(f"Coeff Modulus Bits: {context_8192.coeff_mod_bit_sizes}")
    print(f"Global Scale: {context_8192.global_scale}")

    print("\nCreating context with 16384 parameters...")
    context_16384 = create_tenseal_context(PARAMS_16384_PATH)
    print("Context 16384 created successfully.")
    print(f"Poly Modulus Degree: {context_16384.poly_modulus_degree}")
    print(f"Coeff Modulus Bits: {context_16384.coeff_mod_bit_sizes}")
    print(f"Global Scale: {context_16384.global_scale}")


