import tenseal as ts
import os

def generate_and_save_keys(context, path, name="secret_key"):
    os.makedirs(path, exist_ok=True)
    
    # Save the context with all keys
    context_filepath = os.path.join(path, "context.ts")
    with open(context_filepath, "wb") as f:
        f.write(context.serialize(save_secret_key=True))

    return context_filepath

def load_keys_and_context(path):
    context_filepath = os.path.join(path, "context.ts")

    if not os.path.exists(context_filepath):
        raise FileNotFoundError(f"Context not found at {context_filepath}")

    # Load context with keys
    with open(context_filepath, "rb") as f:
        context = ts.context_from(f.read())

    return context


if __name__ == '__main__':
    from src.he.context import create_tenseal_context
    from src.config.settings import PARAMS_8192_PATH, OUTPUTS_DIR
    import shutil

    keys_dir = os.path.join(OUTPUTS_DIR, "test_keys")
    os.makedirs(keys_dir, exist_ok=True)

    print("Creating TenSEAL context...")
    context = create_tenseal_context(PARAMS_8192_PATH)

    print("Generating and saving keys...")
    context_path = generate_and_save_keys(context, keys_dir)
    print(f"Context saved to: {context_path}")

    print("Loading keys and context...")
    loaded_context = load_keys_and_context(keys_dir)
    print("Keys and context loaded successfully.")
    print(f"Loaded context poly_mod_degree: {loaded_context.poly_modulus_degree}")

    # Clean up
    shutil.rmtree(keys_dir)
    print("Cleaned up test key directory.")
