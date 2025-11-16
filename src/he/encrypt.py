import tenseal as ts
import numpy as np

def encrypt_vector(context, data_vector):
    enc_vector = ts.ckks_vector(context, data_vector)
    return enc_vector

def decrypt_vector(secret_key, enc_vector):
    return np.array(enc_vector.decrypt(secret_key))


if __name__ == '__main__':
    from src.he.context import create_tenseal_context
    from src.he.keys import generate_and_save_keys, load_keys_and_context
    from src.config.settings import PARAMS_8192_PATH, OUTPUTS_DIR
    import os
    import shutil

    test_keys_dir = os.path.join(OUTPUTS_DIR, "test_enc_dec_keys")
    os.makedirs(test_keys_dir, exist_ok=True)

    context = create_tenseal_context(PARAMS_8192_PATH)
    generate_and_save_keys(context, test_keys_dir)
    
    loaded_context = load_keys_and_context(test_keys_dir)

    # Test data
    data = [1.23, 4.56, 7.89, 10.11, 13.14]
    print(f"Original data: {data}")

    # Encryption
    print("Encrypting data...")
    encrypted_data = encrypt_vector(context, data)
    print("Data encrypted.")

    # Decryption
    print("Decrypting data...")
    decrypted_data = encrypted_data.decrypt(loaded_context.secret_key())
    print(f"Decrypted data: {decrypted_data}")

    is_close = np.allclose(data, decrypted_data, atol=0.05) # CKKS is approximate
    print(f"Decryption correct (approximate): {is_close}")
    
    shutil.rmtree(test_keys_dir)
    print("Cleaned up test key directory.")

