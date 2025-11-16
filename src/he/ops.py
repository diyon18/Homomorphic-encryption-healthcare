import tenseal as ts
import numpy as np

def encrypted_mean(enc_vector, num_elements):
    if num_elements == 0:
        raise ValueError("Cannot compute sum of zero elements.")
    encrypted_sum = enc_vector.sum()
    
    return encrypted_sum


if __name__ == '__main__':
    import tenseal as ts
    from src.he.context import create_tenseal_context
    from src.he.encrypt import encrypt_vector
    from src.config.settings import PARAMS_8192_PATH
    
    # Test the encrypted_mean function
    print("Testing encrypted_mean function...")
    
    context = create_tenseal_context(PARAMS_8192_PATH)
    
    # Test data
    test_data = [10.0, 20.0, 30.0, 40.0, 50.0]
    plaintext_sum = sum(test_data)
    plaintext_mean = plaintext_sum / len(test_data)
    
    print(f"Test data: {test_data}")
    print(f"Plaintext sum: {plaintext_sum}")
    print(f"Plaintext mean: {plaintext_mean}")
    
    # Encrypt
    enc_data = encrypt_vector(context, test_data)
    
    # Get encrypted sum
    enc_sum = encrypted_mean(enc_data, len(test_data))
    
    # Decrypt
    decrypted_sum = enc_sum.decrypt()[0]
    decrypted_mean = decrypted_sum / len(test_data)
    
    print(f"\nDecrypted sum: {decrypted_sum}")
    print(f"Decrypted mean: {decrypted_mean}")
    print(f"Expected mean: {plaintext_mean}")
    print(f"Error: {abs(decrypted_mean - plaintext_mean)}")
    
    if abs(decrypted_mean - plaintext_mean) < 0.01:
        print("\n Test PASSED!")
    else:
        print("\n Test FAILED!")
