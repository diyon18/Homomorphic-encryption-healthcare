import numpy as np

def verify_plaintext_mean(plaintext_data, decrypted_mean, tolerance=0.05):
    if not plaintext_data:
        return False, "Plaintext data is empty."

    actual_plaintext_mean = np.mean(plaintext_data)

    is_correct = np.isclose(actual_plaintext_mean, decrypted_mean, atol=tolerance)
    
    error = abs(actual_plaintext_mean - decrypted_mean)
    relative_error = error / actual_plaintext_mean if actual_plaintext_mean != 0 else error

    return is_correct, {
        "actual_plaintext_mean": actual_plaintext_mean,
        "decrypted_mean": decrypted_mean,
        "error_absolute": error,
        "error_relative": relative_error,
        "within_tolerance": is_correct
    }


if __name__ == '__main__':
    # Test cases
    data1 = [10.0, 20.0, 30.0, 40.0, 50.0]
    mean1 = 30.0
    is_correct, result = verify_plaintext_mean(data1, mean1)
    print(f"Test 1 (Exact match): {is_correct}, {result}")

    data2 = [10.1, 20.2, 30.3]
    mean2 = 20.2 
    is_correct, result = verify_plaintext_mean(data2, mean2, tolerance=0.01)
    print(f"Test 2 (Within tolerance): {is_correct}, {result}")

    data3 = [1.0, 2.0, 3.0]
    mean3 = 5.0
    is_correct, result = verify_plaintext_mean(data3, mean3)
    print(f"Test 3 (Outside tolerance): {is_correct}, {result}")

    data4 = []
    mean4 = 0.0
    is_correct, result = verify_plaintext_mean(data4, mean4)
    print(f"Test 4 (Empty data): {is_correct}, {result}")

    data5 = [0.0, 0.0, 0.0]
    mean5 = 0.0
    is_correct, result = verify_plaintext_mean(data5, mean5)
    print(f"Test 5 (Zero mean): {is_correct}, {result}")

    data6 = [0.0, 0.0, 0.0]
    mean6 = 0.001
    is_correct, result = verify_plaintext_mean(data6, mean6, tolerance=0.0001)
    print(f"Test 6 (Zero mean, small error): {is_correct}, {result}")


