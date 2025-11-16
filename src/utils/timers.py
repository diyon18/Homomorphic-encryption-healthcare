import time

def time_function(func, *args, **kwargs):
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    return result, elapsed_time


if __name__ == '__main__':
    def sample_function(delay_s):
        time.sleep(delay_s)
        return "Function completed"

    result, duration = time_function(sample_function, 1)
    print(f"Function returned: {result}")
    print(f"Execution took: {duration:.4f} seconds")

    result, duration = time_function(lambda x, y: x + y, 5, 3)
    print(f"Function returned: {result}")
    print(f"Execution took: {duration:.4f} seconds")

