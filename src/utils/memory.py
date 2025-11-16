import psutil
import os

def track_memory_usage():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return mem_info.rss / (1024 * 1024)


if __name__ == '__main__':
    print(f"Current memory usage: {track_memory_usage():.2f} MB")

    _ = [0] * (10 * 1024 * 1024)
    print(f"Memory usage after allocating 10MB: {track_memory_usage():.2f} MB")

