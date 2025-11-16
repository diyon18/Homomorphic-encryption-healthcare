import os
import json
import pandas as pd

def save_json(data, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

def load_json(filepath):
    with open(filepath, "r") as f:
        return json.load(f)

def save_dataframe_to_csv(df, filepath, index=False):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=index)

def load_dataframe_from_csv(filepath):
    return pd.read_csv(filepath)


if __name__ == '__main__':
    # Test JSON 
    test_data = {"name": "test", "value": 123, "list": [1, 2, 3]}
    test_json_path = "./test_output/test_data.json"
    save_json(test_data, test_json_path)
    loaded_data = load_json(test_json_path)
    print(f"Loaded JSON: {loaded_data}")
    assert loaded_data == test_data
    os.remove(test_json_path)

    # Test CSV 
    test_df = pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
    test_csv_path = "./test_output/test_df.csv"
    save_dataframe_to_csv(test_df, test_csv_path)
    loaded_df = load_dataframe_from_csv(test_csv_path)
    print(f"Loaded CSV:\n{loaded_df}")
    pd.testing.assert_frame_equal(loaded_df, test_df)
    os.remove(test_csv_path)

    os.rmdir(os.path.dirname(test_json_path))
    print("All I/O tests passed and cleaned up.")

