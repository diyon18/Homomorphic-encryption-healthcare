import pandas as pd
import os
import json
from datetime import datetime

from src.pipeline.run_single import run_single_experiment
from src.dataio.synth import generate_synthetic_data, write_metadata
from src.dataio.datasets import load_heart_failure_data, select_continuous_features
from src.config.settings import PARAMS_8192_PATH, PARAMS_16384_PATH, DATA_DIR, METRICS_DIR, OUTPUTS_DIR

def run_grid_experiments(
    data_sizes,
    param_set_paths,
    num_repeats=3,
    save_keys_per_run=False
):
    all_metrics = []
    metadata_file = os.path.join(DATA_DIR, 'metadata.json')

    base_df = load_heart_failure_data()
    continuous_df = select_continuous_features(base_df)

    run_counter = 0
    for size in data_sizes:
        # Generate synthetic data for the current size
        print(f"\n--- Generating synthetic data for {size} records ---")
        filepath, file_hash = generate_synthetic_data(continuous_df, size, filename_prefix="synthetic_grid_run")
        metadata_entry = {
            "filename": os.path.basename(filepath),
            "num_records": size,
            "generation_method": "sampling_with_noise",
            "timestamp": datetime.now().isoformat(),
            "sha256_hash": file_hash
        }
        write_metadata(metadata_file, metadata_entry)
        print(f"Generated {filepath} with hash {file_hash}")

        synthetic_df = pd.read_csv(filepath)
        if not synthetic_df.empty:
            current_data = synthetic_df.iloc[:, 0].tolist()
        else:
            current_data = []


        for param_path in param_set_paths:
            for repeat in range(num_repeats):
                run_counter += 1
                run_id = f"grid_s{size}_p{os.path.basename(param_path).replace('.json', '')}_r{repeat+1}"
                print(f"\n--- Running experiment {run_id} (Size: {size}, Params: {os.path.basename(param_path)}, Repeat: {repeat+1}) ---")
                
                metrics, noise_log_path = run_single_experiment(
                    data_vector=current_data,
                    param_set_path=param_path,
                    run_id=run_id,
                    output_prefix="grid_run",
                    save_keys=save_keys_per_run,
                    keys_dir=os.path.join(OUTPUTS_DIR, "keys", run_id) # Unique keys dir per run
                )
                all_metrics.append(metrics)
                print(f"Experiment {run_id} completed. Metrics: {metrics}")
                print(f"Noise log for {run_id} saved to: {noise_log_path}")

    metrics_df = pd.DataFrame(all_metrics)
    output_metrics_path = os.path.join(METRICS_DIR, f"scaling_runs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    metrics_df.to_csv(output_metrics_path, index=False)
    print(f"\nAll experiment metrics saved to: {output_metrics_path}")

    return output_metrics_path


if __name__ == '__main__':
    data_sizes_to_test = [100, 1000]
    param_paths_to_test = [PARAMS_8192_PATH, PARAMS_16384_PATH]
    num_repeats_per_config = 1

    print("Starting grid experiments...")
    final_metrics_csv = run_grid_experiments(
        data_sizes=data_sizes_to_test,
        param_set_paths=param_paths_to_test,
        num_repeats=num_repeats_per_config,
        save_keys_per_run=False 
    )
    print(f"Grid experiments finished. Consolidated metrics in: {final_metrics_csv}")

    for size in data_sizes_to_test:
        synth_file = os.path.join(DATA_DIR, 'synth', f"synthetic_grid_run_{size}.csv")
        if os.path.exists(synth_file):
            os.remove(synth_file)
            print(f"Cleaned up {synth_file}")

    raw_data_path = os.path.join(DATA_DIR, 'raw', 'heart_failure_prediction_dataset.csv')
    if os.path.exists(raw_data_path) and 'dummy_data' in locals():
        os.remove(raw_data_path)
        print(f"Cleaned up dummy raw data at {raw_data_path}")


