import joblib
import os
import pandas as pd
import json
from src.config.settings import MODELS_DIR, PARAMS_8192_PATH, PARAMS_16384_PATH
from src.forecast.features import extract_features_from_noise_log

def load_forecasting_model(model_name="noise_forecast_best"):
    filepath = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at {filepath}. Please train a model first.")
    return joblib.load(filepath)

def predict_noise(model, features_dict):
    expected_features = [
        "modulus_degree", "total_coeff_chain_bits", "scaling_factor_bits",
        "dataset_size", "num_adds", "num_mults", "num_rots", "op_depth"
    ]
    
    # Create a DataFrame for prediction
    input_df = pd.DataFrame([features_dict])
    input_df = input_df.reindex(columns=expected_features, fill_value=0)

    prediction = model.predict(input_df)
    return prediction[0]

def get_pass_fail_recommendation(predicted_noise, threshold=1):
    if predicted_noise >= threshold:
        return "PASS", "Predicted noise budget is sufficient for operations."
    else:
        return "FAIL", "Predicted noise budget is too low; operations may lead to incorrect decryption."


if __name__ == '__main__':
    
    # Create a dummy model for testing 
    dummy_model_path = os.path.join(MODELS_DIR, "noise_forecast_best.pkl")
    if not os.path.exists(dummy_model_path):
        print("Creating dummy model for testing...")
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        dummy_model = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])
        # Dummy fit
        dummy_X = pd.DataFrame({
            "modulus_degree": [8192, 16384],
            "total_coeff_chain_bits": [218, 438],
            "scaling_factor_bits": [40, 40],
            "dataset_size": [1000, 10000],
            "num_adds": [1, 1],
            "num_mults": [1, 1],
            "num_rots": [0, 0],
            "op_depth": [1, 1]
        })
        dummy_y = pd.Series([4, 6]) 
        dummy_model.fit(dummy_X, dummy_y)
        joblib.dump(dummy_model, dummy_model_path)

    try:
        print("Loading forecasting model...")
        model = load_forecasting_model("noise_forecast_best")
        print("Model loaded.")

        planned_features = {
            "modulus_degree": 8192,
            "total_coeff_chain_bits": 218,
            "scaling_factor_bits": 40,
            "dataset_size": 5000, 
            "num_adds": 1,
            "num_mults": 1,
            "num_rots": 0,
            "op_depth": 1
        }

        print("\nPredicting noise for planned operations...")
        predicted_noise = predict_noise(model, planned_features)
        print(f"Predicted remaining noise budget (proxy): {predicted_noise:.2f}")

        recommendation, message = get_pass_fail_recommendation(predicted_noise, threshold=3.5)
        print(f"Recommendation: {recommendation} - {message}")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Clean up dummy model
        if os.path.exists(dummy_model_path):
            os.remove(dummy_model_path)
            print("Cleaned up dummy model.")


