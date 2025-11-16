import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import os

from src.config.settings import METRICS_DIR, LOGS_DIR, MODELS_DIR, PARAMS_8192_PATH


def train_noise_forecasting_models(features_df, target_column='final_noise_proxy', model_types=None):
    if model_types is None:
        model_types = ['linear_regression', 'random_forest', 'gradient_boosting']
    
    # Check if target column exists and is numeric
    if target_column not in features_df.columns:
        print(f"Warning: Target column '{target_column}' not found. Creating synthetic target.")
        
        # Create a synthetic target based on data_size and num_operations
        if 'data_size' in features_df.columns and 'num_operations' in features_df.columns:
            features_df[target_column] = features_df['data_size'] * 0.001 + features_df['num_operations'] * 0.1
        else:
            features_df[target_column] = np.random.rand(len(features_df))
    
    numeric_columns = features_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [col for col in numeric_columns if col != target_column]
    
    if len(feature_columns) == 0:
        print("Warning: No numeric features found. Using all non-target columns.")
        feature_columns = [col for col in features_df.columns if col != target_column]
    
    X = features_df[feature_columns]
    y = features_df[target_column]
    
    # Handle any remaining non-numeric data
    X = X.select_dtypes(include=[np.number])
    
    print(f"Training with {len(feature_columns)} features: {feature_columns}")
    print(f"Target: {target_column}")
    print(f"Dataset size: {len(X)} samples")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {}
    metrics = {}
    feature_importance = None
    
    # Train Linear Regression
    if 'linear_regression' in model_types:
        print("\nTraining Linear Regression...")
        lr_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ])
        lr_pipeline.fit(X_train, y_train)
        models['linear_regression'] = lr_pipeline
        
        y_pred = lr_pipeline.predict(X_test)
        metrics['linear_regression'] = {
            'r2_score': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        print(f"  R² Score: {metrics['linear_regression']['r2_score']:.4f}")
    
    # Train Random Forest
    if 'random_forest' in model_types:
        print("\nTraining Random Forest...")
        rf_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        rf_pipeline.fit(X_train, y_train)
        models['random_forest'] = rf_pipeline
        
        y_pred = rf_pipeline.predict(X_test)
        metrics['random_forest'] = {
            'r2_score': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        print(f"  R² Score: {metrics['random_forest']['r2_score']:.4f}")
        
        rf_model = rf_pipeline.named_steps['regressor']
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    # Train Gradient Boosting
    if 'gradient_boosting' in model_types:
        print("\nTraining Gradient Boosting...")
        gb_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', GradientBoostingRegressor(n_estimators=100, random_state=42))
        ])
        gb_pipeline.fit(X_train, y_train)
        models['gradient_boosting'] = gb_pipeline
        
        y_pred = gb_pipeline.predict(X_test)
        metrics['gradient_boosting'] = {
            'r2_score': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        print(f"  R² Score: {metrics['gradient_boosting']['r2_score']:.4f}")
    
    return models, metrics, feature_importance


def save_model(model, model_name, path=MODELS_DIR):
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, f"{model_name}.pkl")
    joblib.dump(model, filepath)
    print(f"Model '{model_name}' saved to {filepath}")
    return filepath


if __name__ == '__main__':
    # Test with dummy data
    print("Creating dummy data for testing...")
    
    dummy_features = pd.DataFrame({
        'data_size': [1000, 10000, 100000] * 10,
        'num_operations': [3, 3, 3] * 10,
        'total_time': [0.2, 0.5, 1.5] * 10,
        'num_encrypt_ops': [1, 1, 1] * 10,
        'num_compute_ops': [1, 1, 1] * 10,
        'num_decrypt_ops': [1, 1, 1] * 10
    })
    
    # Create synthetic target
    dummy_features['final_noise_proxy'] = dummy_features['data_size'] * 0.001 + np.random.rand(30) * 0.1
    
    print("\nTraining models on dummy data...")
    models, metrics, importance = train_noise_forecasting_models(
        dummy_features,
        target_column='final_noise_proxy',
        model_types=['linear_regression', 'random_forest', 'gradient_boosting']
    )
    
    print("\n=== Model Performance ===")
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}:")
        for metric_name, value in model_metrics.items():
            print(f"  {metric_name}: {value:.6f}")
    
    if importance is not None:
        print("\n=== Feature Importance (Random Forest) ===")
        print(importance)
    
    print("\nTest complete!")
