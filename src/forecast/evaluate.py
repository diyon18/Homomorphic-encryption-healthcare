import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "predictions": predictions.tolist(),
        "actuals": y_test.tolist()
    }


def evaluate_forecasting_models(models, features_df, target_column='final_noise_proxy', test_size=0.2):
    numeric_columns = features_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [col for col in numeric_columns if col != target_column]
    
    if len(feature_columns) == 0:
        feature_columns = [col for col in features_df.columns if col != target_column]
    
    X = features_df[feature_columns]
    y = features_df[target_column]
    
    # Handle any remaining non-numeric data
    X = X.select_dtypes(include=[np.number])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    evaluation_results = {}
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        test_r2 = r2_score(y_test, y_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = mean_absolute_error(y_test, y_pred)
        
        # calculate training metrics
        y_train_pred = model.predict(X_train)
        train_r2 = r2_score(y_train, y_train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        
        evaluation_results[model_name] = {
            'test_r2': test_r2,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'predictions': y_pred.tolist(),
            'actuals': y_test.tolist()
        }
        
        print(f"  Test R²: {test_r2:.4f}")
        print(f"  Test RMSE: {test_rmse:.6f}")
        print(f"  Test MAE: {test_mae:.6f}")
        print(f"  Train R²: {train_r2:.4f} (for overfitting check)")
    
    return evaluation_results


if __name__ == '__main__':
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    
    print("Creating dummy data for testing...")
    
    # Create dummy features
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
    
    # Create dummy models
    print("\nCreating dummy models...")
    X = dummy_features[['data_size', 'num_operations', 'total_time']]
    y = dummy_features['final_noise_proxy']
    
    models = {
        'linear_regression': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ]),
        'random_forest': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=10, random_state=42))
        ])
    }
    
    # Train models
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    for name, model in models.items():
        model.fit(X_train, y_train)
    
    # Evaluate models
    print("\n=== Evaluating Models ===")
    results = evaluate_forecasting_models(models, dummy_features, target_column='final_noise_proxy')
    
    print("\n=== Final Results ===")
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  Test R²: {metrics['test_r2']:.4f}")
        print(f"  Test RMSE: {metrics['test_rmse']:.6f}")
        print(f"  Test MAE: {metrics['test_mae']:.6f}")
    
    print("\nTest complete!")
