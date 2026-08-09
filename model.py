"""
Student Performance Predictor - Machine Learning Model Pipeline
Author: AI & ML Student
Description: Preprocesses student data, trains multiple regression models
             (Linear Regression, Decision Tree, Random Forest), evaluates them using
             MAE, RMSE, and R2, selects the best model, and saves the pipeline artifact.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_and_preprocess_data(file_path="student_performance.csv"):
    """
    Loads dataset, handles missing values, encodes categorical features,
    and splits features (X) and target (y).
    """
    print("=" * 65)
    print("STEP 1: LOADING & PREPROCESSING DATA")
    print("=" * 65)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file '{file_path}' not found.")
    
    df = pd.read_csv(file_path)
    print(f"Loaded dataset '{file_path}' with shape {df.shape}")
    
    # Drop duplicates if present
    df = df.drop_duplicates()
    
    # Feature columns and Target column
    feature_cols = [
        'Study_Hours', 'Attendance', 'Previous_Score',
        'Assignment_Score', 'Internal_Assessment',
        'Sleep_Hours', 'Extracurricular'
    ]
    target_col = 'Final_Score'
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Calculate median values for missing numeric value imputation
    numeric_cols = ['Study_Hours', 'Attendance', 'Previous_Score', 'Assignment_Score', 'Internal_Assessment', 'Sleep_Hours']
    imputer_medians = {}
    for col in numeric_cols:
        median_val = X[col].median()
        imputer_medians[col] = median_val
        X[col] = X[col].fillna(median_val)
        
    # Categorical encoding for Extracurricular ('Yes' -> 1, 'No' -> 0)
    X['Extracurricular'] = X['Extracurricular'].map({'Yes': 1, 'No': 0, 1: 1, 0: 0}).fillna(0).astype(int)
    
    print(f"Features (X) shape: {X.shape}")
    print(f"Target (y) shape: {y.shape}")
    print("Feature names:", list(X.columns))
    print("Preprocessed numerical missing values with medians successfully.")
    print("=" * 65 + "\n")
    
    return X, y, imputer_medians


def train_and_evaluate_models(X, y):
    """
    Splits data into train/test sets, trains multiple regression models,
    evaluates using MAE, RMSE, and R2, and returns performance results.
    """
    print("=" * 65)
    print("STEP 2: MODEL TRAINING & EVALUATION")
    print("=" * 65)
    
    # Train / Test split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size:  {X_test.shape[0]} samples\n")
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=8),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    fitted_models = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        fitted_models[name] = model
        
        # Predict on test set
        y_pred = model.predict(X_test)
        
        # Calculate regression metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        }
        
    # Print comparison table
    comparison_df = pd.DataFrame(results).T
    print("MODEL PERFORMANCE COMPARISON TABLE:")
    print("-" * 65)
    print(comparison_df.to_string())
    print("-" * 65 + "\n")
    
    return fitted_models, results, X_test, y_test


def select_and_save_best_model(fitted_models, results, imputer_medians, feature_cols, output_path="models/best_model.pkl"):
    """
    Selects the best model based on R2 score and saves model & metadata.
    """
    print("=" * 65)
    print("STEP 3: BEST MODEL SELECTION & PERSISTENCE")
    print("=" * 65)
    
    # Select best model based on highest R2 Score
    best_model_name = max(results, key=lambda k: results[k]['R2'])
    best_model = fitted_models[best_model_name]
    best_metrics = results[best_model_name]
    
    print(f"BEST PERFORMING MODEL: {best_model_name}")
    print(f"Selection Criterion: Highest R² Score ({best_metrics['R2']:.4f})")
    print(f"Metrics -> MAE: {best_metrics['MAE']:.4f} | RMSE: {best_metrics['RMSE']:.4f} | R²: {best_metrics['R2']:.4f}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Package model and preprocessing metadata for seamless deployment in Streamlit app
    model_artifact = {
        'model': best_model,
        'model_name': best_model_name,
        'feature_names': feature_cols,
        'imputer_medians': imputer_medians,
        'best_metrics': best_metrics,
        'all_metrics': results
    }
    
    joblib.dump(model_artifact, output_path)
    print(f"Successfully saved best model package to '{output_path}'")
    print("=" * 65 + "\n")
    
    return best_model_name, best_metrics


def run_model_pipeline():
    """Executes the complete machine learning model training workflow."""
    feature_cols = [
        'Study_Hours', 'Attendance', 'Previous_Score',
        'Assignment_Score', 'Internal_Assessment',
        'Sleep_Hours', 'Extracurricular'
    ]
    X, y, imputer_medians = load_and_preprocess_data()
    fitted_models, results, X_test, y_test = train_and_evaluate_models(X, y)
    best_name, best_metrics = select_and_save_best_model(
        fitted_models, results, imputer_medians, feature_cols
    )
    print("Machine Learning Model Training Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_model_pipeline()
