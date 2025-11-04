# real_time_test.py
"""
Test if model can handle real-time prediction simulation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import pickle

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def test_real_time_capability():
    """Test if the model can simulate real-time predictions"""
    
    # Load latest model
    models_dir = config.PROJECT_ROOT / 'models'
    model_path = models_dir / 'xgboost_final_optimal_latest.pkl'
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    feature_columns = model_data['feature_columns']
    threshold = model_data['optimal_threshold']
    
    # Load one test case
    from model_training1 import load_feature_data
    df = load_feature_data()
    
    # Take one patient's data
    test_patient = df[df['case_id'] == df['case_id'].unique()[0]]
    test_patient = test_patient.sort_values('time_seconds')
    
    print(f"Testing real-time prediction for patient {test_patient['case_id'].iloc[0]}")
    print(f"Time points: {len(test_patient)}")
    print(f"Time range: {test_patient['time_seconds'].min()} to {test_patient['time_seconds'].max()} seconds")
    
    # Simulate real-time predictions
    predictions = []
    actual_labels = []
    
    for i in range(100, min(500, len(test_patient)), 10):  # Every 10 samples
        current_data = test_patient.iloc[:i]  # Data up to current time
        
        # Get features for the most recent time point
        if i < len(current_data):
            latest_features = current_data[feature_columns].iloc[-1:].copy()
            
            # Handle missing values
            for col in feature_columns:
                if latest_features[col].isna().any():
                    latest_features[col].fillna(latest_features[col].median(), inplace=True)
            
            # Make prediction
            proba = model.predict_proba(latest_features)[0, 1]
            prediction = 1 if proba >= threshold else 0
            
            predictions.append(prediction)
            actual_labels.append(current_data['label'].iloc[-1])
    
    print(f"\nReal-time simulation results:")
    print(f"Predictions made: {len(predictions)}")
    print(f"Prediction rate: {len(predictions)} predictions over {len(test_patient)} time points")
    print(f"Temporal coverage: {100 * len(predictions) / len(test_patient):.1f}%")
    
    # Check if we can make continuous predictions
    if len(predictions) > 10:
        print("✅ Model CAN make real-time predictions")
        return True
    else:
        print("❌ Model CANNOT make real-time predictions")
        return False

if __name__ == "__main__":
    test_real_time_capability()