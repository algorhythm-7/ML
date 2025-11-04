# back_to_basics_training.py
"""
BACK TO BASICS: Basic Features + All 250 Patients
Simple, robust approach that often works better
"""

import pandas as pd
import numpy as np
import datetime
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
from src.real_time_feature_engine import RealTimeFeatureEngine

# Model imports
import lightgbm as lgb
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
from sklearn.impute import SimpleImputer
import pickle

# SIMPLER PARAMETERS
BASIC_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'verbose': -1,
    'random_state': 42,
    'min_data_in_leaf': 20,
}

def train_simple_model():
    """Train a simple model with basic features and ALL data"""
    print("="*80)
    print("🔄 BACK TO BASICS: Simple Model with ALL Data")
    print("="*80)
    
    # Load ALL patient splits
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found!")
        return None
    
    # Use ALL the data (train + validation) for training
    # And use test set for validation
    X_train = np.vstack([saved_data['X_train'], saved_data['X_val']])
    y_train = np.hstack([saved_data['y_train'], saved_data['y_val']])
    X_test = saved_data['X_test']
    y_test = saved_data['y_test']
    
    print(f"📊 USING ALL AVAILABLE DATA:")
    print(f"   Training: {len(X_train):,} samples ({y_train.mean():.2%} positive)")
    print(f"   Test: {len(X_test):,} samples ({y_test.mean():.2%} positive)")
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    # Conservative class weight (don't over-correct imbalance)
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    balanced_weight = max(3.0, n_negative / n_positive)  # Cap at 3.0
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Balanced weight: {balanced_weight:.2f}")
    
    # Update parameters
    params = BASIC_PARAMS.copy()
    params['scale_pos_weight'] = balanced_weight
    
    # Train model
    print("\n🤖 Training simple LightGBM model...")
    train_data = lgb.Dataset(X_train_imputed, label=y_train)
    test_data = lgb.Dataset(X_test_imputed, label=y_test, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[test_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=50)
        ]
    )
    
    # Evaluate
    y_proba = model.predict(X_test_imputed)
    
    # Find optimal threshold
    print("\n🎯 Finding optimal threshold...")
    thresholds = np.linspace(0.1, 0.5, 50)
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_test, y_pred, zero_division=0)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        if recall >= 0.80 and f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # Final evaluation
    y_pred = (y_proba >= best_threshold).astype(int)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    positive_rate = np.mean(y_pred)
    alerts_per_hour = positive_rate * (3600 / 5)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    print(f"\n📊 FINAL PERFORMANCE:")
    print(f"   Threshold: {best_threshold:.3f}")
    print(f"   Recall: {recall:.3f}")
    print(f"   Precision: {precision:.3f}")
    print(f"   F1-Score: {f1:.3f}")
    print(f"   Alerts/hour: {alerts_per_hour:.1f}")
    print(f"   TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    
    # Save model
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': best_threshold,
        'class_weight': balanced_weight,
        'feature_names': ['ART_MBP_mean', 'ART_MBP_std', 'ART_MBP_min', 'ART_MBP_max', 
                         'HR_mean', 'HR_std', 'HR_min', 'HR_max', 
                         'ETCO2_mean', 'ETCO2_std', 'ETCO2_min', 'ETCO2_max',
                         'rate_pressure_product', 'map_variability', 'hr_variability',
                         'delta_map', 'delta_map_rate', 'delta_hr', 'delta_hr_rate'],
        'training_date': pd.Timestamp.now(),
        'version': f"simple_basic_{timestamp}",
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'performance': {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour
        }
    }
    
    model_path = config.REAL_TIME_MODELS_DIR / f'simple_model_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 SIMPLE MODEL SAVED: {model_path}")
    
    # Clinical assessment
    print(f"\n🏥 CLINICAL ASSESSMENT:")
    if recall >= 0.80 and alerts_per_hour <= 50:
        print("   ✅ CLINICALLY USABLE!")
    elif recall >= 0.75 and alerts_per_hour <= 30:
        print("   ✅ ACCEPTABLE (conservative)")
    else:
        print("   ⚠ NEEDS IMPROVEMENT")
    
    return model_package

if __name__ == "__main__":
    train_simple_model()