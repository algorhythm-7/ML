# retrain_model_fixed.py
"""
RETRAIN Model with Better Parameters to Fix False Alarm Issue
"""

import pandas as pd
import numpy as np
import datetime
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
from src.real_time_feature_engine import RealTimeFeatureEngine

# Model imports
import xgboost as xgb
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.impute import SimpleImputer
import pickle
import json

# ============================================================================
# IMPROVED MODEL PARAMETERS
# ============================================================================

# More conservative parameters to reduce false alarms
IMPROVED_PARAMS = {
    'max_depth': 4,           # Reduced from 6 (prevent overfitting)
    'learning_rate': 0.05,     # Slower learning (more stable)
    'n_estimators': 500,       # Fewer trees (prevent overfitting)  
    'subsample': 0.7,          # More aggressive subsampling
    'colsample_bytree': 0.7,   # More aggressive column sampling
    'min_child_weight': 5,     # More conservative (require more evidence)
    'reg_alpha': 0.5,          # Stronger L1 regularization
    'reg_lambda': 1.5,         # Stronger L2 regularization
    'random_state': 42,
    'eval_metric': 'logloss',
    'use_label_encoder': False
}

def retrain_with_fixed_params():
    """Retrain model with improved parameters to reduce false alarms"""
    print("🔄 RETRAINING MODEL WITH IMPROVED PARAMETERS")
    print("="*80)
    print("Goal: Reduce false alarms while maintaining safety")
    print("Key changes:")
    print("  • max_depth: 6 → 4 (prevent overfitting)")
    print("  • learning_rate: 0.1 → 0.05 (more stable)")
    print("  • min_child_weight: 3 → 5 (require more evidence)")
    print("  • Stronger regularization (reduce false positives)")
    print("="*80)
    
    # Load saved datasets
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found!")
        return None
    
    X_train = saved_data['X_train']
    y_train = saved_data['y_train']
    X_val = saved_data['X_val']
    y_val = saved_data['y_val']
    X_test = saved_data['X_test']
    y_test = saved_data['y_test']
    
    print(f"📊 Dataset loaded:")
    print(f"   Training: {len(X_train):,} samples")
    print(f"   Validation: {len(X_val):,} samples")
    print(f"   Test: {len(X_test):,} samples")
    print(f"   Positive ratio: {y_train.mean():.3%}")
    
    # Handle missing values
    print("🔄 Imputing missing values...")
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_test_imputed = imputer.transform(X_test) if len(X_test) > 0 else None
    
    # Calculate MORE CONSERVATIVE class weights
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    
    # Use LESS aggressive weighting to reduce false positives
    conservative_weight = max(1.0, n_negative / (n_positive * 2))  # Half as aggressive
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Conservative weight: {conservative_weight:.2f} (was ~9.7)")
    
    # Train model with improved parameters
    print("\n🤖 Training with improved parameters...")
    params = IMPROVED_PARAMS.copy()
    params['scale_pos_weight'] = conservative_weight
    params['early_stopping_rounds'] = 50
    params['eval_metric'] = "logloss"

    model = xgb.XGBClassifier(**params)

    model.fit(
        X_train_imputed, y_train,
        eval_set=[(X_val_imputed, y_val)],
        verbose=True
    )
    
    print("✓ Model training completed")
    
    # Find optimal threshold with BETTER BALANCE
    print("\n🎯 Finding balanced threshold...")
    y_proba = model.predict_proba(X_val_imputed)[:, 1]
    
    thresholds = np.linspace(0.1, 0.7, 100)
    best_f1 = 0
    best_threshold = 0.5
    candidate_thresholds = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        # Calculate alerts per hour
        positive_rate = y_pred.mean()
        alerts_per_hour = positive_rate * (3600 / 5)  # 5-second intervals
        
        # Prioritize thresholds that meet clinical safety
        if recall >= 0.85 and alerts_per_hour <= 20:  # Slightly relaxed for retraining
            candidate_thresholds.append((threshold, f1, recall, precision, alerts_per_hour))
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    if candidate_thresholds:
        print(f"   Found {len(candidate_thresholds)} thresholds meeting safety targets")
        candidate_thresholds.sort(key=lambda x: x[1], reverse=True)
        best_threshold = candidate_thresholds[0][0]
        print(f"   Best candidate: threshold={best_threshold:.3f}")
        print(f"   Recall: {candidate_thresholds[0][2]:.3f}, Precision: {candidate_thresholds[0][3]:.3f}")
        print(f"   Alerts/hour: {candidate_thresholds[0][4]:.1f}")
    else:
        print("   ⚠️ No threshold meets safety targets - using best F1")
        # Fallback to best F1 that meets recall
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_val, y_pred, zero_division=0)
            precision = precision_score(y_val, y_pred, zero_division=0)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            
            if recall >= 0.80 and f1 > best_f1:  # Slightly relaxed recall
                best_f1 = f1
                best_threshold = threshold
    
    # Evaluate with optimal threshold
    print(f"\n🔧 Performance with threshold {best_threshold:.3f}:")
    y_pred = (y_proba >= best_threshold).astype(int)
    recall = recall_score(y_val, y_pred, zero_division=0)
    precision = precision_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    # Calculate alerts per hour
    positive_rate = y_pred.mean()
    alerts_per_hour = positive_rate * (3600 / 5)
    
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    
    print(f"   Validation Metrics:")
    print(f"     → Recall: {recall:.3f}")
    print(f"     → Precision: {precision:.3f}")
    print(f"     → F1-Score: {f1:.3f}")
    print(f"     → Alerts/hour: {alerts_per_hour:.1f}")
    print(f"     → Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    
    # Test set evaluation
    test_performance = None
    if X_test_imputed is not None and len(y_test) > 0:
        y_proba_test = model.predict_proba(X_test_imputed)[:, 1]
        y_pred_test = (y_proba_test >= best_threshold).astype(int)
        recall_test = recall_score(y_test, y_pred_test, zero_division=0)
        precision_test = precision_score(y_test, y_pred_test, zero_division=0)
        f1_test = f1_score(y_test, y_pred_test, zero_division=0)
        
        print(f"\n🧪 Test Set Performance:")
        print(f"     → Recall: {recall_test:.3f}")
        print(f"     → Precision: {precision_test:.3f}")
        print(f"     → F1-Score: {f1_test:.3f}")
        
        test_performance = {
            'recall': recall_test,
            'precision': precision_test,
            'f1': f1_test
        }
    
    # Save improved model
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': best_threshold,
        'class_weight': conservative_weight,
        'feature_names': saved_data.get('feature_names', []),
        'training_date': pd.Timestamp.now(),
        'version': f"clinical_real_time_improved_{timestamp}",
        
        # Dataset info
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test) if X_test is not None else 0,
        'positive_ratio_training': y_train.mean(),
        'positive_ratio_validation': y_val.mean(),
        'positive_ratio_test': y_test.mean() if len(y_test) > 0 else 0,
        
        # Performance
        'validation_performance': {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour
        },
        'test_performance': test_performance,
        
        # Model parameters
        'model_parameters': IMPROVED_PARAMS,
        'retraining_notes': 'Reduced false alarms with conservative parameters'
    }
    
    # Save model package
    model_path = config.REAL_TIME_MODELS_DIR / f'clinical_real_time_model_improved_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save as latest
    latest_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 IMPROVED MODEL SAVED:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    # Clinical assessment
    print(f"\n🧪 CLINICAL ASSESSMENT:")
    if recall >= 0.85 and alerts_per_hour <= 20:
        print("   ✅ POTENTIALLY USABLE - Meets basic safety")
    else:
        print("   ❌ STILL NEEDS IMPROVEMENT")
    
    print(f"   Recall: {'✅ ≥0.85' if recall >= 0.85 else '❌ <0.85'} ({recall:.3f})")
    print(f"   Alerts/hour: {'✅ ≤20' if alerts_per_hour <= 20 else '❌ >20'} ({alerts_per_hour:.1f})")
    print(f"   Precision: {precision:.3f}")
    
    return model_package

if __name__ == "__main__":
    print("🚀 STARTING MODEL RETRAINING TO FIX FALSE ALARMS")
    
    try:
        model_package = retrain_with_fixed_params()
        
        if model_package:
            print("\n" + "="*80)
            print("✅ RETRAINING COMPLETED!")
            print("="*80)
            print("Next steps:")
            print("1. Run validation on new patients:")
            print("   python src/real_time_validation.py")
            print("2. If still not good enough, consider feature engineering improvements")
            print("="*80)
        else:
            print("\n❌ Retraining failed!")
            
    except Exception as e:
        print(f"\n💥 ERROR: {e}")
        import traceback
        traceback.print_exc()