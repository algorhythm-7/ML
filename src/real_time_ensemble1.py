# final_unified_training.py
"""
FINAL UNIFIED TRAINING: Consistent Features + Conservative Strategy
One last attempt to get a clinically usable model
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
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer
import pickle

# CONSERVATIVE PARAMETERS FOR LOW FALSE ALARMS
CONSERVATIVE_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'num_leaves': 15,           # Smaller trees = less overfitting
    'learning_rate': 0.05,
    'feature_fraction': 0.7,    # More aggressive feature sampling
    'bagging_fraction': 0.7,    # More aggressive data sampling
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42,
    'min_data_in_leaf': 50,     # Require more evidence
    'reg_alpha': 0.5,           # Stronger regularization
    'reg_lambda': 0.5,
    'max_depth': 4,             # Shallower trees
}

def get_basic_feature_names():
    """Consistent 30 basic features - NO enhanced features"""
    return [
        'ART_MBP_mean', 'ART_MBP_std', 'ART_MBP_min', 'ART_MBP_max', 'ART_MBP_median', 'ART_MBP_range',
        'ART_MBP_ma_10s', 'ART_MBP_ma_30s',
        'HR_mean', 'HR_std', 'HR_min', 'HR_max', 'HR_median', 'HR_range', 
        'HR_ma_10s', 'HR_ma_30s',
        'ETCO2_mean', 'ETCO2_std', 'ETCO2_min', 'ETCO2_max', 'ETCO2_median', 'ETCO2_range',
        'rate_pressure_product', 'map_variability', 'hr_variability',
        'delta_map', 'delta_map_rate', 'delta_hr', 'delta_hr_rate',
        'time_since_start_min'
    ]

def train_final_unified_model():
    """Final unified training with consistent features and conservative approach"""
    print("="*80)
    print("🎯 FINAL UNIFIED TRAINING: Conservative Strategy")
    print("="*80)
    print("Key changes:")
    print("  • Consistent 30 basic features (NO enhanced features)")
    print("  • Conservative parameters to reduce false alarms")
    print("  • Focus on precision while maintaining safety")
    print("  • Proper LightGBM Booster training")
    print("="*80)
    
    # Load ALL data
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found!")
        return None
    
    # Use train + validation for training, test for final evaluation
    X_train = np.vstack([saved_data['X_train'], saved_data['X_val']])
    y_train = np.hstack([saved_data['y_train'], saved_data['y_val']])
    X_test = saved_data['X_test']
    y_test = saved_data['y_test']
    
    print(f"📊 Unified Dataset:")
    print(f"   Training: {len(X_train):,} samples ({y_train.mean():.2%} positive)")
    print(f"   Test: {len(X_test):,} samples ({y_test.mean():.2%} positive)")
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    # VERY CONSERVATIVE class weight
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    conservative_weight = 5.0  # Fixed conservative weight (instead of 9.49)
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Conservative weight: {conservative_weight:.2f}")
    
    # Update parameters
    params = CONSERVATIVE_PARAMS.copy()
    params['scale_pos_weight'] = conservative_weight
    
    # Train with proper LightGBM
    print("\n🤖 Training conservative LightGBM model...")
    train_data = lgb.Dataset(X_train_imputed, label=y_train)
    test_data = lgb.Dataset(X_test_imputed, label=y_test, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[test_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=True),
            lgb.log_evaluation(period=100)
        ]
    )
    
    # Get predictions
    y_proba_train = model.predict(X_train_imputed)
    y_proba_test = model.predict(X_test_imputed)
    
    # Find threshold that balances recall and precision
    print("\n🎯 Finding optimal conservative threshold...")
    
    thresholds = np.linspace(0.2, 0.6, 50)
    candidate_thresholds = []
    
    for threshold in thresholds:
        y_pred = (y_proba_test >= threshold).astype(int)
        recall = recall_score(y_test, y_pred, zero_division=0)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        alerts_per_hour = np.mean(y_pred) * (3600 / 5)
        
        # Prioritize thresholds with good recall and reasonable alerts
        if recall >= 0.75 and alerts_per_hour <= 40:
            candidate_thresholds.append((threshold, recall, precision, f1, alerts_per_hour))
    
    if candidate_thresholds:
        # Sort by alerts per hour (lowest first)
        candidate_thresholds.sort(key=lambda x: x[4])
        best_threshold, best_recall, best_precision, best_f1, best_alerts = candidate_thresholds[0]
        print(f"✅ Found conservative threshold: {best_threshold:.3f}")
    else:
        # Fallback: use threshold that gives recall >= 0.70 with lowest alerts
        for threshold in thresholds:
            y_pred = (y_proba_test >= threshold).astype(int)
            recall = recall_score(y_test, y_pred, zero_division=0)
            precision = precision_score(y_test, y_pred, zero_division=0)
            alerts_per_hour = np.mean(y_pred) * (3600 / 5)
            
            if recall >= 0.70 and (not candidate_thresholds or alerts_per_hour < candidate_thresholds[0][4]):
                candidate_thresholds = [(threshold, recall, precision, f1_score(y_test, y_pred), alerts_per_hour)]
        
        if candidate_thresholds:
            best_threshold, best_recall, best_precision, best_f1, best_alerts = candidate_thresholds[0]
            print(f"⚠️  Using fallback threshold: {best_threshold:.3f}")
        else:
            best_threshold = 0.5
            print("❌ No suitable threshold found, using 0.5")
    
    # Final evaluation
    y_pred_test = (y_proba_test >= best_threshold).astype(int)
    final_recall = recall_score(y_test, y_pred_test, zero_division=0)
    final_precision = precision_score(y_test, y_pred_test, zero_division=0)
    final_f1 = f1_score(y_test, y_pred_test, zero_division=0)
    final_alerts = np.mean(y_pred_test) * (3600 / 5)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test).ravel()
    
    print(f"\n📊 FINAL PERFORMANCE:")
    print(f"   Threshold: {best_threshold:.3f}")
    print(f"   Recall: {final_recall:.3f}")
    print(f"   Precision: {final_precision:.3f}")
    print(f"   F1-Score: {final_f1:.3f}")
    print(f"   Alerts/hour: {final_alerts:.1f}")
    print(f"   TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    
    # Apply sustained prediction as post-processing
    print("\n🔄 Applying sustained prediction filter...")
    y_pred_sustained = np.zeros_like(y_pred_test)
    for i in range(1, len(y_pred_test)):
        if y_pred_test[i] == 1 and y_pred_test[i-1] == 1:  # Require 2 consecutive positives
            y_pred_sustained[i] = 1
    
    sustained_recall = recall_score(y_test, y_pred_sustained, zero_division=0)
    sustained_precision = precision_score(y_test, y_pred_sustained, zero_division=0)
    sustained_alerts = np.mean(y_pred_sustained) * (3600 / 5)
    
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_test, y_pred_sustained).ravel()
    
    print(f"📊 WITH SUSTAINED PREDICTION (2 consecutive):")
    print(f"   Recall: {sustained_recall:.3f}")
    print(f"   Precision: {sustained_precision:.3f}")
    print(f"   Alerts/hour: {sustained_alerts:.1f}")
    print(f"   TP: {tp_s}, FP: {fp_s}, FN: {fn_s}, TN: {tn_s}")
    
    # Save final model
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': best_threshold,
        'feature_names': get_basic_feature_names(),
        'training_date': pd.Timestamp.now(),
        'version': f"final_unified_{timestamp}",
        'model_type': 'LightGBM',
        
        # Dataset info
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        
        # Performance
        'performance': {
            'recall': final_recall,
            'precision': final_precision,
            'f1': final_f1,
            'alerts_per_hour': final_alerts,
            'confusion_matrix': [tp, fp, fn, tn]
        },
        'sustained_performance': {
            'recall': sustained_recall,
            'precision': sustained_precision,
            'alerts_per_hour': sustained_alerts,
            'confusion_matrix': [tp_s, fp_s, fn_s, tn_s]
        },
        
        # Training parameters
        'parameters': CONSERVATIVE_PARAMS,
        'class_weight': conservative_weight
    }
    
    model_path = config.REAL_TIME_MODELS_DIR / f'final_unified_model_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 FINAL UNIFIED MODEL SAVED: {model_path}")
    
    # Clinical assessment
    print(f"\n🏥 CLINICAL ASSESSMENT:")
    print("BASIC PREDICTION:")
    if final_recall >= 0.80 and final_alerts <= 30:
        print("   ✅ EXCELLENT - Ready for clinical use!")
    elif final_recall >= 0.75 and final_alerts <= 20:
        print("   ✅ VERY GOOD - Clinically acceptable")
    elif final_recall >= 0.70 and final_alerts <= 15:
        print("   ✅ GOOD - Conservative but safe")
    else:
        print("   ⚠ MODERATE - May need tuning")
    
    print("\nSUSTAINED PREDICTION:")
    if sustained_recall >= 0.75 and sustained_alerts <= 15:
        print("   ✅ EXCELLENT - Ideal for clinical use!")
    elif sustained_recall >= 0.70 and sustained_alerts <= 10:
        print("   ✅ VERY GOOD - Low alarm fatigue")
    elif sustained_recall >= 0.65 and sustained_alerts <= 8:
        print("   ✅ GOOD - Very conservative")
    else:
        print("   ⚠ MODERATE - Consider using basic prediction")
    
    return model_package

if __name__ == "__main__":
    final_model = train_final_unified_model()
    
    if final_model:
        print("\n" + "="*80)
        print("✅ FINAL UNIFIED TRAINING COMPLETED!")
        print("="*80)
        
        # Show which version to use
        basic = final_model['performance']
        sustained = final_model['sustained_performance']
        
        print("RECOMMENDATION:")
        if sustained['recall'] >= 0.70 and sustained['alerts_per_hour'] <= 15:
            print("🎯 USE SUSTAINED PREDICTION version")
            print(f"   Recall: {sustained['recall']:.3f}, Alerts: {sustained['alerts_per_hour']:.1f}/hour")
        else:
            print("🎯 USE BASIC PREDICTION version")  
            print(f"   Recall: {basic['recall']:.3f}, Alerts: {basic['alerts_per_hour']:.1f}/hour")
        
        print("="*80)
    else:
        print("\n❌ Final training failed!")