# retrain_ultra_conservative.py
"""
ULTRA-CONSERVATIVE Retraining with Enhanced Features
Uses aggressive regularization and enhanced features to reduce false alarms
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
from real_time_improved_fe import ImprovedRealTimeFeatureEngine, get_enhanced_feature_names

# Model imports
import xgboost as xgb
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
from sklearn.impute import SimpleImputer
import pickle

# ============================================================================
# ULTRA-CONSERVATIVE PARAMETERS
# ============================================================================

# Extremely conservative to minimize false alarms
ULTRA_CONSERVATIVE_PARAMS = {
    'max_depth': 3,           # Very shallow trees
    'learning_rate': 0.01,    # Very slow learning
    'n_estimators': 1000,     # More trees with slow learning
    'subsample': 0.6,         # Aggressive subsampling
    'colsample_bytree': 0.6,  # Aggressive column sampling
    'min_child_weight': 15,   # Require strong evidence
    'reg_alpha': 2.0,         # Very strong L1 regularization
    'reg_lambda': 3.0,        # Very strong L2 regularization
    'random_state': 42,
    'eval_metric': 'logloss',
    'use_label_encoder': False
}

def regenerate_data_with_enhanced_features(patient_ids):
    """Regenerate training data with enhanced features - FIXED VERSION"""
    print("🔄 Regenerating data with enhanced features...")
    
    all_features = []
    all_labels = []
    
    for i, patient_id in enumerate(patient_ids):
        print(f"  Processing patient {patient_id} ({i+1}/{len(patient_ids)})...")
        
        # Load processed patient data
        from real_time_model_training_corrected1 import get_patient_file_path
        raw_path = get_patient_file_path(patient_id, config.DATA_DIR, "case_{}.csv")
        label_path = get_patient_file_path(patient_id, config.PROCESSED_DIR, "case_{}_labels.csv")
        
        if not raw_path.exists() or not label_path.exists():
            continue
            
        df_raw = pd.read_csv(raw_path)
        df_labels = pd.read_csv(label_path)
        
        # Initialize ENHANCED feature engine
        feature_engine = ImprovedRealTimeFeatureEngine()
        
        patient_features = []
        patient_labels = []
        
        # Generate enhanced features
        for idx, row in df_raw.iterrows():
            current_time = row['time_seconds']
            art_mbp = row['ART_MBP']
            hr = row['HR'] 
            etco2 = row.get('ETCO2', np.nan)
            
            feature_engine.add_new_data(current_time, art_mbp, hr, etco2)
            
            if len(feature_engine.data_buffer['time_seconds']) >= feature_engine.samples_in_window * 0.7:
                features, error = feature_engine.compute_enhanced_features()
                
                if features and error is None:
                    future_time = current_time + 180  # 3 minutes
                    label_match = df_labels[df_labels['time_seconds'] == future_time]
                    
                    if not label_match.empty:
                        feature_vector = [features.get(f, np.nan) for f in get_enhanced_feature_names()]
                        patient_features.append(feature_vector)
                        patient_labels.append(label_match['label'].iloc[0])
        
        if patient_features:
            all_features.extend(patient_features)
            all_labels.extend(patient_labels)
            print(f"    ✓ Generated {len(patient_features)} enhanced samples")
    
    return np.array(all_features), np.array(all_labels)

def retrain_ultra_conservative():
    """Retrain with ultra-conservative parameters and enhanced features"""
    print("🔄 ULTRA-CONSERVATIVE RETRAINING WITH ENHANCED FEATURES")
    print("="*80)
    print("Goal: Drastically reduce false alarms while maintaining safety")
    print("Key changes:")
    print("  • Enhanced feature engineering (48 features → ~50% more)")
    print("  • Ultra-conservative parameters")
    print("  • Very shallow trees (max_depth=3)")
    print("  • Extreme regularization")
    print("  • Slow learning rate (0.01)")
    print("="*80)
    
    # Load patient splits
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found!")
        return None
    
    # Get patient IDs for regeneration
    train_patients = [info['patient_id'] for info in saved_data['train_info'] if info['samples'] > 0]
    val_patients = [info['patient_id'] for info in saved_data['val_info'] if info['samples'] > 0]
    
    print(f"📊 Regenerating data for {len(train_patients)} training patients...")
    
    # Regenerate with enhanced features (just training set for speed)
    X_train, y_train = regenerate_data_with_enhanced_features(train_patients[:50])  # Limit for speed
    
    # REGENERATE validation data with enhanced features to match dimensions
    print(f"📊 Regenerating validation data with enhanced features...")
    val_patients = [info['patient_id'] for info in saved_data['val_info'] if info['samples'] > 0]
    X_val, y_val = regenerate_data_with_enhanced_features(val_patients[:20])  # Limit for speed
    
    print(f"📊 Enhanced dataset:")
    print(f"   Training: {len(X_train):,} samples")
    print(f"   Validation: {len(X_val):,} samples")
    print(f"   Positive ratio: {y_train.mean():.3%}")
    
    if len(X_train) == 0:
        print("❌ No training data generated!")
        return None
    
    # Handle missing values
    print("🔄 Imputing missing values...")
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    
    # Use VERY conservative class weighting
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    ultra_conservative_weight = max(1.0, n_negative / (n_positive * 3))  # Very conservative
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Ultra-conservative weight: {ultra_conservative_weight:.2f}")
    
    # Train with ULTRA-CONSERVATIVE parameters
    print("\n🤖 Training with ultra-conservative parameters...")
    params = ULTRA_CONSERVATIVE_PARAMS.copy()
    params['scale_pos_weight'] = ultra_conservative_weight
    params['early_stopping_rounds'] = 100  # More patience
    params['eval_metric'] = "logloss"

    model = xgb.XGBClassifier(**params)

    model.fit(
        X_train_imputed, y_train,
        eval_set=[(X_val_imputed, y_val)],
        verbose=True
    )
    
    print("✓ Model training completed")
    
    # Find threshold with EXTREME focus on reducing false alarms
    print("\n🎯 Finding ultra-conservative threshold...")
    y_proba = model.predict_proba(X_val_imputed)[:, 1]
    
    thresholds = np.linspace(0.3, 0.8, 100)  # Higher threshold range
    best_threshold = 0.5
    best_score = -1
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        
        # Calculate alerts per hour
        positive_rate = y_pred.mean()
        alerts_per_hour = positive_rate * (3600 / 5)
        
        # Score: prioritize low alerts/hour with reasonable recall
        if alerts_per_hour <= 15:  # Very strict alert limit
            score = recall * 0.7 + precision * 0.3  # Weight recall more
            if score > best_score and recall >= 0.75:  # Minimum safety
                best_score = score
                best_threshold = threshold
    
    # Evaluate with chosen threshold
    print(f"\n🔧 Performance with threshold {best_threshold:.3f}:")
    y_pred = (y_proba >= best_threshold).astype(int)
    recall = recall_score(y_val, y_pred, zero_division=0)
    precision = precision_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    positive_rate = y_pred.mean()
    alerts_per_hour = positive_rate * (3600 / 5)
    
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    
    print(f"   Validation Metrics:")
    print(f"     → Recall: {recall:.3f}")
    print(f"     → Precision: {precision:.3f}")
    print(f"     → F1-Score: {f1:.3f}")
    print(f"     → Alerts/hour: {alerts_per_hour:.1f}")
    print(f"     → Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    
    # Save ultra-conservative model
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': best_threshold,
        'class_weight': ultra_conservative_weight,
        'feature_names': get_enhanced_feature_names(),
        'training_date': pd.Timestamp.now(),
        'version': f"clinical_real_time_ultra_conservative_{timestamp}",
        
        # Dataset info
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'positive_ratio_training': y_train.mean(),
        'positive_ratio_validation': y_val.mean(),
        
        # Performance
        'validation_performance': {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour
        },
        
        # Model parameters
        'model_parameters': ULTRA_CONSERVATIVE_PARAMS,
        'retraining_notes': 'Ultra-conservative with enhanced features'
    }
    
    # Save model package
    model_path = config.REAL_TIME_MODELS_DIR / f'clinical_real_time_model_ultra_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save as latest
    latest_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 ULTRA-CONSERVATIVE MODEL SAVED:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    # Clinical assessment
    print(f"\n🧪 CLINICAL ASSESSMENT:")
    if recall >= 0.80 and alerts_per_hour <= 15:
        print("   ✅ POTENTIALLY USABLE - Meets relaxed safety")
    else:
        print("   ❌ STILL NEEDS IMPROVEMENT")
    
    print(f"   Recall: {'✅ ≥0.80' if recall >= 0.80 else '❌ <0.80'} ({recall:.3f})")
    print(f"   Alerts/hour: {'✅ ≤15' if alerts_per_hour <= 15 else '❌ >15'} ({alerts_per_hour:.1f})")
    print(f"   Precision: {precision:.3f}")
    
    return model_package

if __name__ == "__main__":
    print("🚀 STARTING ULTRA-CONSERVATIVE RETRAINING")
    
    try:
        model_package = retrain_ultra_conservative()
        
        if model_package:
            print("\n" + "="*80)
            print("✅ ULTRA-CONSERVATIVE RETRAINING COMPLETED!")
            print("="*80)
            print("Next steps:")
            print("1. Run validation on new patients:")
            print("   python src/real_time_validation.py")
            print("2. If this doesn't work, we need fundamental algorithm changes")
            print("="*80)
        else:
            print("\n❌ Ultra-conservative retraining failed!")
            
    except Exception as e:
        print(f"\n💥 ERROR: {e}")
        import traceback
        traceback.print_exc()