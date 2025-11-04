# real_time_lightgbm_training.py
"""
LIGHTGBM Implementation for Real-Time Hypotension Prediction
Faster training, better performance, and handles imbalanced data well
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
import lightgbm as lgb
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer
import pickle
import json

# ============================================================================
# LIGHTGBM OPTIMIZED PARAMETERS
# ============================================================================

LIGHTGBM_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42,
    'max_depth': -1,  # No limit
    'min_data_in_leaf': 20,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'scale_pos_weight': 1.0,  # Will be set dynamically
}

def regenerate_complete_dataset():
    """
    Regenerate COMPLETE dataset using ALL available patients
    Uses enhanced features for maximum predictive power
    """
    print("🔄 Regenerating COMPLETE dataset with enhanced features...")
    
    # Load patient splits from original dataset
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found!")
        return None, None, None, None, None, None
    
    # Get ALL patient IDs (not just a subset)
    train_patients = [info['patient_id'] for info in saved_data['train_info'] if info['samples'] > 0]
    val_patients = [info['patient_id'] for info in saved_data['val_info'] if info['samples'] > 0]
    test_patients = [info['patient_id'] for info in saved_data['test_info'] if info['samples'] > 0]
    
    print(f"📊 Using ALL available patients:")
    print(f"   Training: {len(train_patients)} patients")
    print(f"   Validation: {len(val_patients)} patients")
    print(f"   Test: {len(test_patients)} patients")
    
    # Regenerate training data with ALL training patients
    print(f"\n🔄 Generating training data ({len(train_patients)} patients)...")
    X_train, y_train = regenerate_data_with_enhanced_features(train_patients)
    
    # Regenerate validation data with ALL validation patients
    print(f"🔄 Generating validation data ({len(val_patients)} patients)...")
    X_val, y_val = regenerate_data_with_enhanced_features(val_patients)
    
    # Regenerate test data with ALL test patients
    print(f"🔄 Generating test data ({len(test_patients)} patients)...")
    X_test, y_test = regenerate_data_with_enhanced_features(test_patients)
    
    print(f"\n📈 COMPLETE Dataset Statistics:")
    print(f"   Training: {len(X_train):,} samples ({y_train.mean():.2%} positive)")
    print(f"   Validation: {len(X_val):,} samples ({y_val.mean():.2%} positive)")
    print(f"   Test: {len(X_test):,} samples ({y_test.mean():.2%} positive)")
    print(f"   Total: {len(X_train) + len(X_val) + len(X_test):,} samples")
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def regenerate_data_with_enhanced_features(patient_ids):
    """
    Regenerate data with enhanced features for given patient IDs
    """
    all_features = []
    all_labels = []
    
    for i, patient_id in enumerate(patient_ids):
        if i % 10 == 0:  # Progress update every 10 patients
            print(f"    Progress: {i}/{len(patient_ids)} patients...")
        
        # Load patient data
        from real_time_model_training_corrected1 import get_patient_file_path
        raw_path = get_patient_file_path(patient_id, config.DATA_DIR, "case_{}.csv")
        label_path = get_patient_file_path(patient_id, config.PROCESSED_DIR, "case_{}_labels.csv")
        
        if not raw_path.exists() or not label_path.exists():
            continue
            
        df_raw = pd.read_csv(raw_path)
        df_labels = pd.read_csv(label_path)
        
        # Initialize enhanced feature engine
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
    
    return np.array(all_features), np.array(all_labels)

def train_lightgbm_model():
    """
    Train LightGBM model with enhanced features and complete dataset
    """
    print("="*80)
    print("🚀 LIGHTGBM TRAINING - Enhanced Features & Complete Dataset")
    print("="*80)
    print("Key advantages:")
    print("  • Uses ALL 250 patients (not just 50)")
    print("  • Enhanced features (45 predictive features)")
    print("  • LightGBM - faster training, better performance")
    print("  • Optimized for imbalanced data")
    print("="*80)
    
    # Regenerate COMPLETE dataset
    X_train, y_train, X_val, y_val, X_test, y_test = regenerate_complete_dataset()
    
    if X_train is None or len(X_train) == 0:
        print("❌ No training data generated!")
        return None
    
    # Handle missing values
    print("\n🔄 Imputing missing values...")
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_test_imputed = imputer.transform(X_test) if X_test is not None else None
    
    # Calculate optimal class weight
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    balanced_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Balanced weight: {balanced_weight:.2f}")
    
    # Update LightGBM parameters with balanced weight
    params = LIGHTGBM_PARAMS.copy()
    params['scale_pos_weight'] = balanced_weight
    
    # Create LightGBM datasets
    print("\n🤖 Training LightGBM model...")
    train_data = lgb.Dataset(X_train_imputed, label=y_train)
    val_data = lgb.Dataset(X_val_imputed, label=y_val, reference=train_data)
    
    # Train with early stopping
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100)
        ]
    )
    
    print("✓ LightGBM training completed")
    
    # Evaluate on validation set
    print("\n📊 VALIDATION PERFORMANCE:")
    y_proba_val = model.predict(X_val_imputed)
    val_performance = evaluate_lightgbm_model(y_proba_val, y_val, "Validation")
    
    # Find optimal clinical threshold
    print("\n🎯 Finding optimal clinical threshold...")
    optimal_threshold = find_optimal_threshold_lightgbm(y_proba_val, y_val)
    
    # Evaluate with optimal threshold
    print(f"\n🔧 Performance with optimal threshold ({optimal_threshold:.3f}):")
    val_performance_optimal = evaluate_lightgbm_model(
        y_proba_val, y_val, "Validation", threshold=optimal_threshold
    )
    
    # Test set evaluation
    if X_test_imputed is not None and len(y_test) > 0:
        print("\n🧪 TEST SET PERFORMANCE:")
        y_proba_test = model.predict(X_test_imputed)
        test_performance = evaluate_lightgbm_model(
            y_proba_test, y_test, "Test", threshold=optimal_threshold
        )
    else:
        test_performance = None
    
    # Save LightGBM model package
    model_package = save_lightgbm_model(
        model, imputer, optimal_threshold, balanced_weight,
        X_train_imputed, y_train, X_val_imputed, y_val, 
        val_performance_optimal, test_performance
    )
    
    # Clinical assessment
    assess_lightgbm_performance(val_performance_optimal, test_performance)
    
    return model_package

def evaluate_lightgbm_model(y_proba, y_true, dataset_name, threshold=0.5):
    """Comprehensive evaluation for LightGBM predictions"""
    y_pred = (y_proba >= threshold).astype(int)
    
    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba)
    
    # Additional metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    # Calculate alerts per hour (assuming 5-second intervals)
    positive_rate = y_pred.mean()
    alerts_per_hour = positive_rate * (3600 / 5)
    
    print(f"   {dataset_name} Metrics:")
    print(f"     → Recall: {recall:.3f}")
    print(f"     → Precision: {precision:.3f}")
    print(f"     → F1-Score: {f1:.3f}")
    print(f"     → AUC: {auc:.3f}")
    print(f"     → Specificity: {specificity:.3f}")
    print(f"     → Alerts/hour: {alerts_per_hour:.1f}")
    print(f"     → Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    
    return {
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'auc': auc,
        'specificity': specificity,
        'npv': npv,
        'alerts_per_hour': alerts_per_hour,
        'confusion_matrix': [tp, fp, fn, tn]
    }

def find_optimal_threshold_lightgbm(y_proba, y_true, target_recall=0.85, min_precision=0.35):
    """Find optimal threshold for LightGBM predictions"""
    thresholds = np.linspace(0.1, 0.7, 100)
    best_f1 = 0
    best_threshold = 0.5
    candidate_thresholds = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Calculate alerts per hour
        positive_rate = y_pred.mean()
        alerts_per_hour = positive_rate * (3600 / 5)
        
        # Prioritize clinical safety with reasonable alert rate
        if recall >= target_recall and alerts_per_hour <= 20:
            candidate_thresholds.append((threshold, f1, recall, precision, alerts_per_hour))
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    if candidate_thresholds:
        candidate_thresholds.sort(key=lambda x: x[1], reverse=True)
        best_threshold = candidate_thresholds[0][0]
        print(f"   Found {len(candidate_thresholds)} thresholds meeting clinical targets")
        print(f"   Best: threshold={best_threshold:.3f}, recall={candidate_thresholds[0][2]:.3f}, "
              f"precision={candidate_thresholds[0][3]:.3f}, alerts/hour={candidate_thresholds[0][4]:.1f}")
    else:
        print("   ⚠ No threshold meets both recall and alert rate targets")
        print("   Using threshold with highest F1 that meets recall target")
        # Fallback strategy
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            if recall >= target_recall and f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    return best_threshold

def save_lightgbm_model(model, imputer, threshold, weight, 
                       X_train, y_train, X_val, y_val,
                       val_performance, test_performance):
    """Save complete LightGBM model package"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': threshold,
        'class_weight': weight,
        'feature_names': get_enhanced_feature_names(),
        'training_date': pd.Timestamp.now(),
        'version': f"lightgbm_enhanced_{timestamp}",
        
        # Dataset info
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'positive_ratio_training': y_train.mean() if len(y_train) > 0 else 0,
        'positive_ratio_validation': y_val.mean() if len(y_val) > 0 else 0,
        
        # Performance
        'validation_performance': val_performance,
        'test_performance': test_performance,
        
        # Model parameters
        'model_parameters': LIGHTGBM_PARAMS,
        'model_type': 'LightGBM'
    }
    
    # Save model package
    model_path = config.REAL_TIME_MODELS_DIR / f'lightgbm_model_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save as latest
    latest_path = config.REAL_TIME_MODELS_DIR / 'lightgbm_model_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 LightGBM MODEL SAVED:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    # Save documentation
    save_lightgbm_documentation(model_package, model_path)
    
    return model_package

def save_lightgbm_documentation(model_package, model_path):
    """Save LightGBM model documentation - FIXED UNICODE"""
    # Remove emojis for Windows compatibility
    status = "MEETS CLINICAL TARGETS" if model_package['validation_performance']['recall'] >= 0.85 and model_package['validation_performance']['alerts_per_hour'] <= 20 else "NEEDS IMPROVEMENT"
    
    doc_content = f"""
LIGHTGBM HYPOTENSION PREDICTION MODEL
======================================

Model Version: {model_package['version']}
Training Date: {model_package['training_date']}

PERFORMANCE SUMMARY:
-------------------
Recall: {model_package['validation_performance']['recall']:.3f}
Precision: {model_package['validation_performance']['precision']:.3f}
F1-Score: {model_package['validation_performance']['f1']:.3f}
Alerts/Hour: {model_package['validation_performance']['alerts_per_hour']:.1f}

CLINICAL ASSESSMENT: {status}
"""

    doc_path = config.DOCUMENTATION_DIR / f'lightgbm_documentation_{model_package["version"]}.txt'
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(doc_content)
    
    print(f"📝 Documentation saved: {doc_path}")

def assess_lightgbm_performance(val_performance, test_performance):
    """Assess LightGBM model clinical readiness"""
    print("\n" + "="*80)
    print("🏥 LIGHTGBM CLINICAL READINESS ASSESSMENT")
    print("="*80)
    
    recall = val_performance['recall']
    precision = val_performance['precision']
    alerts_per_hour = val_performance['alerts_per_hour']
    
    meets_recall = recall >= 0.85
    meets_alerts = alerts_per_hour <= 20
    meets_precision = precision >= 0.35
    
    print(f"📋 Clinical Targets:")
    print(f"   Recall ≥ 0.85: {recall:.3f} {'✅' if meets_recall else '❌'}")
    print(f"   Alerts/Hour ≤ 20: {alerts_per_hour:.1f} {'✅' if meets_alerts else '❌'}")
    print(f"   Precision ≥ 0.35: {precision:.3f} {'✅' if meets_precision else '⚠️'}")
    
    if meets_recall and meets_alerts:
        print("\n🎉 CLINICAL READINESS: ✅ APPROVED")
        print("   Model meets safety and practicality requirements!")
    else:
        print("\n⚠️ CLINICAL READINESS: NEEDS IMPROVEMENT")
        if not meets_recall:
            print("   - Recall below safety threshold")
        if not meets_alerts:
            print("   - Alert rate too high for clinical use")
    
    if test_performance:
        print(f"\n🧪 Test Set Confirmation:")
        print(f"   Recall: {test_performance['recall']:.3f}")
        print(f"   Precision: {test_performance['precision']:.3f}")
        print(f"   Alerts/Hour: {test_performance['alerts_per_hour']:.1f}")

if __name__ == "__main__":
    print("🚀 STARTING LIGHTGBM TRAINING WITH COMPLETE DATASET")
    
    try:
        model_package = train_lightgbm_model()
        
        if model_package:
            print("\n" + "="*80)
            print("✅ LIGHTGBM TRAINING COMPLETED SUCCESSFULLY!")
            print("="*80)
            print("Next steps:")
            print("1. Run real-time validation to test OR performance")
            print("2. Compare with previous XGBoost models")
            print("3. Prepare final model for presentation")
            print("="*80)
        else:
            print("\n❌ LightGBM training failed!")
            
    except Exception as e:
        print(f"\n💥 ERROR: {e}")
        import traceback
        traceback.print_exc()