# real_time_model_training_corrected.py
"""
CLINICALLY VALID Real-Time Hypotension Prediction for OR Deployment
Corrected training pipeline with proper validation for t+3min predictions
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
# CLINICAL CONFIGURATION - REAL-TIME OPTIMIZED
# ============================================================================

# Clinical targets for OR deployment
TARGET_RECALL = 0.85    # Must not miss true events (safety first)
TARGET_PRECISION = 0.40  # Balance between detection and alarm fatigue
MIN_F1 = 0.55           # Minimum acceptable performance

# Real-time optimized parameters
REAL_TIME_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 1000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'eval_metric': 'logloss',
    'use_label_encoder': False
}

def get_feature_names():
    """Get consistent feature names for real-time model"""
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

def generate_patient_data(patient_ids, prediction_horizon=180):
    """
    Generate real-time training data for specific patients
    Uses exact temporal alignment for clinically valid predictions
    
    Args:
        patient_ids: List of patient IDs to process
        prediction_horizon: Prediction window in seconds (180 = 3 minutes)
    
    Returns:
        X: Feature matrix
        y: Label vector
        patient_info: Tracking information
    """
    all_features = []
    all_labels = []
    patient_info = []
    
    for i, patient_id in enumerate(patient_ids):
        print(f"  Processing patient {patient_id} ({i+1}/{len(patient_ids)})...")
        
        # Load raw patient data with proper zero-padding
        raw_path = get_patient_file_path(patient_id, config.DATA_DIR, "case_{}.csv")
        if not raw_path.exists():
            print(f"    ❌ Raw data file not found: {raw_path}")
            continue
            
        df_raw = pd.read_csv(raw_path)
        
        # Load patient labels
        label_path = get_patient_file_path(patient_id, config.PROCESSED_DIR, "case_{}_labels.csv")
        if not label_path.exists():
            print(f"    ❌ Label file not found: {label_path}")
            continue
            
        df_labels = pd.read_csv(label_path)
        
        # Initialize real-time feature engine for this patient
        feature_engine = RealTimeFeatureEngine()
        
        patient_features = []
        patient_labels = []
        valid_time_points = 0
        
        # Simulate real-time data streaming with EXACT temporal alignment
        for idx, row in df_raw.iterrows():
            current_time = row['time_seconds']
            art_mbp = row['ART_MBP']
            hr = row['HR'] 
            etco2 = row.get('ETCO2', np.nan)
            
            # Add to real-time buffer
            feature_engine.add_new_data(current_time, art_mbp, hr, etco2)
            
            # Check if we have enough data for features
            if len(feature_engine.data_buffer['time_seconds']) >= feature_engine.samples_in_window * 0.7:
                # Compute features using real-time engine
                features, error = feature_engine.compute_features()
                
                if features and error is None:
                    # Find EXACT label at t+3 minutes (no time window!)
                    future_time = current_time + prediction_horizon
                    label_match = df_labels[df_labels['time_seconds'] == future_time]
                    
                    if not label_match.empty:
                        # Convert features to array in consistent order
                        feature_vector = [features.get(f, np.nan) for f in get_feature_names()]
                        patient_features.append(feature_vector)
                        patient_labels.append(label_match['label'].iloc[0])
                        valid_time_points += 1
        
        if patient_features:
            all_features.extend(patient_features)
            all_labels.extend(patient_labels)
            patient_info.append({
                'patient_id': patient_id,
                'samples': len(patient_features),
                'positive_ratio': np.mean(patient_labels),
                'total_time_points': valid_time_points
            })
            print(f"    ✓ Generated {len(patient_features)} training samples "
                  f"({np.mean(patient_labels):.1%} positive)")
        else:
            print(f"    ⚠ No valid training samples for patient {patient_id}")
            patient_info.append({
                'patient_id': patient_id,
                'samples': 0,
                'positive_ratio': 0,
                'total_time_points': 0
            })
    
    return np.array(all_features), np.array(all_labels), patient_info

def get_patient_file_path(patient_id, directory, filename_pattern):
    """Get properly zero-padded file path for patient data"""
    if patient_id < 10:
        return directory / filename_pattern.format(f"000{patient_id}")
    elif patient_id < 100:
        return directory / filename_pattern.format(f"00{patient_id}")
    elif patient_id < 1000:
        return directory / filename_pattern.format(f"0{patient_id}")
    else:
        return directory / filename_pattern.format(f"{patient_id}")

def create_real_time_datasets():
    """
    Create properly validated train/validation/test datasets
    with patient-wise splitting and temporal integrity
    """
    print("Creating REAL-TIME datasets with proper validation...")
    
    # Load patient splits from original feature matrix
    from src.model_training1 import load_feature_data, patient_wise_split
    df_features = load_feature_data()
    train_mask, val_mask, test_mask = patient_wise_split(df_features)
    
    # Get patient IDs for each split
    train_patients = df_features[train_mask]['case_id'].unique()
    val_patients = df_features[val_mask]['case_id'].unique() 
    test_patients = df_features[test_mask]['case_id'].unique()
    
    print(f"📊 Patient splits:")
    print(f"   Training: {len(train_patients)} patients")
    print(f"   Validation: {len(val_patients)} patients") 
    print(f"   Test: {len(test_patients)} patients")
    
    # Generate data for each split
    print("\n🔄 Generating training data...")
    X_train, y_train, train_info = generate_patient_data(train_patients)
    
    print("\n🔄 Generating validation data...")
    X_val, y_val, val_info = generate_patient_data(val_patients)
    
    print("\n🔄 Generating test data...")
    X_test, y_test, test_info = generate_patient_data(test_patients)
    
    # Print dataset statistics
    print_dataset_stats(X_train, y_train, X_val, y_val, X_test, y_test, 
                       train_info, val_info, test_info)
    
        # Print dataset statistics
    print_dataset_stats(X_train, y_train, X_val, y_val, X_test, y_test, 
                       train_info, val_info, test_info)
    
    # 🚨 ADD THIS LINE TO SAVE THE DATA IMMEDIATELY
    save_generated_datasets(X_train, y_train, X_val, y_val, X_test, y_test, 
                          train_info, val_info, test_info)
    
    return X_train, y_train, X_val, y_val, X_test, y_test
def save_generated_datasets(X_train, y_train, X_val, y_val, X_test, y_test, train_info, val_info, test_info):
    """
    SAVE the processed datasets to avoid regenerating from scratch
    This will save HOURS of processing time!
    """
    import pickle
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = config.PROCESSED_DIR / f'real_time_datasets_{timestamp}.pkl'
    
    dataset_package = {
        'X_train': X_train,
        'y_train': y_train, 
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'train_info': train_info,
        'val_info': val_info,
        'test_info': test_info,
        'timestamp': timestamp,
        'total_samples': len(X_train) + len(X_val) + len(X_test)
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(dataset_package, f)
    
    # Also save as latest
    latest_path = config.PROCESSED_DIR / 'real_time_datasets_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(dataset_package, f)
    
    print(f"💾 DATASETS SAVED: {save_path}")
    print(f"   Total samples: {dataset_package['total_samples']:,}")
    print(f"   Training: {len(X_train):,}")
    print(f"   Validation: {len(X_val):,}") 
    print(f"   Test: {len(X_test):,}")
    
    return save_path
def load_saved_datasets(use_latest=True, specific_timestamp=None):
    """
    Load previously saved datasets to avoid regeneration
    """
    if specific_timestamp:
        load_path = config.PROCESSED_DIR / f'real_time_datasets_{specific_timestamp}.pkl'
    else:
        load_path = config.PROCESSED_DIR / 'real_time_datasets_latest.pkl'
    
    if not load_path.exists():
        print(f"❌ No saved datasets found at: {load_path}")
        return None
    
    with open(load_path, 'rb') as f:
        dataset_package = pickle.load(f)
    
    print(f"📂 LOADED SAVED DATASETS: {load_path}")
    print(f"   Total samples: {dataset_package['total_samples']:,}")
    print(f"   Saved on: {dataset_package['timestamp']}")
    
    return dataset_package
def print_dataset_stats(X_train, y_train, X_val, y_val, X_test, y_test, 
                       train_info, val_info, test_info):
    """Print comprehensive dataset statistics"""
    print("\n" + "="*60)
    print("📈 DATASET STATISTICS")
    print("="*60)
    
    # Training set stats
    train_patients_with_data = sum(1 for info in train_info if info['samples'] > 0)
    train_positive_ratio = y_train.mean() if len(y_train) > 0 else 0
    
    print(f"🏋️  TRAINING SET:")
    print(f"   Patients with data: {train_patients_with_data}/{len(train_info)}")
    print(f"   Total samples: {len(X_train):,}")
    print(f"   Positive ratio: {train_positive_ratio:.3%}")
    
    # Validation set stats  
    val_patients_with_data = sum(1 for info in val_info if info['samples'] > 0)
    val_positive_ratio = y_val.mean() if len(y_val) > 0 else 0
    
    print(f"\n📊 VALIDATION SET:")
    print(f"   Patients with data: {val_patients_with_data}/{len(val_info)}")
    print(f"   Total samples: {len(X_val):,}")
    print(f"   Positive ratio: {val_positive_ratio:.3%}")
    
    # Test set stats
    test_patients_with_data = sum(1 for info in test_info if info['samples'] > 0)
    test_positive_ratio = y_test.mean() if len(y_test) > 0 else 0
    
    print(f"\n🧪 TEST SET:")
    print(f"   Patients with data: {test_patients_with_data}/{len(test_info)}")
    print(f"   Total samples: {len(X_test):,}")
    print(f"   Positive ratio: {test_positive_ratio:.3%}")

def train_real_time_model():
    """
    Train clinically validated real-time hypotension prediction model
    """
    print("="*80)
    print("🏥 CLINICAL REAL-TIME HYPOTENSION PREDICTION TRAINING")
    print("="*80)
    
    # Create properly validated datasets
        # Try to load saved datasets first, otherwise generate new ones
    saved_data = load_saved_datasets()
    
    if saved_data is not None:
        print("🎯 USING SAVED DATASETS - Skipping regeneration!")
        X_train = saved_data['X_train']
        y_train = saved_data['y_train']
        X_val = saved_data['X_val'] 
        y_val = saved_data['y_val']
        X_test = saved_data['X_test']
        y_test = saved_data['y_test']
        train_info = saved_data['train_info']
        val_info = saved_data['val_info']
        test_info = saved_data['test_info']
        
        # Print stats from loaded data
        print_dataset_stats(X_train, y_train, X_val, y_val, X_test, y_test,
                          train_info, val_info, test_info)
    else:
        print("🔄 No saved datasets found - generating from scratch...")
        # Create properly validated datasets
        X_train, y_train, X_val, y_val, X_test, y_test = create_real_time_datasets()
    
    # Check if we have sufficient data
    if len(X_train) == 0 or len(X_val) == 0:
        print("❌ INSUFFICIENT DATA: Need both training and validation data")
        return None
    
    print(f"\n🎯 Starting model training...")
    print(f"   Training samples: {len(X_train):,}")
    print(f"   Validation samples: {len(X_val):,}")
    print(f"   Test samples: {len(X_test):,}")
    
    # Handle missing values
    print("🔄 Imputing missing values...")
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_test_imputed = imputer.transform(X_test) if len(X_test) > 0 else None
    
    # Calculate class weights for imbalance
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    balanced_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Balanced weight: {balanced_weight:.2f}")
    
    # Train model with proper early stopping (XGBoost version compatibility fix)
    print("\n🤖 Training XGBoost with early stopping...")
    params = REAL_TIME_PARAMS.copy()
    params['scale_pos_weight'] = balanced_weight

    # FIXED: Add early_stopping_rounds to constructor for newer XGBoost versions
    params['early_stopping_rounds'] = 50
    params['eval_metric'] = "logloss"

    # Initialize model with all parameters including early stopping
    model = xgb.XGBClassifier(**params)

    # FIXED: Remove early_stopping_rounds from fit() method
    model.fit(
        X_train_imputed, y_train,
        eval_set=[(X_val_imputed, y_val)],
        verbose=True
    )
    
    print("✓ Model training completed with early stopping")
    
    # Validate on validation set
    print("\n📊 VALIDATION PERFORMANCE:")
    val_performance = evaluate_model(model, X_val_imputed, y_val, "Validation")
    
    # Find optimal threshold for clinical use
    print("\n🎯 Finding optimal clinical threshold...")
    optimal_threshold = find_clinical_threshold(
        model, X_val_imputed, y_val, 
        target_recall=TARGET_RECALL,
        min_precision=TARGET_PRECISION
    )
    
    # Evaluate with optimal threshold
    print(f"\n🔧 Performance with optimal threshold ({optimal_threshold:.3f}):")
    val_performance_optimal = evaluate_model(
        model, X_val_imputed, y_val, "Validation", 
        threshold=optimal_threshold
    )
    
    # Final test set evaluation (if available)
    if X_test_imputed is not None and len(y_test) > 0:
        print("\n🧪 FINAL TEST SET PERFORMANCE:")
        test_performance = evaluate_model(
            model, X_test_imputed, y_test, "Test",
            threshold=optimal_threshold
        )
    else:
        test_performance = None
        print("\n⚠️  No test data available for final evaluation")
    
    # Save complete model package
    model_package = save_clinical_model(
        model, imputer, optimal_threshold, balanced_weight,
        X_train_imputed, y_train, X_val_imputed, y_val, X_test_imputed, y_test,
        val_performance_optimal, test_performance
    )
    
    # Print clinical readiness assessment
    assess_clinical_readiness(val_performance_optimal, test_performance)
    
    return model_package

def evaluate_model(model, X, y, dataset_name, threshold=0.5):
    """
    Comprehensive model evaluation with clinical metrics
    """
    if len(X) == 0:
        return None
    
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    recall = recall_score(y, y_pred, zero_division=0)
    precision = precision_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    
    # Additional metrics
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    
    print(f"   {dataset_name} Metrics:")
    print(f"     → Recall (Sensitivity): {recall:.3f}")
    print(f"     → Precision: {precision:.3f}")
    print(f"     → F1-Score: {f1:.3f}")
    print(f"     → Specificity: {specificity:.3f}")
    print(f"     → NPV: {npv:.3f}")
    print(f"     → Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    
    return {
        'recall': recall,
        'precision': precision, 
        'f1': f1,
        'specificity': specificity,
        'npv': npv,
        'confusion_matrix': [tp, fp, fn, tn]
    }

def find_clinical_threshold(model, X_val, y_val, target_recall=0.85, min_precision=0.35):
    """
    Find threshold that meets clinical requirements:
    - High recall (don't miss events) 
    - Reasonable precision (limit false alarms)
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    
    thresholds = np.linspace(0.1, 0.5, 100)
    best_f1 = 0
    best_threshold = 0.5
    candidate_thresholds = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        # Prioritize thresholds that meet clinical targets
        if recall >= target_recall and precision >= min_precision:
            candidate_thresholds.append((threshold, f1, recall, precision))
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    if candidate_thresholds:
        print(f"   Found {len(candidate_thresholds)} thresholds meeting clinical targets")
        # Sort by F1 score and pick the best
        candidate_thresholds.sort(key=lambda x: x[1], reverse=True)
        best_threshold = candidate_thresholds[0][0]
        print(f"   Best candidate: threshold={best_threshold:.3f}, "
              f"recall={candidate_thresholds[0][2]:.3f}, "
              f"precision={candidate_thresholds[0][3]:.3f}")
    else:
        print("   ⚠️  No threshold meets both recall and precision targets")
        print("   Using threshold with highest F1 score that meets recall target")
        # Fallback: find threshold that meets recall target with highest F1
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_val, y_pred, zero_division=0)
            precision = precision_score(y_val, y_pred, zero_division=0)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            
            if recall >= target_recall and f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    return best_threshold

def save_clinical_model(model, imputer, threshold, weight, 
                       X_train, y_train, X_val, y_val, X_test, y_test,
                       val_performance, test_performance):
    """Save complete clinical model package with full documentation"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': threshold,
        'class_weight': weight,
        'feature_names': get_feature_names(),
        'training_date': pd.Timestamp.now(),
        'version': f"clinical_real_time_v1_{timestamp}",
        
        # Dataset info
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test) if X_test is not None else 0,
        'positive_ratio_training': y_train.mean() if len(y_train) > 0 else 0,
        'positive_ratio_validation': y_val.mean() if len(y_val) > 0 else 0,
        'positive_ratio_test': y_test.mean() if len(y_test) > 0 else 0,
        
        # Performance
        'validation_performance': val_performance,
        'test_performance': test_performance,
        
        # Clinical targets
        'clinical_targets': {
            'target_recall': TARGET_RECALL,
            'target_precision': TARGET_PRECISION,
            'min_f1': MIN_F1
        },
        
        # Model parameters
        'model_parameters': REAL_TIME_PARAMS
    }
    
    # Save model package
    model_path = config.REAL_TIME_MODELS_DIR / f'clinical_real_time_model_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save as latest
    latest_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 Clinical model saved:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    # Save detailed documentation
    save_clinical_documentation(model_package, model_path)
    
    return model_package

def save_clinical_documentation(model_package, model_path):
    """Save comprehensive clinical documentation - CORRECTED"""
    doc_content = f"""
CLINICAL REAL-TIME HYPOTENSION PREDICTION MODEL
================================================

Model Version: {model_package['version']}
Training Date: {model_package['training_date']}
Model Path: {model_path}

CLINICAL SPECIFICATIONS:
------------------------
- Prediction Target: Hypotension events 3 minutes ahead
- Clinical Priority: High Recall (don't miss events)
- Alarm Fatigue Management: Balanced Precision
- Target Recall: ≥ {TARGET_RECALL}
- Target Precision: ≥ {TARGET_PRECISION}

DATASET INFORMATION:
-------------------
- Training Patients: {model_package['training_samples']} samples
- Validation Patients: {model_package['validation_samples']} samples  
- Test Patients: {model_package['test_samples']} samples
- Positive Class Ratio: {model_package['positive_ratio_training']:.3%}

MODEL ARCHITECTURE:
------------------
- Algorithm: XGBoost (optimized for clinical time series)
- Features: {len(model_package['feature_names'])} real-time vital sign features
- Optimal Threshold: {model_package['optimal_threshold']:.3f}
- Class Weight: {model_package['class_weight']:.2f}

VALIDATION PERFORMANCE:
----------------------
Recall: {model_package['validation_performance']['recall']:.3f}
Precision: {model_package['validation_performance']['precision']:.3f}
F1-Score: {model_package['validation_performance']['f1']:.3f}
Specificity: {model_package['validation_performance']['specificity']:.3f}

{"TEST PERFORMANCE:" if model_package['test_performance'] else "NO TEST PERFORMANCE:"}
{"Recall: " + f"{model_package['test_performance']['recall']:.3f}" if model_package['test_performance'] else "N/A"}
{"Precision: " + f"{model_package['test_performance']['precision']:.3f}" if model_package['test_performance'] else "N/A"} 
{"F1-Score: " + f"{model_package['test_performance']['f1']:.3f}" if model_package['test_performance'] else "N/A"}

CLINICAL READINESS ASSESSMENT:
-----------------------------
{"✅ MEETS CLINICAL TARGETS" if model_package['validation_performance']['recall'] >= TARGET_RECALL and model_package['validation_performance']['f1'] >= MIN_F1 else "❌ DOES NOT MEET CLINICAL TARGETS"}

DEPLOYMENT RECOMMENDATIONS:
--------------------------
1. Real-time validation required before OR deployment
2. Monitor false positive rates in initial deployment
3. Clinical oversight recommended for first 50 cases
4. Regular model performance monitoring required

FEATURES USED:
--------------
""" + "\n".join(['- ' + f for f in model_package['feature_names']])
    
    doc_path = config.DOCUMENTATION_DIR / f'clinical_model_documentation_{model_package["version"]}.txt'
    with open(doc_path, 'w') as f:
        f.write(doc_content)
    
    # Also save as JSON for programmatic access
    json_path = config.DOCUMENTATION_DIR / f'clinical_model_metrics_{model_package["version"]}.json'
    with open(json_path, 'w') as f:
        json.dump({
            'validation_performance': model_package['validation_performance'],
            'test_performance': model_package['test_performance'],
            'clinical_targets_met': (
                model_package['validation_performance']['recall'] >= TARGET_RECALL and
                model_package['validation_performance']['f1'] >= MIN_F1
            )
        }, f, indent=2)
    
    print(f"📝 Clinical documentation saved:")
    print(f"   Documentation: {doc_path}")
    print(f"   Metrics: {json_path}")

def assess_clinical_readiness(val_performance, test_performance):
    """Assess if model is ready for clinical deployment"""
    print("\n" + "="*80)
    print("🏥 CLINICAL READINESS ASSESSMENT")
    print("="*80)
    
    meets_recall = val_performance['recall'] >= TARGET_RECALL
    meets_f1 = val_performance['f1'] >= MIN_F1
    precision_acceptable = val_performance['precision'] >= TARGET_PRECISION
    
    print(f"📋 Clinical Targets:")
    print(f"   Recall ≥ {TARGET_RECALL}: {val_performance['recall']:.3f} {'✅' if meets_recall else '❌'}")
    print(f"   F1 ≥ {MIN_F1}: {val_performance['f1']:.3f} {'✅' if meets_f1 else '❌'}")
    print(f"   Precision ≥ {TARGET_PRECISION}: {val_performance['precision']:.3f} {'✅' if precision_acceptable else '⚠️'}")
    
    if meets_recall and meets_f1:
        print("\n🎉 CLINICAL READINESS: ✅ APPROVED")
        print("   Model meets safety and performance requirements for OR testing")
    else:
        print("\n⚠️ CLINICAL READINESS: NEEDS IMPROVEMENT")
        if not meets_recall:
            print("   - Recall below safety threshold - risk of missed events")
        if not meets_f1:
            print("   - Overall performance below acceptable level")
    
    if test_performance:
        print(f"\n🧪 Test Set Performance:")
        print(f"   Recall: {test_performance['recall']:.3f}")
        print(f"   Precision: {test_performance['precision']:.3f}")
        print(f"   F1: {test_performance['f1']:.3f}")

if __name__ == "__main__":
    print("🚀 Starting CLINICAL REAL-TIME model training...")
    
    try:
        model_package = train_real_time_model()
        
        if model_package:
            print("\n" + "="*80)
            print("✅ CLINICAL MODEL TRAINING COMPLETED SUCCESSFULLY!")
            print("="*80)
            print("Next steps:")
            print("1. Run real-time validation simulation")
            print("2. Conduct clinical review of performance metrics") 
            print("3. Deploy to OR testing environment with monitoring")
            print("="*80)
        else:
            print("\n❌ Clinical model training failed!")
            
    except Exception as e:
        print(f"\n💥 CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()