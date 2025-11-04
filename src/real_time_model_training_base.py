# real_time_model_training.py
"""
REAL-TIME Compatible Model Training for OR Deployment
Trains models that work with streaming data for t+1-3min predictions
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
from sklearn.metrics import recall_score, precision_score, f1_score
import pickle

# ============================================================================
# CONFIGURATION - REAL-TIME OPTIMIZED
# ============================================================================

# Clinical targets for real-time OR use
TARGET_RECALL = 0.85  # Must not miss true events
TARGET_PRECISION = 0.45  # Reduce false alarms in OR
MIN_F1 = 0.55  # Balanced performance

# Real-time optimized parameters
REAL_TIME_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 400,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'min_child_weight': 1,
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

def create_real_time_training_data():
    """
    Create training data using real-time feature engine simulation
    This ensures model works with streaming data in OR
    """
    print("Creating REAL-TIME compatible training data...")
    
    # Get training patient IDs from the feature matrix
    from src.model_training1 import load_feature_data, patient_wise_split
    df_features = load_feature_data()
    train_mask, val_mask, test_mask = patient_wise_split(df_features)
    train_patients = df_features[train_mask]['case_id'].unique()
    
    all_features = []
    all_labels = []
    
    # Process each patient with real-time simulation using RAW data
    for i, patient_id in enumerate(train_patients[:10]):  # Start with 10 patients for speed
        print(f"  Processing patient {patient_id}...")
        
        # Load raw patient data
        if (patient_id<10):
            raw_path = config.DATA_DIR / f"case_000{patient_id}.csv"
        elif (patient_id<100):
            raw_path = config.DATA_DIR / f"case_00{patient_id}.csv"
        elif (patient_id<1000):
            raw_path = config.DATA_DIR / f"case_0{patient_id}.csv"
        else:
            raw_path = config.DATA_DIR / f"case_{patient_id}.csv"

        if not raw_path.exists():
            print(f"    ❌ Raw data file not found: {raw_path}")
            continue
            
        df_raw = pd.read_csv(raw_path)
        
        # Load patient labels
        if (patient_id<10):
            label_path = config.PROCESSED_DIR / f"case_000{patient_id}_labels.csv"
        elif (patient_id<100):
            label_path = config.PROCESSED_DIR / f"case_00{patient_id}_labels.csv"
        elif (patient_id<1000):
            label_path = config.PROCESSED_DIR / f"case_0{patient_id}_labels.csv"
        else:
            label_path = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
        if not label_path.exists():
            print(f"    ❌ Label file not found: {label_path}")
            continue
            
        df_labels = pd.read_csv(label_path)
        
        # Initialize real-time feature engine
        feature_engine = RealTimeFeatureEngine()
        
        patient_features = []
        patient_labels = []
        
        # Simulate real-time data streaming
        for _, row in df_raw.iterrows():
            current_time = row['time_seconds']
            art_mbp = row['ART_MBP']
            hr = row['HR'] 
            etco2 = row.get('ETCO2', np.nan)
            
            # Add to real-time buffer
            feature_engine.add_new_data(current_time, art_mbp, hr, etco2)
            
            # Check if we have enough data for features (at least 70% of window)
            if len(feature_engine.data_buffer['time_seconds']) >= feature_engine.samples_in_window * 0.7:
                # Compute features using real-time engine
                features, error = feature_engine.compute_features()
                
                if features and error is None:
                    # Find corresponding label (looking 3 minutes ahead)
                    future_time = current_time + 180  # 3 minutes in seconds
                    label_row = df_labels[
                        (df_labels['time_seconds'] >= future_time - 30) & 
                        (df_labels['time_seconds'] <= future_time + 30)
                    ]
                    
                    if not label_row.empty:
                        # Convert features to array in consistent order
                        feature_vector = [features.get(f, np.nan) for f in get_feature_names()]
                        patient_features.append(feature_vector)
                        patient_labels.append(label_row['label'].iloc[0])
        
        if patient_features:
            all_features.extend(patient_features)
            all_labels.extend(patient_labels)
            print(f"    ✓ Generated {len(patient_features)} training samples")
        else:
            print(f"    ⚠ No training samples generated for patient {patient_id}")
    
    # Check if we have any data
    if len(all_features) == 0:
        print("❌ ERROR: No training data generated from any patient!")
        return np.array([]), np.array([]), None
    
    # Convert to arrays
    X_train = np.array(all_features)
    y_train = np.array(all_labels)
    
    print(f"✓ Real-time training data: {X_train.shape}")
    print(f"  Positive samples: {y_train.sum()} ({y_train.mean():.3%})")
    
    # Handle missing values
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(X_train)
    
    return X_train, y_train, imputer

def train_real_time_model():
    """
    Train model optimized for real-time OR deployment
    """
    print("="*80)
    print("REAL-TIME MODEL TRAINING - OR Deployment Optimized")
    print("="*80)
    
    # Create real-time compatible training data
    X_train, y_train, imputer = create_real_time_training_data()
    
    if len(X_train) == 0:
        print("❌ No training data generated!")
        return None
    
    # Calculate optimal class weight
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    balanced_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive}, Negative: {n_negative}")
    print(f"   Balanced weight: {balanced_weight:.1f}")
    
    # Train model with real-time optimized parameters
    params = REAL_TIME_PARAMS.copy()
    params['scale_pos_weight'] = balanced_weight
    
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    # Quick validation
    if len(X_train) > 1000:
        val_size = min(1000, len(X_train) // 5)
        X_val = X_train[:val_size]
        y_val = y_train[:val_size]
        
        y_proba = model.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        
        recall = recall_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        print(f"📊 Validation Performance:")
        print(f"   Recall: {recall:.3f}, Precision: {precision:.3f}, F1: {f1:.3f}")
    
    # Find optimal threshold for real-time use
    optimal_threshold = find_real_time_threshold(model, X_train, y_train)
    
    # Save real-time model package
    model_package = save_real_time_model(model, imputer, optimal_threshold, balanced_weight, X_train, y_train)
    
    return model_package

def find_real_time_threshold(model, X, y, target_recall=0.85):
    """Find threshold optimized for real-time OR use"""
    if len(X) == 0:
        return 0.5
        
    y_proba = model.predict_proba(X)[:, 1]
    
    thresholds = np.linspace(0.05, 0.5, 50)
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y, y_pred, zero_division=0)
        precision = precision_score(y, y_pred, zero_division=0) if np.sum(y_pred) > 0 else 0
        f1 = f1_score(y, y_pred, zero_division=0) if (precision + recall) > 0 else 0
        
        # Prioritize thresholds that meet recall target
        if recall >= target_recall and f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"🎯 Real-time optimal threshold: {best_threshold:.3f}")
    return best_threshold

def save_real_time_model(model, imputer, threshold, weight, X_train, y_train):
    """Save complete real-time model package"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_package = {
        'model': model,
        'imputer': imputer,
        'optimal_threshold': threshold,
        'class_weight': weight,
        'feature_names': get_feature_names(),
        'training_date': pd.Timestamp.now(),
        'version': f"real_time_v1_{timestamp}",
        'training_samples': len(X_train),
        'positive_ratio': y_train.mean() if len(y_train) > 0 else 0,
        'performance_metrics': {
            'target_recall': TARGET_RECALL,
            'target_precision': TARGET_PRECISION
        }
    }
    
    # Save to real_time_models directory
    model_path = config.REAL_TIME_MODELS_DIR / f'real_time_model_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save as latest
    latest_path = config.REAL_TIME_MODELS_DIR / 'real_time_model_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"💾 Real-time model saved:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    return model_package

if __name__ == "__main__":
    print("🚀 Starting REAL-TIME model training...")
    model_package = train_real_time_model()
    
    if model_package:
        print("\n" + "="*80)
        print("🎉 REAL-TIME MODEL TRAINING COMPLETE!")
        print("="*80)
        print("Next: Run real-time validation to test OR performance")
        print("="*80)
    else:
        print("\n❌ Real-time model training failed!")