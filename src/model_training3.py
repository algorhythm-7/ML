"""
XGBoost Model Training - BALANCED CLINICAL VERSION
Optimizes for both recall AND precision - avoids alarm fatigue

Key Changes:
1. Reasonable class weight (8-12 instead of 20)
2. F1-score optimization for thresholds
3. Balanced hyperparameter tuning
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

# Model imports
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, average_precision_score
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURATION - BALANCED APPROACH
# ============================================================================

# Clinical targets - BALANCED
TARGET_RECALL = 0.85  # Good safety, not extreme
TARGET_PRECISION = 0.40  # Reduce false alarms
MIN_F1 = 0.55  # Balanced performance

# Reasonable class weighting
SCALE_POS_WEIGHT_RANGE = [8, 10, 12]  # Balanced, not extreme

# Balanced hyperparameter grid
PARAM_GRID = {
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.15],
    'n_estimators': [200, 400, 600],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.1, 0.5],
    'reg_lambda': [1, 1.5, 2]
}

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42
CV_FOLDS = 5

# ============================================================================
# BALANCED THRESHOLD OPTIMIZATION
# ============================================================================

def find_balanced_threshold(model, X_val, y_val, target_recall=0.85):
    """
    Find threshold that balances recall and precision
    Optimizes for F1-score with recall constraint
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    
    thresholds = np.linspace(0.05, 0.95, 100)
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred) if np.sum(y_pred) > 0 else 0
        f1 = f1_score(y_val, y_pred) if (precision + recall) > 0 else 0
        
        # Only consider thresholds meeting minimum recall
        if recall >= target_recall:
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                best_metrics = {
                    'threshold': threshold,
                    'recall': recall,
                    'precision': precision,
                    'f1': f1,
                    'specificity': recall_score(1-y_val, 1-y_pred)
                }
    
    # If no threshold meets recall target, use best F1 overall
    if best_f1 == 0:
        print("⚠ No threshold meets recall target, using best F1 overall")
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            f1 = f1_score(y_val, y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                recall = recall_score(y_val, y_pred)
                precision = precision_score(y_val, y_pred) if np.sum(y_pred) > 0 else 0
                best_metrics = {
                    'threshold': threshold,
                    'recall': recall,
                    'precision': precision,
                    'f1': f1,
                    'specificity': recall_score(1-y_val, 1-y_pred)
                }
    
    print(f"🎯 Balanced threshold: {best_metrics['threshold']:.3f}")
    print(f"   Recall: {best_metrics['recall']:.3f}, Precision: {best_metrics['precision']:.3f}")
    print(f"   F1-score: {best_metrics['f1']:.3f}, Specificity: {best_metrics['specificity']:.3f}")
    
    return best_threshold, best_metrics

# ============================================================================
# MAIN TRAINING - BALANCED APPROACH
# ============================================================================

def main():
    """
    Balanced training pipeline - optimizes for clinical utility, not just safety
    """
    print("="*80)
    print("XGBOOST BALANCED TRAINING - Clinical Utility Focus")
    print("Optimizing recall AND precision to avoid alarm fatigue")
    print("="*80)
    
    # Load data (same as before)
    # Load data (same as before)
    from model_training1 import load_feature_data, patient_wise_split, prepare_features

# Use the patient_wise_split from THIS file, not imported one
    df = load_feature_data()
    train_mask, val_mask, test_mask = patient_wise_split(df)  # Only 3 values returned
    
    # Prepare features
    exclude_cols = ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']
    feature_columns = [col for col in df.columns if col not in exclude_cols]
    
    X_train, y_train = prepare_features(df[train_mask], feature_columns)
    X_val, y_val = prepare_features(df[val_mask], feature_columns)
    X_test, y_test = prepare_features(df[test_mask], feature_columns)
    
    # Calculate reasonable class weight
    n_negative = len(y_train) - y_train.sum()
    n_positive = y_train.sum()
    balanced_weight = n_negative / n_positive
    
    print(f"📊 Class distribution:")
    print(f"   Positive: {n_positive:,}, Negative: {n_negative:,}")
    print(f"   Balanced weight: {balanced_weight:.1f}")
    
    # Try multiple reasonable weights
    best_f1 = 0
    best_model = None
    best_weight = balanced_weight
    
    for weight in [balanced_weight, balanced_weight * 1.2, balanced_weight * 1.5]:
        print(f"\n🧪 Testing weight: {weight:.1f}")
        
        # Train model
        model = xgb.XGBClassifier(
            scale_pos_weight=weight,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False,
            **{k: v[0] for k, v in PARAM_GRID.items()}  # Use first params for quick test
        )
        
        model.fit(X_train, y_train)
        
        # Find balanced threshold
        threshold, metrics = find_balanced_threshold(model, X_val, y_val, TARGET_RECALL)
        
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_model = model
            best_weight = weight
            best_metrics = metrics
    
    print(f"\n🎉 Best weight: {best_weight:.1f}")
    print(f"   Best F1: {best_metrics['f1']:.3f}")
    print(f"   Recall: {best_metrics['recall']:.3f}, Precision: {best_metrics['precision']:.3f}")
    
    # Final evaluation on test set
    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_metrics['threshold']).astype(int)
    
    test_recall = recall_score(y_test, y_pred)
    test_precision = precision_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred)
    
    print(f"\n📊 TEST SET PERFORMANCE:")
    print(f"   Recall: {test_recall:.3f}")
    print(f"   Precision: {test_precision:.3f}")
    print(f"   F1-score: {test_f1:.3f}")
    
    # Clinical utility assessment
    if test_recall >= 0.85 and test_precision >= 0.35:
        print("🎉 CLINICALLY USEFUL: Good balance of safety and practicality")
    elif test_recall >= 0.90:
        print("✅ CLINICALLY SAFE: Excellent recall but many false alarms")
    else:
        print("⚠ NEEDS IMPROVEMENT: Consider feature engineering or different approach")

if __name__ == "__main__":
    main()