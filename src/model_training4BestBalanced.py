"""
FINAL MODEL TRAINING - Combined Approach
1. Uses tuned hyperparameters from original model
2. Applies optimal class weight (10.6)
3. Includes threshold tuning for best precision-recall balance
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
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
import pickle
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION - OPTIMAL PARAMETERS
# ============================================================================

# Your optimal weight from testing
OPTIMAL_WEIGHT = 10.6

# Tuned hyperparameters from your original model (model_training1)
TUNED_HYPERPARAMETERS = {
    'max_depth': 7,
    'learning_rate': 0.1,
    'n_estimators': 500,
    'subsample': 0.9,
    'colsample_bytree': 1.0,
    'min_child_weight': 1,
    'random_state': 42,
    'eval_metric': 'logloss',
    'use_label_encoder': False
}

# Clinical targets
MIN_RECALL = 0.80  # Minimum safety threshold
TARGET_PRECISION = 0.40  # Target for clinical usability

# ============================================================================
# DATA LOADING
# ============================================================================

def load_and_split_data():
    """Load data with consistent patient-wise split"""
    from model_training1 import load_feature_data, patient_wise_split, prepare_features
    
    df = load_feature_data()
    train_mask, val_mask, test_mask = patient_wise_split(df)
    
    # Prepare features
    exclude_cols = ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']
    feature_columns = [col for col in df.columns if col not in exclude_cols]
    
    X_train, y_train = prepare_features(df[train_mask], feature_columns)
    X_val, y_val = prepare_features(df[val_mask], feature_columns)
    X_test, y_test = prepare_features(df[test_mask], feature_columns)
    
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_columns

# ============================================================================
# MODEL TRAINING WITH OPTIMAL SETTINGS
# ============================================================================

def train_final_model():
    """
    Train final model with optimal weight AND tuned hyperparameters
    """
    print("="*80)
    print("XGB MODEL TRAINING 3rd Try - Optimal Weight + Tuned Hyperparameters")
    print("Combining best of both approaches")
    print("="*80)
    
    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test, feature_columns = load_and_split_data()
    
    print(f"📊 Training data: {X_train.shape}")
    print(f"🎯 Using optimal weight: {OPTIMAL_WEIGHT}")
    print(f"🔧 Using tuned hyperparameters from original model")
    
    # Create final model with optimal settings
    final_params = TUNED_HYPERPARAMETERS.copy()
    final_params['scale_pos_weight'] = OPTIMAL_WEIGHT
    
    print(f"\n🚀 Training final model...")
    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X_train, y_train)
    
    # Find optimal threshold on validation set
    print(f"\n🎯 Finding optimal threshold...")
    optimal_threshold, val_metrics = find_optimal_threshold(final_model, X_val, y_val)
    
    # Evaluate on test set
    y_proba_test = final_model.predict_proba(X_test)[:, 1]
    y_pred_test = (y_proba_test >= optimal_threshold).astype(int)
    
    test_recall = recall_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)
    test_auc = roc_auc_score(y_test, y_proba_test)
    
    print(f"\n📊 FINAL TEST PERFORMANCE:")
    print(f"   Recall: {test_recall:.3f}")
    print(f"   Precision: {test_precision:.3f}")
    print(f"   F1-score: {test_f1:.3f}")
    print(f"   AUC: {test_auc:.3f}")
    print(f"   Optimal Threshold: {optimal_threshold:.3f}")
    
    # Save the final model
    models_dir = config.PROJECT_ROOT / 'models'
    models_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_data = {
        'model': final_model,
        'feature_columns': feature_columns,
        'optimal_threshold': optimal_threshold,
        'optimal_weight': OPTIMAL_WEIGHT,
        'tuned_hyperparameters': TUNED_HYPERPARAMETERS,
        'training_date': pd.Timestamp.now(),
        'version': f"final_optimal_{timestamp}",
        'performance_metrics': {
            'val_recall': val_metrics['recall'],
            'val_precision': val_metrics['precision'],
            'val_f1': val_metrics['f1'],
            'test_recall': test_recall,
            'test_precision': test_precision,
            'test_f1': test_f1,
            'test_auc': test_auc
        },
        'training_approach': 'Combined: Tuned hyperparameters + optimal weight + threshold tuning'
    }
    
    # Save versioned model
    model_path = models_dir / f'xgboost_final_optimal_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save as latest
    latest_path = models_dir / 'xgboost_final_optimal_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n💾 FINAL MODEL SAVED:")
    print(f"   Versioned: {model_path}")
    print(f"   Latest: {latest_path}")
    
    # Feature importance
    importance_scores = final_model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': importance_scores
    }).sort_values('importance', ascending=False)
    
    print(f"\n🔍 TOP 10 FEATURES:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"   {i+1:2d}. {row['feature']}: {row['importance']:.4f}")
    
    # Clinical assessment
    print(f"\n🏥 CLINICAL ASSESSMENT:")
    if test_recall >= 0.85 and test_precision >= 0.40:
        print("   ✅ EXCELLENT: Great balance of safety and precision")
    elif test_recall >= 0.80:
        print("   ✅ GOOD: Clinically safe with reasonable precision")
        print(f"   ⚠ Precision: {test_precision:.3f} ({1-test_precision:.1%} false alarms)")
    else:
        print("   ⚠ NEEDS IMPROVEMENT: Recall below safety threshold")
    
    print("="*80)
    
    return model_path

def find_optimal_threshold(model, X_val, y_val):
    """
    Find threshold that balances recall and precision
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    
    thresholds = np.linspace(0.1, 0.9, 100)
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred) if np.sum(y_pred) > 0 else 0
        f1 = f1_score(y_val, y_pred)
        
        # Prefer thresholds that meet minimum recall
        if recall >= MIN_RECALL:
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                best_metrics = {
                    'threshold': threshold,
                    'recall': recall,
                    'precision': precision,
                    'f1': f1
                }
    
    # If no threshold meets minimum recall, use best F1 overall
    if best_f1 == 0:
        print("⚠ No threshold meets minimum recall, using best F1 overall")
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
                    'f1': f1
                }
    
    print(f"   Optimal threshold: {best_metrics['threshold']:.3f}")
    print(f"   Validation Recall: {best_metrics['recall']:.3f}")
    print(f"   Validation Precision: {best_metrics['precision']:.3f}")
    print(f"   Validation F1: {best_metrics['f1']:.3f}")
    
    return best_threshold, best_metrics

# ============================================================================
# COMPARISON WITH PREVIOUS MODELS
# ============================================================================

def compare_with_previous_models():
    """
    Compare final model with previous versions
    """
    print("\n" + "="*80)
    print("COMPARISON WITH PREVIOUS MODELS")
    print("="*80)
    
    models_dir = config.PROJECT_ROOT / 'models'
    
    # Load original model
    original_path = models_dir / 'xgboost_baseline_latest.pkl'
    if original_path.exists():
        with open(original_path, 'rb') as f:
            original_data = pickle.load(f)
        
        print(f"📊 ORIGINAL MODEL (model_training1):")
        print(f"   Recall: {original_data['performance_metrics']['test_recall']:.3f}")
        print(f"   Precision: {original_data['performance_metrics']['test_precision']:.3f}")
        print(f"   F1: {original_data['performance_metrics']['test_f1']:.3f}")
    
    # Load balanced model
    balanced_path = models_dir / 'xgboost_best_balanced_latest.pkl'
    if balanced_path.exists():
        with open(balanced_path, 'rb') as f:
            balanced_data = pickle.load(f)
        
        print(f"📊 BALANCED MODEL (weight=10.6, untuned):")
        print(f"   Recall: {balanced_data['performance_metrics']['test_recall']:.3f}")
        print(f"   Precision: {balanced_data['performance_metrics']['test_precision']:.3f}")
        print(f"   F1: {balanced_data['performance_metrics']['test_f1']:.3f}")
    
    print(f"\n🎯 FINAL XGB MODEL GOALS:")
    print(f"   Target Recall: ≥ {MIN_RECALL}")
    print(f"   Target Precision: ≥ {TARGET_PRECISION}")
    print(f"   Approach: Tuned hyperparameters + optimal weight")

if __name__ == "__main__":
    # Train and save final model
    final_model_path = train_final_model()
    
    # Compare with previous models
    compare_with_previous_models()
    
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("1. Run evaluation.py for comprehensive analysis")
    print("2. Run SHAP analysis for model interpretability")
    print("3. Consider clinical validation")
    print("="*80)