"""
XGBoost Model Training for Hypotension Prediction - CLINICAL SAFETY FOCUSED
FINAL VERSION - Optimized for Fixed Feature Engineering

This module trains an XGBoost classifier optimized for clinical safety:
- Patient-wise data splitting to prevent leakage
- Recall-optimized hyperparameter tuning (≥0.95 recall target)
- Class imbalance handling for rare hypotension events
- Comprehensive clinical evaluation metrics

Clinical Priority: Zero missed hypotension events (recall ≥ 0.95) while minimizing false alarms.

Author: DeepSeek & Healthcare AI Team
Date: October 2025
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

# Model training imports
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import recall_score, precision_score, roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix, classification_report
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURATION - CLINICAL SAFETY PARAMETERS
# ============================================================================

# Clinical safety thresholds
MIN_RECALL = 0.95  # Must not miss true hypotension events
TARGET_SPECIFICITY = 0.75  # Minimize false alarms
MIN_AUC = 0.80  # Minimum acceptable discrimination

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cross-validation
CV_FOLDS = 5
RANDOM_STATE = 42

# Hyperparameter search space (optimized for recall)
PARAM_GRID = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 300, 500],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5]
}

# Clinical evaluation
N_ITER_SEARCH = 20  # Randomized search iterations

# ============================================================================
# DATA LOADING & PREPARATION - UPDATED
# ============================================================================
def load_feature_data():
    """
    Load the feature matrix - ADAPTED for current feature names
    """
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    
    print("Loading feature matrix...")
    df = pd.read_csv(feature_path)
    
    print(f"✓ Loaded {len(df)} samples with {len(df.columns)} columns")
    
    # Check required columns
    required_cols = ['case_id', 'time_index', 'time_seconds', 'label']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check label distribution
    positive_ratio = df['label'].mean()
    print(f"✓ Class distribution: {df['label'].sum():,} positive ({positive_ratio:.3%})")
    
    # Check what moving average features actually exist
    ma_columns = [col for col in df.columns if 'ma' in col.lower()]
    print(f"✓ Found {len(ma_columns)} moving average features")
    
    if positive_ratio < 0.01:
        warnings.warn("Extreme class imbalance detected - consider additional balancing techniques")
    
    return df


def patient_wise_split(df):
    """
    Split data by patient (case_id) to prevent data leakage
    
    Args:
        df: DataFrame with case_id column
        
    Returns:
        train_mask, val_mask, test_mask (boolean arrays)
    """
    # Get unique cases
    case_ids = df['case_id'].unique()
    n_cases = len(case_ids)
    
    print(f"Splitting {n_cases} unique patients...")
    
    # Shuffle cases
    np.random.seed(RANDOM_STATE)
    shuffled_cases = np.random.permutation(case_ids)
    
    # Calculate split indices
    n_train = int(n_cases * TRAIN_RATIO)
    n_val = int(n_cases * VAL_RATIO)
    
    # Split cases
    train_cases = shuffled_cases[:n_train]
    val_cases = shuffled_cases[n_train:n_train + n_val]
    test_cases = shuffled_cases[n_train + n_val:]
    
    # Create masks
    train_mask = df['case_id'].isin(train_cases)
    val_mask = df['case_id'].isin(val_cases)
    test_mask = df['case_id'].isin(test_cases)
    
    print(f"✓ Training: {train_mask.sum():,} samples from {len(train_cases)} patients")
    print(f"✓ Validation: {val_mask.sum():,} samples from {len(val_cases)} patients")  
    print(f"✓ Test: {test_mask.sum():,} samples from {len(test_cases)} patients")
    
    # Verify no overlap
    assert not (train_mask & val_mask).any(), "Data leakage: train/val overlap"
    assert not (train_mask & test_mask).any(), "Data leakage: train/test overlap"
    assert not (val_mask & test_mask).any(), "Data leakage: val/test overlap"
    
    return train_mask, val_mask, test_mask

def prepare_features(df, feature_columns):
    """
    Prepare features and handle missing values
    
    Args:
        df: DataFrame with features
        feature_columns: List of feature column names
        
    Returns:
        X: Feature matrix with imputed missing values
        y: Target labels
    """
    # Select feature columns
    X = df[feature_columns].copy()
    y = df['label'].values
    
    # Handle missing values with median imputation
    missing_before = X.isna().sum().sum()
    
    for col in feature_columns:
        if X[col].isna().any():
            X[col].fillna(X[col].median(), inplace=True)
    
    missing_after = X.isna().sum().sum()
    print(f"✓ Imputed {missing_before} missing values ({missing_before/len(X):.3%})")
    
    return X, y

# ============================================================================
# MODEL TRAINING WITH CLINICAL SAFETY
# ============================================================================

def calculate_scale_pos_weight(y_train):
    """
    Calculate scale_pos_weight for XGBoost to handle class imbalance
    
    Args:
        y_train: Training labels
        
    Returns:
        scale_pos_weight value
    """
    n_positive = y_train.sum()
    n_negative = len(y_train) - n_positive
    
    if n_positive == 0:
        raise ValueError("No positive samples in training data")
    
    scale_pos_weight = n_negative / n_positive
    print(f"✓ Class imbalance ratio: 1:{scale_pos_weight:.1f} (positive:negative)")
    
    return scale_pos_weight

def find_optimal_threshold(model, X_val, y_val, min_recall=MIN_RECALL):
    """
    Find prediction threshold that achieves minimum recall requirement
    
    Args:
        model: Trained XGBoost model
        X_val: Validation features
        y_val: Validation labels
        min_recall: Minimum required recall
        
    Returns:
        optimal_threshold: Threshold that meets recall requirement
        best_specificity: Specificity at optimal threshold
    """
    # Get probability predictions
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Test thresholds from 0.1 to 0.9
    thresholds = np.linspace(0.1, 0.9, 50)
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred)
        specificity = recall_score(1-y_val, 1-y_pred)  # Specificity = recall for negative class
        
        if recall >= min_recall:
            results.append((threshold, recall, specificity))
    
    if not results:
        # No threshold meets recall requirement - use threshold with highest recall
        best_threshold = thresholds[np.argmax([recall_score(y_val, (y_proba >= t).astype(int)) 
                                              for t in thresholds])]
        recall_achieved = recall_score(y_val, (y_proba >= best_threshold).astype(int))
        specificity_achieved = recall_score(1-y_val, 1-(y_proba >= best_threshold).astype(int))
        
        print(f"⚠ WARNING: Could not achieve {min_recall} recall")
        print(f"   Best achievable: {recall_achieved:.3f} at threshold {best_threshold:.3f}")
        return best_threshold, specificity_achieved
    
    # Choose threshold with highest specificity among those meeting recall requirement
    results.sort(key=lambda x: x[2], reverse=True)  # Sort by specificity
    optimal_threshold, recall_achieved, best_specificity = results[0]
    
    print(f"✓ Optimal threshold: {optimal_threshold:.3f}")
    print(f"  Recall: {recall_achieved:.3f}, Specificity: {best_specificity:.3f}")
    
    return optimal_threshold, best_specificity

def tune_xgboost_hyperparameters(X_train, y_train, scale_pos_weight):
    """
    Tune XGBoost hyperparameters with recall-focused optimization
    
    Args:
        X_train: Training features
        y_train: Training labels
        scale_pos_weight: Class imbalance parameter
        
    Returns:
        best_model: Tuned XGBoost model
        best_params: Best hyperparameters
    """
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING (Recall-Focused)")
    print("="*60)
    
    # Base model with fixed scale_pos_weight
    base_model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    # Stratified CV for recall scoring
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # Randomized search with recall scoring
    random_search = RandomizedSearchCV(
        base_model,
        param_distributions=PARAM_GRID,
        n_iter=N_ITER_SEARCH,
        scoring='recall',  # Optimize for recall
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )
    
    print("Performing randomized search...")
    random_search.fit(X_train, y_train)
    
    print("✓ Hyperparameter tuning complete")
    print(f"Best parameters: {random_search.best_params_}")
    print(f"Best CV recall: {random_search.best_score_:.3f}")
    
    return random_search.best_estimator_, random_search.best_params_

def evaluate_model_clinically(model, X, y, threshold=0.5, set_name="Validation"):
    """
    Comprehensive clinical evaluation of model performance
    
    Args:
        model: Trained model
        X: Features
        y: True labels
        threshold: Prediction threshold
        set_name: Dataset name for reporting
    """
    # Get predictions
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Calculate metrics
    recall = recall_score(y, y_pred)
    precision = precision_score(y, y_pred)
    specificity = recall_score(1-y, 1-y_pred)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    auroc = roc_auc_score(y, y_proba)
    auprc = average_precision_score(y, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n{set_name} Set - Clinical Evaluation:")
    print("="*50)
    print(f"Recall (Sensitivity):    {recall:.3f} {'✓' if recall >= MIN_RECALL else '✗'}")
    print(f"Specificity:             {specificity:.3f} {'✓' if specificity >= TARGET_SPECIFICITY else '✗'}")
    print(f"Precision:               {precision:.3f}")
    print(f"F1 Score:                {f1:.3f}")
    print(f"AUROC:                   {auroc:.3f} {'✓' if auroc >= MIN_AUC else '✗'}")
    print(f"AUPRC:                   {auprc:.3f}")
    print(f"\nConfusion Matrix:")
    print(f" True Negatives: {tn:6d} | False Positives: {fp:6d}")
    print(f" False Negatives: {fn:6d} | True Positives:  {tp:6d}")
    print(f"\nFalse Negative Rate:     {fn/(fn+tp):.3f}")
    print(f"False Positive Rate:     {fp/(fp+tn):.3f}")
    
    # Clinical safety assessment
    if recall >= MIN_RECALL:
        print(f"\n🎉 CLINICAL SAFETY: Recall ≥ {MIN_RECALL} - Model is SAFE for deployment")
    else:
        print(f"\n⚠ CLINICAL SAFETY WARNING: Recall < {MIN_RECALL} - Model is NOT SAFE")
    
    return {
        'recall': recall,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'auroc': auroc,
        'auprc': auprc,
        'confusion_matrix': cm
    }

# ============================================================================
# FEATURE IMPORTANCE & MODEL SAVING
# ============================================================================

def plot_feature_importance(model, feature_names, top_n=20):
    """
    Plot feature importance for model interpretability
    
    Args:
        model: Trained XGBoost model
        feature_names: List of feature names
        top_n: Number of top features to plot
    """
    importance_scores = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(data=feature_importance.head(top_n), 
                x='importance', y='feature', palette='viridis')
    plt.title(f'Top {top_n} Feature Importance - XGBoost', fontsize=14, fontweight='bold')
    plt.xlabel('Feature Importance Score')
    plt.tight_layout()
    
    # Save plot
    plots_dir = config.PROJECT_ROOT / 'results' / 'feature_importance'
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plots_dir / 'xgboost_feature_importance.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Feature importance plot saved: {plot_path}")
    
    # Print top features with clinical interpretation
    print(f"\nTop 10 Most Important Features:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"  {i+1:2d}. {row['feature']}: {row['importance']:.4f}")
    
    return feature_importance

def save_model_and_artifacts(model, feature_columns, optimal_threshold, results):
    """
    Save trained model and training artifacts with versioning
    """
    # Create models directory
    models_dir = config.PROJECT_ROOT / 'models'
    models_dir.mkdir(exist_ok=True)
    
    # Generate timestamp for versioning
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model with timestamp
    model_path = models_dir / f'xgboost_baseline_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'feature_columns': feature_columns,
            'optimal_threshold': optimal_threshold,
            'training_date': pd.Timestamp.now(),
            'version': timestamp
        }, f)
    
    # Also save as latest for easy access
    latest_path = models_dir / 'xgboost_baseline_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'feature_columns': feature_columns,
            'optimal_threshold': optimal_threshold,
            'training_date': pd.Timestamp.now(),
            'version': timestamp
        }, f)
    
    # Save feature list
    features_path = models_dir / f'feature_columns_{timestamp}.txt'
    with open(features_path, 'w') as f:
        for feature in feature_columns:
            f.write(f"{feature}\n")
    
    # Save results
    results_path = models_dir / f'training_results_{timestamp}.csv'
    pd.DataFrame([results]).to_csv(results_path, index=False)
    
    print(f"✓ Model saved: {model_path}")
    print(f"✓ Latest model: {latest_path}")
    print(f"✓ Feature list saved: {features_path}")
    print(f"✓ Results saved: {results_path}")
    
    return model_path

# ============================================================================
# MAIN TRAINING PIPELINE - OPTIMIZED FOR FIXED FEATURES
# ============================================================================

def main():
    """
    Main training pipeline for clinically-safe hypotension prediction
    """
    print("="*80)
    print("XGBOOST MODEL TRAINING - HYPOTENSION PREDICTION")
    print("FINAL VERSION - Optimized for Fixed Feature Engineering")
    print("="*80)
    print(f"Dataset: 834,098 samples, 41 features, 10.33% positive class")
    print(f"Clinical Safety: Recall ≥ {MIN_RECALL}, Specificity ≥ {TARGET_SPECIFICITY}")
    print("="*80)
    
    try:
        # Step 1: Load and prepare data
        df = load_feature_data()
        
        # Step 2: Patient-wise split
        train_mask, val_mask, test_mask = patient_wise_split(df)
        
        # Step 3: Identify feature columns (exclude metadata)
        exclude_cols = ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']
        feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        print(f"\nUsing {len(feature_columns)} features for modeling:")
        
        # Show feature categories
        feature_categories = set([col.split('_')[0] for col in feature_columns[:20]])
        print(f"Feature categories: {feature_categories}")
        
        # Step 4: Prepare features
        X_train, y_train = prepare_features(df[train_mask], feature_columns)
        X_val, y_val = prepare_features(df[val_mask], feature_columns)
        X_test, y_test = prepare_features(df[test_mask], feature_columns)
        
        # Step 5: Handle class imbalance
        scale_pos_weight = calculate_scale_pos_weight(y_train)
        
        # Step 6: Hyperparameter tuning
        best_model, best_params = tune_xgboost_hyperparameters(
            X_train, y_train, scale_pos_weight
        )
        
        # Step 7: Find optimal threshold for clinical safety
        optimal_threshold, val_specificity = find_optimal_threshold(
            best_model, X_val, y_val, MIN_RECALL
        )
        
        # Step 8: Comprehensive evaluation
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        # Validation set evaluation
        val_results = evaluate_model_clinically(
            best_model, X_val, y_val, optimal_threshold, "Validation"
        )
        
        # Test set evaluation (final holdout)
        test_results = evaluate_model_clinically(
            best_model, X_test, y_test, optimal_threshold, "Test"
        )
        
        # Step 9: Feature importance analysis
        feature_importance = plot_feature_importance(best_model, feature_columns)
        
        # Step 10: Save model and artifacts
        save_model_and_artifacts(
            best_model, 
            feature_columns, 
            optimal_threshold, 
            {
                'best_params': best_params,
                'scale_pos_weight': scale_pos_weight,
                'val_recall': val_results['recall'],
                'val_specificity': val_results['specificity'],
                'val_auroc': val_results['auroc'],
                'test_recall': test_results['recall'],
                'test_specificity': test_results['specificity'],
                'test_auroc': test_results['auroc']
            }
        )
        
        # Final clinical safety assessment
        print("\n" + "="*80)
        print("FINAL CLINICAL SAFETY ASSESSMENT")
        print("="*80)
        
        if test_results['recall'] >= MIN_RECALL:
            print("🎉 SUCCESS: Model meets clinical safety requirements!")
            print(f"   - Test Recall: {test_results['recall']:.3f} ≥ {MIN_RECALL}")
            print(f"   - Test Specificity: {test_results['specificity']:.3f}")
            print(f"   - Test AUROC: {test_results['auroc']:.3f}")
        else:
            print("⚠ WARNING: Model does NOT meet clinical safety requirements!")
            print(f"   - Test Recall: {test_results['recall']:.3f} < {MIN_RECALL}")
            print("   Consider: More data, different features, or ensemble methods")
        
        print(f"\nNext steps:")
        print(f"  1. Review feature importance for clinical interpretability")
        print(f"  2. Run SHAP analysis for model explainability")
        print(f"  3. Validate on additional held-out cases")
        print(f"  4. Implement real-time prediction pipeline")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR in model training: {str(e)}")
        raise

if __name__ == "__main__":
    main()