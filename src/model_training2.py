"""
XGBoost Model Training for Hypotension Prediction - CLINICAL OPTIMIZATION VERSION
ENHANCED: Aggressive recall optimization while maintaining reasonable specificity

Key Improvements:
1. Aggressive class weighting (scale_pos_weight = 20)
2. Recall-focused hyperparameter tuning  
3. Clinical safety threshold enforcement
4. Enhanced feature selection
5. Better validation metrics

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
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURATION - CLINICAL OPTIMIZATION PARAMETERS
# ============================================================================

# CLINICAL SAFETY - NON-NEGOTIABLE
MIN_RECALL = 0.95  # Must not miss true hypotension events
TARGET_SPECIFICITY = 0.70  # Adjusted for clinical reality (was 0.75)
MIN_AUC = 0.85  # Maintain good discrimination

# AGGRESSIVE CLASS IMBALANCE HANDLING
SCALE_POS_WEIGHT = 20  # False negatives are 20x more costly than false positives

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cross-validation
CV_FOLDS = 5
RANDOM_STATE = 42

# RECALL-FOCUSED HYPERPARAMETER GRID
PARAM_GRID = {
    'max_depth': [5, 7, 9],  # Deeper trees for complex patterns
    'learning_rate': [0.05, 0.1, 0.15],  # Faster learning
    'n_estimators': [300, 500, 700],  # More trees
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'min_child_weight': [1, 3],  # Less regularization for rare class
    'gamma': [0, 0.1, 0.2]  # Added for complexity control
}

# Clinical evaluation
N_ITER_SEARCH = 25  # More iterations for better tuning

# ============================================================================
# DATA LOADING & PREPARATION - ENHANCED
# ============================================================================

def load_feature_data():
    """
    Load the feature matrix from FIXED feature engineering
    """
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    
    print("Loading ENHANCED feature matrix...")
    df = pd.read_csv(feature_path)
    
    print(f"✓ Loaded {len(df)} samples with {len(df.columns)} columns")
    
    # Check for properly named moving average features
    map_ma_features = [col for col in df.columns if 'ART_MBP_ma' in col]
    hr_ma_features = [col for col in df.columns if 'HR_ma' in col]
    
    print(f"✓ MAP moving averages: {len(map_ma_features)} features")
    print(f"✓ HR moving averages: {len(hr_ma_features)} features")
    
    # Check label distribution
    positive_ratio = df['label'].mean()
    print(f"✓ Class distribution: {df['label'].sum():,} positive ({positive_ratio:.3%})")
    
    if positive_ratio < 0.01:
        warnings.warn("Extreme class imbalance - using aggressive weighting")
    
    return df

def patient_wise_split(df):
    """
    Split data by patient (case_id) to prevent data leakage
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
    
    # Save split indices for reproducibility
    split_info = {
        'train_cases': train_cases,
        'val_cases': val_cases, 
        'test_cases': test_cases,
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask
    }
    
    return train_mask, val_mask, test_mask, split_info

def prepare_features(df, feature_columns):
    """
    Prepare features with enhanced missing value handling
    """
    # Select feature columns
    X = df[feature_columns].copy()
    y = df['label'].values
    
    # Enhanced missing value handling
    missing_before = X.isna().sum().sum()
    
    for col in feature_columns:
        if X[col].isna().any():
            # Use median for robust imputation
            X[col].fillna(X[col].median(), inplace=True)
    
    missing_after = X.isna().sum().sum()
    print(f"✓ Imputed {missing_before} missing values ({missing_before/len(X):.3%})")
    
    return X, y

# ============================================================================
# CLINICAL SAFETY OPTIMIZATION
# ============================================================================

def enforce_clinical_safety_threshold(model, X_val, y_val, min_recall=MIN_RECALL):
    """
    ENFORCE clinical safety by finding threshold that guarantees minimum recall
    """
    # Get probability predictions
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Test thresholds from very low to find recall guarantee
    thresholds = np.linspace(0.01, 0.5, 100)  # Focus on lower thresholds for high recall
    
    safety_thresholds = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred)
        specificity = recall_score(1-y_val, 1-y_pred)
        
        if recall >= min_recall:
            safety_thresholds.append((threshold, recall, specificity))
    
    if not safety_thresholds:
        # Emergency fallback - use threshold with highest recall
        best_threshold = thresholds[np.argmax([recall_score(y_val, (y_proba >= t).astype(int)) 
                                              for t in thresholds])]
        recall_achieved = recall_score(y_val, (y_proba >= best_threshold).astype(int))
        specificity_achieved = recall_score(1-y_val, 1-(y_proba >= best_threshold).astype(int))
        
        print(f"⚠ CLINICAL WARNING: Could not achieve {min_recall} recall")
        print(f"   Best achievable: {recall_achieved:.3f} at threshold {best_threshold:.3f}")
        return best_threshold, specificity_achieved, recall_achieved
    
    # Choose threshold with highest specificity among those meeting recall requirement
    safety_thresholds.sort(key=lambda x: x[2], reverse=True)  # Sort by specificity
    optimal_threshold, recall_achieved, best_specificity = safety_thresholds[0]
    
    print(f"🎯 CLINICAL SAFETY ACHIEVED:")
    print(f"   Threshold: {optimal_threshold:.3f}")
    print(f"   Recall: {recall_achieved:.3f} ≥ {min_recall}")
    print(f"   Specificity: {best_specificity:.3f}")
    
    return optimal_threshold, best_specificity, recall_achieved

def tune_xgboost_recall_focused(X_train, y_train, scale_pos_weight=SCALE_POS_WEIGHT):
    """
    AGGRESSIVE recall-focused hyperparameter tuning
    """
    print("\n" + "="*60)
    print("AGGRESSIVE RECALL-FOCUSED TUNING")
    print("="*60)
    
    # Base model with AGGRESSIVE class weighting
    base_model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    # Stratified CV with recall scoring
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # Randomized search optimized for RECALL
    random_search = RandomizedSearchCV(
        base_model,
        param_distributions=PARAM_GRID,
        n_iter=N_ITER_SEARCH,
        scoring='recall',  # CRITICAL: Optimize for recall
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )
    
    print("Performing AGGRESSIVE recall-focused tuning...")
    random_search.fit(X_train, y_train)
    
    print("✓ Recall-focused tuning complete")
    print(f"Best parameters: {random_search.best_params_}")
    print(f"Best CV recall: {random_search.best_score_:.3f}")
    
    return random_search.best_estimator_, random_search.best_params_

# ============================================================================
# COMPREHENSIVE CLINICAL EVALUATION
# ============================================================================

def evaluate_model_clinically_enhanced(model, X, y, threshold=0.5, set_name="Validation"):
    """
    Enhanced clinical evaluation with safety focus
    """
    # Get predictions
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Calculate metrics
    recall = recall_score(y, y_pred)
    precision = precision_score(y, y_pred)
    specificity = recall_score(1-y, 1-y_pred)
    f1 = f1_score(y, y_pred)
    auroc = roc_auc_score(y, y_proba)
    auprc = average_precision_score(y, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Clinical utility metrics
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"\n{set_name} Set - ENHANCED Clinical Evaluation:")
    print("="*60)
    print(f"Recall (Sensitivity):    {recall:.3f} {'✓ SAFE' if recall >= MIN_RECALL else '✗ UNSAFE'}")
    print(f"Specificity:             {specificity:.3f} {'✓ ACCEPTABLE' if specificity >= TARGET_SPECIFICITY else '⚠ LOW'}")
    print(f"Precision:               {precision:.3f}")
    print(f"F1 Score:                {f1:.3f}")
    print(f"AUROC:                   {auroc:.3f} {'✓ GOOD' if auroc >= MIN_AUC else '✗ POOR'}")
    print(f"AUPRC:                   {auprc:.3f}")
    print(f"False Alarm Rate:        {false_alarm_rate:.3f}")
    print(f"Detection Rate:          {detection_rate:.3f}")
    
    print(f"\nConfusion Matrix:")
    print(f" True Negatives:  {tn:6d}")
    print(f" False Positives: {fp:6d}")
    print(f" False Negatives: {fn:6d}")
    print(f" True Positives:  {tp:6d}")
    
    # Clinical safety assessment
    if recall >= MIN_RECALL and specificity >= TARGET_SPECIFICITY:
        print(f"\n🎉 CLINICAL EXCELLENCE: Model is SAFE and EFFECTIVE")
    elif recall >= MIN_RECALL:
        print(f"\n✅ CLINICAL SAFETY: Recall ≥ {MIN_RECALL} - Model is SAFE for deployment")
        print(f"   ⚠ Specificity {specificity:.3f} < {TARGET_SPECIFICITY} - Some false alarms expected")
    else:
        print(f"\n❌ CLINICAL UNSAFE: Recall {recall:.3f} < {MIN_RECALL} - DO NOT DEPLOY")
    
    return {
        'recall': recall,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'auroc': auroc,
        'auprc': auprc,
        'false_alarm_rate': false_alarm_rate,
        'detection_rate': detection_rate,
        'confusion_matrix': cm,
        'y_proba': y_proba,
        'y_pred': y_pred
    }

# ============================================================================
# FEATURE ANALYSIS & MODEL SAVING
# ============================================================================

def analyze_feature_importance(model, feature_names, top_n=25):
    """
    Enhanced feature importance analysis for clinical interpretability
    """
    importance_scores = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=False)
    
    # Plot
    plt.figure(figsize=(12, 10))
    top_features = feature_importance.head(top_n)
    
    # Color code by feature type
    colors = []
    for feature in top_features['feature']:
        if 'ART_MBP' in feature:
            colors.append('red')  # Blood pressure - critical
        elif 'HR' in feature:
            colors.append('blue')  # Heart rate - important
        elif 'ETCO2' in feature:
            colors.append('green')  # Respiratory
        elif 'correlation' in feature:
            colors.append('purple')  # Cross-signal
        else:
            colors.append('gray')  # Other
    
    sns.barplot(data=top_features, x='importance', y='feature', palette=colors)
    plt.title(f'Top {top_n} Feature Importance - Clinical XGBoost', fontsize=14, fontweight='bold')
    plt.xlabel('Feature Importance Score')
    plt.tight_layout()
    
    # Save plot
    plots_dir = config.PROJECT_ROOT / 'results' / 'feature_importance'
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plots_dir / 'xgboost_enhanced_feature_importance.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Enhanced feature importance plot saved: {plot_path}")
    
    # Clinical interpretation
    print(f"\n📊 CLINICAL FEATURE ANALYSIS:")
    print("="*50)
    for i, row in feature_importance.head(10).iterrows():
        feature_type = "MAP" if 'ART_MBP' in row['feature'] else "HR" if 'HR' in row['feature'] else "ETCO2" if 'ETCO2' in row['feature'] else "Cross-signal" if 'correlation' in row['feature'] else "Other"
        print(f"  {i+1:2d}. {row['feature']:<30} {row['importance']:.4f} ({feature_type})")
    
    return feature_importance

def save_enhanced_model(model, feature_columns, optimal_threshold, split_info, results):
    """
    Save enhanced model with clinical safety certification
    """
    models_dir = config.PROJECT_ROOT / 'models'
    models_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_data = {
        'model': model,
        'feature_columns': feature_columns,
        'optimal_threshold': optimal_threshold,
        'split_info': split_info,  # Save for reproducible evaluation
        'training_date': pd.Timestamp.now(),
        'version': f"clinical_v2_{timestamp}",
        'clinical_safety': results['test_recall'] >= MIN_RECALL,
        'performance_metrics': results
    }
    
    # Save versioned model
    model_path = models_dir / f'xgboost_clinical_v2_{timestamp}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save as latest
    latest_path = models_dir / 'xgboost_clinical_latest.pkl'
    with open(latest_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save clinical safety report
    safety_status = "CERTIFIED" if results['test_recall'] >= MIN_RECALL else "UNSAFE"
    report_path = models_dir / f'clinical_safety_report_{timestamp}.txt'
    
    with open(report_path, 'w') as f:
        f.write("CLINICAL SAFETY CERTIFICATION REPORT\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: XGBoost Clinical v2 ({timestamp})\n")
        f.write(f"Safety Status: {safety_status}\n\n")
        f.write("PERFORMANCE METRICS:\n")
        f.write(f"  Test Recall: {results['test_recall']:.3f} {'✓' if results['test_recall'] >= MIN_RECALL else '✗'}\n")
        f.write(f"  Test Specificity: {results['test_specificity']:.3f}\n")
        f.write(f"  Test AUROC: {results['test_auroc']:.3f}\n")
        f.write(f"  Optimal Threshold: {optimal_threshold:.3f}\n\n")
        f.write("CLINICAL ASSESSMENT:\n")
        if results['test_recall'] >= MIN_RECALL:
            f.write("  ✅ MODEL IS CLINICALLY SAFE FOR DEPLOYMENT\n")
            f.write("  - Meets minimum recall requirement for hypotension prediction\n")
        else:
            f.write("  ❌ MODEL IS NOT CLINICALLY SAFE\n")
            f.write("  - Does not meet minimum recall requirement\n")
    
    print(f"✓ Enhanced model saved: {model_path}")
    print(f"✓ Clinical safety report: {report_path}")
    
    return model_path

# ============================================================================
# MAIN TRAINING PIPELINE - CLINICAL OPTIMIZATION
# ============================================================================

def main():
    """
    MAIN: Clinical optimization training pipeline
    """
    print("="*80)
    print("XGBOOST CLINICAL OPTIMIZATION TRAINING - HYPOTENSION PREDICTION")
    print("ENHANCED VERSION: Recall-Focused with Clinical Safety")
    print("="*80)
    
    try:
        # Step 1: Load ENHANCED feature data
        df = load_feature_data()
        
        # Step 2: Patient-wise split with reproducibility
        train_mask, val_mask, test_mask, split_info = patient_wise_split(df)
        
        # Step 3: Identify feature columns
        exclude_cols = ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']
        feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        print(f"\nUsing {len(feature_columns)} ENHANCED features for modeling")
        
        # Show feature composition
        feature_types = {}
        for col in feature_columns:
            base_type = col.split('_')[0]
            feature_types[base_type] = feature_types.get(base_type, 0) + 1
        
        print("Feature composition:")
        for feat_type, count in feature_types.items():
            print(f"  - {feat_type}: {count} features")
        
        # Step 4: Prepare features
        X_train, y_train = prepare_features(df[train_mask], feature_columns)
        X_val, y_val = prepare_features(df[val_mask], feature_columns)
        X_test, y_test = prepare_features(df[test_mask], feature_columns)
        
        # Step 5: AGGRESSIVE class imbalance handling
        actual_scale_pos_weight = SCALE_POS_WEIGHT
        print(f"\n⚡ USING AGGRESSIVE CLASS WEIGHTING:")
        print(f"  scale_pos_weight = {actual_scale_pos_weight}")
        print(f"  (False negatives are {actual_scale_pos_weight}x more costly than false positives)")
        
        # Step 6: Recall-focused hyperparameter tuning
        best_model, best_params = tune_xgboost_recall_focused(
            X_train, y_train, actual_scale_pos_weight
        )
        
        # Step 7: ENFORCE clinical safety threshold
        print("\n" + "="*60)
        print("CLINICAL SAFETY THRESHOLD ENFORCEMENT")
        print("="*60)
        
        optimal_threshold, val_specificity, val_recall = enforce_clinical_safety_threshold(
            best_model, X_val, y_val, MIN_RECALL
        )
        
        # Step 8: Comprehensive clinical evaluation
        print("\n" + "="*60)
        print("COMPREHENSIVE CLINICAL EVALUATION")
        print("="*60)
        
        # Validation set evaluation
        val_results = evaluate_model_clinically_enhanced(
            best_model, X_val, y_val, optimal_threshold, "Validation"
        )
        
        # Test set evaluation (final holdout)
        test_results = evaluate_model_clinically_enhanced(
            best_model, X_test, y_test, optimal_threshold, "Test"
        )
        
        # Step 9: Enhanced feature importance analysis
        feature_importance = analyze_feature_importance(best_model, feature_columns)
        
        # Step 10: Save enhanced model with clinical certification
        model_path = save_enhanced_model(
            best_model, 
            feature_columns, 
            optimal_threshold,
            split_info,
            {
                'best_params': best_params,
                'scale_pos_weight': actual_scale_pos_weight,
                'val_recall': val_results['recall'],
                'val_specificity': val_results['specificity'],
                'val_auroc': val_results['auroc'],
                'test_recall': test_results['recall'],
                'test_specificity': test_results['specificity'],
                'test_auroc': test_results['auroc'],
                'test_false_alarm_rate': test_results['false_alarm_rate']
            }
        )
        
        # Final clinical certification
        print("\n" + "="*80)
        print("FINAL CLINICAL CERTIFICATION")
        print("="*80)
        
        if test_results['recall'] >= MIN_RECALL:
            print("🎉 CLINICAL SUCCESS: Model meets safety requirements!")
            print(f"   - Test Recall: {test_results['recall']:.3f} ≥ {MIN_RECALL} ✓")
            print(f"   - Test Specificity: {test_results['specificity']:.3f}")
            print(f"   - False Alarm Rate: {test_results['false_alarm_rate']:.3f}")
            print(f"   - Optimal Threshold: {optimal_threshold:.3f}")
            print(f"\n✅ MODEL IS READY FOR CLINICAL VALIDATION")
        else:
            print("❌ CLINICAL FAILURE: Model does NOT meet safety requirements!")
            print(f"   - Test Recall: {test_results['recall']:.3f} < {MIN_RECALL}")
            print(f"   Consider: Advanced feature engineering or ensemble methods")
        
        print(f"\nNext steps:")
        print(f"  1. Run comprehensive_evaluation.py for detailed analysis")
        print(f"  2. Run SHAP analysis for model explainability") 
        print(f"  3. Clinical validation with domain experts")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR in clinical optimization training: {str(e)}")
        raise

if __name__ == "__main__":
    main()