# tracking_all_created_models.py
"""
Comprehensive Evaluation of All Trained Models - FIXED VERSION
Handles feature naming inconsistencies and encoding issues
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import pickle
import datetime
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def fix_feature_names(feature_columns, current_features):
    """
    Fix feature naming inconsistencies between model versions
    Maps old generic names to new prefixed names
    """
    fixed_columns = []
    mapping_occurred = False
    
    for col in feature_columns:
        if col in current_features:
            fixed_columns.append(col)
        elif col == 'ma_10s':
            # Check if ART_MBP_ma_10s exists
            if 'ART_MBP_ma_10s' in current_features:
                fixed_columns.append('ART_MBP_ma_10s')
                mapping_occurred = True
            else:
                fixed_columns.append(col)
        elif col == 'ma_30s':
            if 'ART_MBP_ma_30s' in current_features:
                fixed_columns.append('ART_MBP_ma_30s')
                mapping_occurred = True
            else:
                fixed_columns.append(col)
        else:
            fixed_columns.append(col)
    
    if mapping_occurred:
        print(f"   Applied feature name mapping for compatibility")
    
    return fixed_columns

def load_model_performance(model_path):
    """Load and evaluate a single model with feature compatibility fixes"""
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        # Get model and test data
        model = model_data['model']
        feature_columns = model_data['feature_columns']
        optimal_threshold = model_data.get('optimal_threshold', 0.5)
        
        # Load test data (using same method as training)
        from model_training1 import load_feature_data, patient_wise_split, prepare_features
        
        df = load_feature_data()
        train_mask, val_mask, test_mask = patient_wise_split(df)
        
        # Get current feature names from the dataset
        exclude_cols = ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']
        current_features = [col for col in df.columns if col not in exclude_cols]
        
        # Fix feature naming inconsistencies
        fixed_feature_columns = fix_feature_names(feature_columns, current_features)
        
        # Check if all fixed features exist in current dataset
        missing_features = [col for col in fixed_feature_columns if col not in df.columns]
        if missing_features:
            print(f"   ⚠ Missing features: {missing_features[:3]}...")  # Show first 3
            return None
        
        # Prepare test features with fixed column names
        X_test, y_test = prepare_features(df[test_mask], fixed_feature_columns)
        
        # Get predictions
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= optimal_threshold).astype(int)
        
        # Calculate metrics
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auroc = roc_auc_score(y_test, y_proba)
        
        # Specificity
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Get training approach info
        training_approach = model_data.get('training_approach', 
                                         model_data.get('version', 'Unknown approach'))
        
        return {
            'model_name': model_path.stem,
            'recall': recall,
            'precision': precision, 
            'f1': f1,
            'auroc': auroc,
            'specificity': specificity,
            'optimal_threshold': optimal_threshold,
            'false_positives': fp,
            'false_negatives': fn,
            'training_approach': training_approach,
            'evaluation_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        return None

def classify_performance(recall, precision, auroc):
    """Classify model performance based on clinical requirements"""
    # Clinical safety requirements - using plain text symbols for Windows compatibility
    safety_met = recall >= 0.85
    precision_acceptable = precision >= 0.40
    precision_good = precision >= 0.60
    auroc_excellent = auroc >= 0.90
    
    if safety_met and precision_good and auroc_excellent:
        return "EXCELLENT"
    elif safety_met and precision_acceptable:
        return "GOOD" 
    elif safety_met:
        return "SAFE BUT NOISY"
    elif recall >= 0.80:
        return "NEEDS IMPROVEMENT"
    else:
        return "POOR"

def evaluate_all_models():
    """Evaluate all models in the models directory"""
    models_dir = config.PROJECT_ROOT / 'models'
    model_files = list(models_dir.glob('*.pkl'))
    
    print("=" * 80)
    print("COMPREHENSIVE MODEL EVALUATION - FIXED VERSION")
    print("=" * 80)
    
    performances = []
    
    for model_path in model_files:
        print(f"Evaluating: {model_path.name}")
        performance = load_model_performance(model_path)
        if performance:
            performances.append(performance)
            print(f"   ✓ Success - Recall: {performance['recall']:.3f}, Precision: {performance['precision']:.3f}")
        else:
            print(f"   ✗ Failed to evaluate")
        print()
    
    if not performances:
        print("No models could be successfully evaluated!")
        return None
    
    # Create DataFrame
    df_performances = pd.DataFrame(performances)
    
    # Add performance classification
    df_performances['classification'] = df_performances.apply(
        lambda x: classify_performance(x['recall'], x['precision'], x['auroc']), 
        axis=1
    )
    
    # Sort by recall (clinical priority)
    df_performances = df_performances.sort_values('recall', ascending=False)
    
    # Save to file with Windows-compatible encoding
    performance_file = config.PROJECT_ROOT / 'All_Model_Performances.txt'
    
    with open(performance_file, 'w', encoding='utf-8') as f:
        f.write("HYPOTENSION PREDICTION - ALL MODEL PERFORMANCES\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Evaluation Date: {datetime.datetime.now()}\n")
        f.write(f"Clinical Requirements: Recall >= 0.85, Precision >= 0.40, AUC >= 0.85\n")
        f.write("Classification Guide:\n")
        f.write("  EXCELLENT: Recall >= 0.85, Precision >= 0.60, AUC >= 0.90\n")
        f.write("  GOOD: Recall >= 0.85, Precision >= 0.40\n")
        f.write("  SAFE BUT NOISY: Recall >= 0.85, Precision < 0.40\n")
        f.write("  NEEDS IMPROVEMENT: Recall 0.80-0.85\n")
        f.write("  POOR: Recall < 0.80\n\n")
        
        f.write("MODEL PERFORMANCE SUMMARY:\n")
        f.write("-" * 70 + "\n")
        
        for _, row in df_performances.iterrows():
            f.write(f"\n{row['model_name']}\n")
            f.write(f"   Approach: {row['training_approach']}\n")
            f.write(f"   Recall:    {row['recall']:.3f}\n")
            f.write(f"   Precision: {row['precision']:.3f}\n") 
            f.write(f"   F1-score:  {row['f1']:.3f}\n")
            f.write(f"   AUC:       {row['auroc']:.3f}\n")
            f.write(f"   Specificity: {row['specificity']:.3f}\n")
            f.write(f"   Threshold: {row['optimal_threshold']:.3f}\n")
            f.write(f"   False Alarms: {row['false_positives']}\n")
            f.write(f"   Missed Events: {row['false_negatives']}\n")
            f.write(f"   CLASSIFICATION: {row['classification']}\n")
            f.write(f"   {'CLINICALLY SAFE' if row['recall'] >= 0.85 else 'NOT SAFE'}\n")
    
    # Print summary to console
    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY")
    print("=" * 80)
    
    for _, row in df_performances.iterrows():
        safe_status = "CLINICALLY SAFE" if row['recall'] >= 0.85 else "NOT SAFE"
        print(f"\n{row['model_name']}")
        print(f"  Recall: {row['recall']:.3f}, Precision: {row['precision']:.3f}, F1: {row['f1']:.3f}")
        print(f"  AUC: {row['auroc']:.3f}, Classification: {row['classification']}")
        print(f"  Status: {safe_status}")
    
    # Best model recommendation
    best_model = df_performances.iloc[0]
    print(f"\nRECOMMENDED MODEL: {best_model['model_name']}")
    print(f"   Recall: {best_model['recall']:.3f}, Precision: {best_model['precision']:.3f}")
    print(f"   Classification: {best_model['classification']}")
    
    print(f"\nFull performance report saved: {performance_file}")
    
    return df_performances

if __name__ == "__main__":
    df_results = evaluate_all_models()