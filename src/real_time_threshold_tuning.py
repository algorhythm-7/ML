# threshold_tuning.py
"""
Find clinically usable threshold - balance recall and precision
SAVES updated model with best threshold
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import datetime
from sklearn.metrics import recall_score, precision_score, f1_score

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def find_clinical_threshold():
    """Find threshold that balances safety and usability - UPDATED SAVING"""
    print("🔧 FINDING CLINICALLY USABLE THRESHOLD")
    print("="*80)
    
    # Load model
    model_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    print(f"Model: {model_package['version']}")
    print(f"Current threshold: {model_package['optimal_threshold']:.3f}")
    print(f"Current performance: Recall={model_package['validation_performance']['recall']:.3f}, "
          f"Precision={model_package['validation_performance']['precision']:.3f}")
    print("="*80)
    
    # Load validation data
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No saved datasets found")
        return None
    
    X_val = saved_data['X_val']
    y_val = saved_data['y_val']
    
    # Handle missing values
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_val_imputed = imputer.fit_transform(X_val)
    
    # Get probabilities
    model = model_package['model']
    y_proba = model.predict_proba(X_val_imputed)[:, 1]
    
    # Test different thresholds
    thresholds = np.linspace(0.1, 0.9, 50)
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_val, y_pred, zero_division=0)
        precision = precision_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        # Calculate alerts per hour (assuming 5-second intervals)
        positive_rate = y_pred.mean()
        alerts_per_hour = positive_rate * (3600 / 5)  # 5-second intervals
        
        results.append({
            'threshold': threshold,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour,
            'clinical_usable': (recall >= 0.85 and alerts_per_hour <= 12 and precision >= 0.30)
        })
    
    df_results = pd.DataFrame(results)
    
    # Find best threshold meeting clinical requirements
    clinical_candidates = df_results[df_results['clinical_usable']]
    
    if len(clinical_candidates) > 0:
        # Pick the one with highest F1 score
        best_candidate = clinical_candidates.loc[clinical_candidates['f1'].idxmax()]
        print("🎯 FOUND CLINICALLY USABLE THRESHOLD:")
        print(f"   Threshold: {best_candidate['threshold']:.3f}")
        print(f"   Recall: {best_candidate['recall']:.3f}")
        print(f"   Precision: {best_candidate['precision']:.3f}") 
        print(f"   F1: {best_candidate['f1']:.3f}")
        print(f"   Alerts/hour: {best_candidate['alerts_per_hour']:.1f}")
        
        # Create NEW model package with updated threshold (don't overwrite original)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        new_version = f"clinical_real_time_v2_{timestamp}"
        
        # Update model package
        model_package['optimal_threshold'] = best_candidate['threshold']
        model_package['version'] = new_version
        model_package['training_date'] = pd.Timestamp.now()
        
        # Save as NEW version
        new_model_path = config.REAL_TIME_MODELS_DIR / f'clinical_real_time_model_{timestamp}.pkl'
        with open(new_model_path, 'wb') as f:
            pickle.dump(model_package, f)
        
        # Also update latest
        latest_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
        with open(latest_path, 'wb') as f:
            pickle.dump(model_package, f)
        
        print(f"💾 NEW MODEL SAVED:")
        print(f"   Versioned: {new_model_path}")
        print(f"   Latest: {latest_path}")
        print(f"   New threshold: {best_candidate['threshold']:.3f}")
        
        return best_candidate['threshold']
        
    else:
        print("❌ NO CLINICALLY USABLE THRESHOLD FOUND")
        print("   Model needs retraining with better feature engineering")
        
        # Show best compromise
        best_compromise = df_results.loc[df_results['f1'].idxmax()]
        print(f"   Best compromise: threshold={best_compromise['threshold']:.3f}")
        print(f"   Recall: {best_compromise['recall']:.3f}")
        print(f"   Precision: {best_compromise['precision']:.3f}")
        print(f"   Alerts/hour: {best_compromise['alerts_per_hour']:.1f}")
        
        return None

if __name__ == "__main__":
    new_threshold = find_clinical_threshold()
    
    if new_threshold:
        print(f"\n🚀 NEXT: Run validation with new threshold {new_threshold:.3f}")
        print("   Command: python src/real_time_validation.py")
    else:
        print("\n❌ Need to retrain model with better features")