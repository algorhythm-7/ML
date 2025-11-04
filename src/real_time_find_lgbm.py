# threshold_optimization_fixed.py
"""
THRESHOLD OPTIMIZATION - FIXED MODEL LOADING
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def find_latest_lightgbm_model():
    """Find the most recent LightGBM model"""
    model_files = list(config.REAL_TIME_MODELS_DIR.glob("lightgbm_model_*.pkl"))
    latest_files = list(config.REAL_TIME_MODELS_DIR.glob("*lightgbm*latest*.pkl"))
    
    all_models = model_files + latest_files
    if not all_models:
        print("❌ No LightGBM model files found!")
        return None
    
    # Try to find the most recent by timestamp in filename
    dated_models = [f for f in all_models if any(c.isdigit() for c in f.stem)]
    if dated_models:
        # Sort by timestamp in filename (newest first)
        dated_models.sort(key=lambda x: x.stem, reverse=True)
        return dated_models[0]
    else:
        # Fallback to any lightgbm model
        return all_models[0]

def optimize_thresholds():
    """Find the best threshold to balance recall and false alarms"""
    print("="*80)
    print("🎯 THRESHOLD OPTIMIZATION FOR CLINICAL USE")
    print("="*80)
    
    # Find the correct LightGBM model
    model_path = find_latest_lightgbm_model()
    if not model_path:
        return None
    
    print(f"📁 Using model: {model_path.name}")
    
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    model = model_package['model']
    imputer = model_package['imputer']
    
    # Load validation data
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No validation data found!")
        return None
    
    X_val = saved_data['X_val']
    y_val = saved_data['y_val']
    
    # Impute missing values
    X_val_imputed = imputer.transform(X_val)
    
    # Get predictions
    y_proba = model.predict(X_val_imputed)
    
    print("Testing different thresholds...")
    print("-" * 50)
    
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        recall = np.sum((y_pred == 1) & (y_val == 1)) / np.sum(y_val == 1)
        precision = np.sum((y_pred == 1) & (y_val == 1)) / np.sum(y_pred == 1) if np.sum(y_pred == 1) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Calculate alerts per hour (assuming 5-second intervals)
        positive_rate = np.mean(y_pred)
        alerts_per_hour = positive_rate * (3600 / 5)
        
        # Confusion matrix
        tp = np.sum((y_pred == 1) & (y_val == 1))
        fp = np.sum((y_pred == 1) & (y_val == 0))
        fn = np.sum((y_pred == 0) & (y_val == 1))
        tn = np.sum((y_pred == 0) & (y_val == 0))
        
        results.append({
            'threshold': threshold,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
        })
        
        print(f"Threshold: {threshold:.2f}")
        print(f"  Recall: {recall:.3f}, Precision: {precision:.3f}, F1: {f1:.3f}")
        print(f"  Alerts/hour: {alerts_per_hour:.1f}")
        print(f"  TP: {tp}, FP: {fp}, FN: {fn}")
        print()
    
    # Find the best threshold that meets clinical requirements
    print("🎯 CLINICALLY OPTIMAL THRESHOLDS:")
    print("-" * 50)
    
    candidate_thresholds = []
    for result in results:
        if result['recall'] >= 0.80 and result['alerts_per_hour'] <= 100:
            candidate_thresholds.append(result)
    
    if candidate_thresholds:
        # Sort by alerts per hour (lowest first)
        candidate_thresholds.sort(key=lambda x: x['alerts_per_hour'])
        best = candidate_thresholds[0]
        
        print(f"✅ RECOMMENDED: Threshold = {best['threshold']:.2f}")
        print(f"   Recall: {best['recall']:.3f}, Precision: {best['precision']:.3f}")
        print(f"   Alerts/hour: {best['alerts_per_hour']:.1f}")
        
        # Update the model package with new threshold
        model_package['optimal_threshold'] = best['threshold']
        model_package['clinical_recommendation'] = f"Threshold adjusted to {best['threshold']:.2f} for clinical use"
        
        # Save updated model
        updated_path = config.REAL_TIME_MODELS_DIR / f'{model_path.stem}_threshold_optimized.pkl'
        with open(updated_path, 'wb') as f:
            pickle.dump(model_package, f)
        
        print(f"💾 Updated model saved: {updated_path}")
        
        return best
    else:
        print("❌ No threshold meets clinical requirements with current model")
        return None

def apply_sustained_prediction():
    """Apply sustained prediction requirement to reduce false alarms"""
    print("\n" + "="*80)
    print("🔄 SUSTAINED PREDICTION REQUIREMENT")
    print("="*80)
    
    # Find the threshold-optimized model
    optimized_models = list(config.REAL_TIME_MODELS_DIR.glob("*threshold_optimized.pkl"))
    if not optimized_models:
        print("❌ No threshold-optimized model found! Run threshold optimization first.")
        return None
    
    model_path = optimized_models[0]
    print(f"📁 Using optimized model: {model_path.name}")
    
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    model = model_package['model']
    imputer = model_package['imputer']
    threshold = model_package['optimal_threshold']
    
    # Load validation data
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No validation data found!")
        return None
    
    X_val = saved_data['X_val']
    y_val = saved_data['y_val']
    
    # Impute missing values
    X_val_imputed = imputer.transform(X_val)
    
    # Get raw predictions
    y_proba = model.predict(X_val_imputed)
    y_pred_raw = (y_proba >= threshold).astype(int)
    
    # Apply sustained prediction: require 2 consecutive positives
    y_pred_sustained = np.zeros_like(y_pred_raw)
    
    for i in range(1, len(y_pred_raw)):
        if y_pred_raw[i] == 1 and y_pred_raw[i-1] == 1:
            y_pred_sustained[i] = 1
    
    # Evaluate sustained prediction
    recall = np.sum((y_pred_sustained == 1) & (y_val == 1)) / np.sum(y_val == 1)
    precision = np.sum((y_pred_sustained == 1) & (y_val == 1)) / np.sum(y_pred_sustained == 1) if np.sum(y_pred_sustained == 1) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Calculate alerts per hour
    positive_rate = np.mean(y_pred_sustained)
    alerts_per_hour = positive_rate * (3600 / 5)
    
    # Confusion matrix
    tp = np.sum((y_pred_sustained == 1) & (y_val == 1))
    fp = np.sum((y_pred_sustained == 1) & (y_val == 0))
    fn = np.sum((y_pred_sustained == 0) & (y_val == 1))
    tn = np.sum((y_pred_sustained == 0) & (y_val == 0))
    
    print("📊 SUSTAINED PREDICTION RESULTS:")
    print(f"  Recall: {recall:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  F1-Score: {f1:.3f}")
    print(f"  Alerts/hour: {alerts_per_hour:.1f}")
    print(f"  TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    
    # Compare with original
    original_recall = np.sum((y_pred_raw == 1) & (y_val == 1)) / np.sum(y_val == 1)
    original_precision = np.sum((y_pred_raw == 1) & (y_val == 1)) / np.sum(y_pred_raw == 1) if np.sum(y_pred_raw == 1) > 0 else 0
    original_alerts = np.mean(y_pred_raw) * (3600 / 5)
    
    print(f"\n📈 IMPROVEMENT vs ORIGINAL:")
    print(f"  Recall: {original_recall:.3f} → {recall:.3f} ({recall-original_recall:+.3f})")
    print(f"  Precision: {original_precision:.3f} → {precision:.3f} ({precision-original_precision:+.3f})")
    print(f"  Alerts/hour: {original_alerts:.1f} → {alerts_per_hour:.1f} ({alerts_per_hour-original_alerts:+.1f})")
    
    # Update model package with sustained prediction info
    model_package['sustained_prediction'] = True
    model_package['sustained_requirement'] = "2 consecutive positives over 10 seconds"
    model_package['sustained_performance'] = {
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'alerts_per_hour': alerts_per_hour
    }
    
    # Save final model
    final_path = config.REAL_TIME_MODELS_DIR / f'{model_path.stem}_final.pkl'
    with open(final_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\n💾 FINAL MODEL WITH SUSTAINED PREDICTION:")
    print(f"   Saved to: {final_path}")
    
    # Clinical assessment
    print(f"\n🏥 CLINICAL ASSESSMENT:")
    if recall >= 0.80 and alerts_per_hour <= 50:
        print("   ✅ POTENTIALLY CLINICALLY USABLE")
        print("   Good balance between safety and practicality")
    elif recall >= 0.75 and alerts_per_hour <= 30:
        print("   ✅ CLINICALLY ACCEPTABLE")
        print("   Conservative but safe")
    else:
        print("   ⚠ NEEDS FURTHER IMPROVEMENT")
        print("   Consider Step 2 optimizations")
    
    return {
        'recall': recall,
        'precision': precision,
        'alerts_per_hour': alerts_per_hour
    }

def main():
    """Run complete Step 1 optimization"""
    print("🚀 STARTING STEP 1 OPTIMIZATION: QUICK FIXES")
    
    # Step 1A: Threshold optimization
    threshold_result = optimize_thresholds()
    
    if threshold_result:
        # Step 1B: Sustained prediction
        sustained_result = apply_sustained_prediction()
        
        if sustained_result:
            print("\n" + "="*80)
            print("✅ STEP 1 OPTIMIZATION COMPLETED!")
            print("="*80)
            print("Final Performance:")
            print(f"  Recall: {sustained_result['recall']:.3f}")
            print(f"  Precision: {sustained_result['precision']:.3f}")
            print(f"  Alerts/hour: {sustained_result['alerts_per_hour']:.1f}")
            
            if sustained_result['recall'] >= 0.80 and sustained_result['alerts_per_hour'] <= 50:
                print("\n🎉 SUCCESS! Model may be ready for clinical consideration.")
            else:
                print("\n🔄 Proceed to Step 2 for further improvements.")
        else:
            print("\n❌ Sustained prediction failed!")
    else:
        print("\n❌ Threshold optimization failed!")

if __name__ == "__main__":
    main()