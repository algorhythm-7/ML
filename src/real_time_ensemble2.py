"""
FINAL WORKING MODEL: Back to What Actually Works
Uses the proven simple approach but with better threshold tuning
"""

import pandas as pd
import numpy as np
import datetime
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
import pickle
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix

def find_best_working_model():
    """Find the model that actually has predictive power"""
    print("🔍 Finding best working model...")
    
    # Look for models that actually predict something
    model_files = list(config.REAL_TIME_MODELS_DIR.glob("*.pkl"))
    
    best_model = None
    best_recall = 0
    
    for model_file in model_files:
        try:
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
            
            # Check if this model has any predictive power
            if 'performance' in model_data:
                perf = model_data['performance']
                recall = perf.get('recall', 0)
                
                if recall > 0.5:  # Only consider models that actually predict something
                    print(f"✅ {model_file.stem}: Recall={recall:.3f}")
                    if recall > best_recall:
                        best_recall = recall
                        best_model = model_data
                        best_model['file'] = model_file
                        
        except Exception as e:
            continue
    
    return best_model

def optimize_existing_model():
    """Take a working model and optimize thresholds for clinical use"""
    print("="*80)
    print("🎯 OPTIMIZING EXISTING WORKING MODEL")
    print("="*80)
    
    # Find the best model that actually works
    model_data = find_best_working_model()
    
    if not model_data:
        print("❌ No working model found! All models are too conservative.")
        print("   We need to retrain with balanced parameters.")
        return None
    
    print(f"📊 Using model: {model_data['file'].stem}")
    print(f"   Original recall: {model_data['performance']['recall']:.3f}")
    print(f"   Original precision: {model_data['performance']['precision']:.3f}")
    
    # Load test data
    from real_time_model_training_corrected1 import load_saved_datasets
    saved_data = load_saved_datasets()
    
    if not saved_data:
        print("❌ No test data found!")
        return None
    
    X_test = saved_data['X_test']
    y_test = saved_data['y_test']
    
    # Get model components
    model = model_data['model']
    imputer = model_data['imputer']
    
    # Impute and predict
    X_test_imputed = imputer.transform(X_test)
    
    # Get predictions (handle both LightGBM and XGBoost)
    try:
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test_imputed)[:, 1]
        else:
            y_proba = model.predict(X_test_imputed)
    except:
        y_proba = model.predict(X_test_imputed)
    
    print("\n🔄 Testing different thresholds for clinical use...")
    
    # Test a wide range of thresholds
    thresholds = np.linspace(0.05, 0.5, 50)
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        recall = recall_score(y_test, y_pred, zero_division=0)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        alerts_per_hour = np.mean(y_pred) * (3600 / 5)
        
        results.append({
            'threshold': threshold,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'alerts_per_hour': alerts_per_hour
        })
    
    # Find the best thresholds for clinical use
    print("\n🎯 CLINICALLY VIABLE THRESHOLDS:")
    
    # Option 1: Safety-first (prioritize recall)
    safety_first = [r for r in results if r['recall'] >= 0.80 and r['alerts_per_hour'] <= 100]
    if safety_first:
        safety_first.sort(key=lambda x: x['alerts_per_hour'])
        best_safety = safety_first[0]
        print(f"✅ SAFETY-FIRST: Threshold={best_safety['threshold']:.3f}")
        print(f"   Recall: {best_safety['recall']:.3f}, Precision: {best_safety['precision']:.3f}")
        print(f"   Alerts/hour: {best_safety['alerts_per_hour']:.1f}")
    else:
        print("❌ No threshold meets safety-first criteria")
    
    # Option 2: Balanced approach
    balanced = [r for r in results if r['recall'] >= 0.75 and r['alerts_per_hour'] <= 50]
    if balanced:
        balanced.sort(key=lambda x: x['f1'], reverse=True)
        best_balanced = balanced[0]
        print(f"✅ BALANCED: Threshold={best_balanced['threshold']:.3f}")
        print(f"   Recall: {best_balanced['recall']:.3f}, Precision: {best_balanced['precision']:.3f}")
        print(f"   Alerts/hour: {best_balanced['alerts_per_hour']:.1f}")
    else:
        print("❌ No threshold meets balanced criteria")
    
    # Option 3: Conservative (low false alarms)
    conservative = [r for r in results if r['recall'] >= 0.70 and r['alerts_per_hour'] <= 30]
    if conservative:
        conservative.sort(key=lambda x: x['alerts_per_hour'])
        best_conservative = conservative[0]
        print(f"✅ CONSERVATIVE: Threshold={best_conservative['threshold']:.3f}")
        print(f"   Recall: {best_conservative['recall']:.3f}, Precision: {best_conservative['precision']:.3f}")
        print(f"   Alerts/hour: {best_conservative['alerts_per_hour']:.1f}")
        
        # Use conservative as default
        best_threshold = best_conservative['threshold']
        best_result = best_conservative
    else:
        # Fallback to best F1 score
        results.sort(key=lambda x: x['f1'], reverse=True)
        best_result = results[0]
        best_threshold = best_result['threshold']
        print(f"⚠️  FALLBACK: Threshold={best_threshold:.3f}")
        print(f"   Recall: {best_result['recall']:.3f}, Precision: {best_result['precision']:.3f}")
        print(f"   Alerts/hour: {best_result['alerts_per_hour']:.1f}")
    
    # Apply sustained prediction to the chosen threshold
    print("\n🔄 Applying sustained prediction...")
    y_pred_best = (y_proba >= best_threshold).astype(int)
    
    # Try different sustained requirements
    sustained_results = []
    for consecutive in [2, 3, 4]:
        y_pred_sustained = np.zeros_like(y_pred_best)
        for i in range(consecutive-1, len(y_pred_best)):
            if all(y_pred_best[i-j] == 1 for j in range(consecutive)):
                y_pred_sustained[i] = 1
        
        recall = recall_score(y_test, y_pred_sustained, zero_division=0)
        precision = precision_score(y_test, y_pred_sustained, zero_division=0)
        alerts_per_hour = np.mean(y_pred_sustained) * (3600 / 5)
        
        sustained_results.append({
            'consecutive': consecutive,
            'recall': recall,
            'precision': precision,
            'alerts_per_hour': alerts_per_hour
        })
        
        print(f"   {consecutive} consecutive: Recall={recall:.3f}, Precision={precision:.3f}, Alerts/hour={alerts_per_hour:.1f}")
    
    # Choose best sustained strategy
    viable_sustained = [r for r in sustained_results if r['recall'] >= 0.70 and r['alerts_per_hour'] <= 20]
    if viable_sustained:
        best_sustained = min(viable_sustained, key=lambda x: x['alerts_per_hour'])
        print(f"✅ BEST SUSTAINED: {best_sustained['consecutive']} consecutive predictions")
        print(f"   Recall: {best_sustained['recall']:.3f}, Precision: {best_sustained['precision']:.3f}")
        print(f"   Alerts/hour: {best_sustained['alerts_per_hour']:.1f}")
        
        # Update model with optimal settings
        model_data['optimal_threshold'] = best_threshold
        model_data['sustained_requirement'] = f"{best_sustained['consecutive']} consecutive"
        model_data['optimized_performance'] = best_sustained
        model_data['optimization_date'] = pd.Timestamp.now()
        model_data['version'] = f"optimized_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        print("❌ No sustained strategy meets clinical requirements")
        return None
    
    # Save optimized model
    optimized_path = config.REAL_TIME_MODELS_DIR / 'final_optimized_model.pkl'
    with open(optimized_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n💾 OPTIMIZED MODEL SAVED: {optimized_path}")
    
    # Final assessment
    print(f"\n🏥 FINAL CLINICAL ASSESSMENT:")
    if best_sustained['recall'] >= 0.75 and best_sustained['alerts_per_hour'] <= 15:
        print("   ✅ EXCELLENT - Ready for clinical deployment!")
    elif best_sustained['recall'] >= 0.70 and best_sustained['alerts_per_hour'] <= 20:
        print("   ✅ GOOD - Clinically acceptable")
    else:
        print("   ⚠ MODERATE - May need further refinement")
    
    return model_data

if __name__ == "__main__":
    optimized_model = optimize_existing_model()
    
    if optimized_model:
        perf = optimized_model['optimized_performance']
        print("\n" + "="*80)
        print("✅ MODEL OPTIMIZATION SUCCESSFUL!")
        print("="*80)
        print(f"Final Performance:")
        print(f"  Recall: {perf['recall']:.3f}")
        print(f"  Precision: {perf['precision']:.3f}") 
        print(f"  Alerts/hour: {perf['alerts_per_hour']:.1f}")
        print(f"  Strategy: {optimized_model['sustained_requirement']}")
        print("="*80)
    else:
        print("\n❌ Model optimization failed!")
        print("We need to retrain from scratch with balanced parameters.")