# resume_training.py
"""
RESUME Training from Saved Model - Fixes documentation error
"""

import pickle
import datetime
import json
from pathlib import Path
import sys
import warnings
import numpy as np
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def convert_numpy_types(obj):
    """
    Convert numpy data types to native Python types for JSON serialization
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def fix_model_documentation(model_path):
    """Fix the documentation formatting error in saved model"""
    print(f"🔄 Loading model from: {model_path}")
    
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    print(f"✓ Loaded model: {model_package['version']}")
    
    # Fix the documentation
    print("📝 Fixing documentation formatting...")
    save_clinical_documentation(model_package, model_path)
    
    print("✅ Documentation fixed successfully!")
    return model_package

def convert_numpy_types(obj):
    """
    Convert numpy data types to native Python types for JSON serialization
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def save_clinical_documentation(model_package, model_path):
    """Save comprehensive clinical documentation - FULLY CORRECTED"""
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
- Target Recall: >= {TARGET_RECALL}
- Target Precision: >= {TARGET_PRECISION}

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
{"[OK] MEETS CLINICAL TARGETS" if model_package['validation_performance']['recall'] >= TARGET_RECALL and model_package['validation_performance']['f1'] >= MIN_F1 else "[FAIL] DOES NOT MEET CLINICAL TARGETS"}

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
    
    # FIX: Use UTF-8 encoding
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(doc_content)
    
    # Also save as JSON for programmatic access - WITH NUMPY CONVERSION
    json_path = config.DOCUMENTATION_DIR / f'clinical_model_metrics_{model_package["version"]}.json'
    
    # Convert numpy types to native Python types for JSON serialization
    json_data = {
        'validation_performance': convert_numpy_types(model_package['validation_performance']),
        'test_performance': convert_numpy_types(model_package['test_performance']) if model_package['test_performance'] else None,
        'clinical_targets_met': (
            model_package['validation_performance']['recall'] >= TARGET_RECALL and
            model_package['validation_performance']['f1'] >= MIN_F1
        )
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    print(f"📝 Clinical documentation saved:")
    print(f"   Documentation: {doc_path}")
    print(f"   Metrics: {json_path}")

def print_performance_summary(model_package):
    """Print performance summary"""
    print("\n" + "="*80)
    print("📊 MODEL PERFORMANCE SUMMARY")
    print("="*80)
    
    val = model_package['validation_performance']
    test = model_package['test_performance']
    
    print("VALIDATION SET:")
    print(f"  Recall: {val['recall']:.3f} (Target: >=0.85)")
    print(f"  Precision: {val['precision']:.3f} (Target: >=0.40)") 
    print(f"  F1-Score: {val['f1']:.3f} (Target: >=0.55)")
    print(f"  Specificity: {val['specificity']:.3f}")
    
    if test:
        print("\nTEST SET:")
        print(f"  Recall: {test['recall']:.3f}")
        print(f"  Precision: {test['precision']:.3f}")
        print(f"  F1-Score: {test['f1']:.3f}")
    
    print(f"\nOptimal Threshold: {model_package['optimal_threshold']:.3f}")
    print(f"Class Weight: {model_package['class_weight']:.2f}")
    
    # Clinical assessment
    meets_recall = val['recall'] >= 0.85
    meets_f1 = val['f1'] >= 0.55
    
    print(f"\n🧪 CLINICAL ASSESSMENT:")
    print(f"  Recall Target: {'[OK] MET' if meets_recall else '[FAIL] NOT MET'}")
    print(f"  F1 Target: {'[OK] MET' if meets_f1 else '[FAIL] NOT MET'}")
    print(f"  Overall: {'[OK] APPROVED' if meets_recall and meets_f1 else '[FAIL] NEEDS IMPROVEMENT'}")

if __name__ == "__main__":
    print("🔄 RESUME TRAINING COMPLETION")
    print("="*80)
    
    # Use the latest model that was saved
    model_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    
    if not model_path.exists():
        print("❌ No saved model found! Run training first.")
        exit(1)
    
    try:
        # Fix the documentation
        model_package = fix_model_documentation(model_path)
        
        # Print performance summary
        print_performance_summary(model_package)
        
        print("\n" + "="*80)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("Next steps:")
        print("1. Run real-time validation on new patients")
        print("2. Review clinical documentation")
        print("3. Proceed to OR simulation testing")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()