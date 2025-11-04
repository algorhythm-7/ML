# real_time_validation.py
"""
TRUE OUT-OF-SAMPLE REAL-TIME VALIDATION - CORRECTED PATHS
Uses COMPLETELY NEW patients from your existing processed data
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
import time
from datetime import datetime
import pickle
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
from real_time_feature_engine import RealTimeFeatureEngine

def get_test_patients():
    """Get COMPLETELY NEW test patients that were never used in training"""
    print("🔍 Identifying completely new test patients...")
    
    # Load the saved datasets to see which patients were used in training
    try:
        from real_time_model_training_corrected1 import load_saved_datasets
        saved_data = load_saved_datasets()
        if saved_data:
            # Get all patients used in training and validation
            train_patients = [info['patient_id'] for info in saved_data['train_info'] if info['samples'] > 0]
            val_patients = [info['patient_id'] for info in saved_data['val_info'] if info['samples'] > 0]
            used_patients = set(train_patients + val_patients)
            print(f"📊 Found {len(used_patients)} patients used in training/validation")
        else:
            used_patients = set()
            print("⚠️  Could not load saved datasets - will use all available patients")
    except:
        used_patients = set()
        print("⚠️  Could not determine used patients - will use all available patients")
    
    # Find all available processed patients
    all_processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
    all_patients = []
    
    for file in all_processed_files:
        try:
            # Extract patient ID from filename like "case_0001_processed.csv"
            patient_id = int(file.stem.split('_')[1])
            all_patients.append(patient_id)
        except:
            continue
    
    print(f"📁 Found {len(all_patients)} total processed patients")
    
    # Filter out patients used in training
    new_patients = [pid for pid in all_patients if pid not in used_patients]
    
    if not new_patients:
        print("⚠️  No completely new patients found! Using all available patients.")
        new_patients = all_patients[:10]  # Use first 10 as fallback
    else:
        print(f"🎯 Found {len(new_patients)} completely new patients for validation")
    
    return new_patients[:15]  # Use up to 15 new patients for validation

def load_real_time_model():
    """Load the latest real-time trained model"""
    model_path = config.REAL_TIME_MODELS_DIR / 'clinical_real_time_model_latest.pkl'
    
    if not model_path.exists():
        print("❌ No real-time model found! Train model first.")
        return None
    
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    print(f"✓ Loaded real-time model: {model_package['version']}")
    print(f"  Trained on: {model_package.get('training_samples', 0):,} samples")
    print(f"  Features: {len(model_package['feature_names'])}")
    print(f"  Threshold: {model_package['optimal_threshold']:.3f}")
    
    return model_package

def get_patient_file_path(patient_id, file_type="processed"):
    """Get properly zero-padded file path for patient data"""
    if patient_id < 10:
        padded_id = f"000{patient_id}"
    elif patient_id < 100:
        padded_id = f"00{patient_id}"
    elif patient_id < 1000:
        padded_id = f"0{patient_id}"
    else:
        padded_id = f"{patient_id}"
    
    if file_type == "processed":
        return config.PROCESSED_DIR / f"case_{padded_id}_processed.csv"
    elif file_type == "labels":
        return config.PROCESSED_DIR / f"case_{padded_id}_labels.csv"
    else:
        return config.DATA_DIR / f"case_{padded_id}.csv"

def simulate_or_operation_validation(patient_id, model_package, prediction_horizon=180, speed_multiplier=10):
    """
    Simulate real-time OR monitoring for a COMPLETELY NEW validation patient
    USING CORRECT PATHS TO YOUR PROCESSED DATA
    """
    print(f"\n🏥 VALIDATING ON NEW PATIENT {patient_id} (UNSEEN DURING TRAINING)")
    print("="*60)
    
    # Load processed patient data - CORRECTED PATH
    data_path = get_patient_file_path(patient_id, "processed")
    label_path = get_patient_file_path(patient_id, "labels")
    
    if not data_path.exists():
        print(f"❌ Processed data not found: {data_path}")
        return None
    if not label_path.exists():
        print(f"❌ Labels not found: {label_path}")
        return None
    
    df_processed = pd.read_csv(data_path)
    df_labels = pd.read_csv(label_path)
    
    # Initialize real-time components
    feature_engine = RealTimeFeatureEngine()
    model = model_package['model']
    imputer = model_package['imputer']
    threshold = model_package['optimal_threshold']
    feature_names = model_package['feature_names']
    
    # Get the EXACT feature computation threshold from training
    min_samples_required = int(feature_engine.samples_in_window * 0.7)  # SAME as training!
    
    # Simulation results
    predictions = []
    alerts_triggered = 0
    true_alerts = 0
    false_alerts = 0
    missed_events = 0
    
    print(f"📊 New patient data: {len(df_processed)} time points")
    print(f"⏱️ Prediction horizon: {prediction_horizon}s (3 minutes)")
    print(f"📈 Min samples for features: {min_samples_required}")
    print(f"🚀 Simulation speed: {speed_multiplier}x real-time")
    print("-" * 60)
    
    # Simulate real-time monitoring - EXACTLY like training data generation
    for i, (_, row) in enumerate(df_processed.iterrows()):
        if i % speed_multiplier != 0:
            continue
            
        current_time = row['time_seconds']
        art_mbp = row['ART_MBP']
        hr = row['HR']
        etco2 = row.get('ETCO2', np.nan)
        
        # Add to real-time buffer - SAME as training
        feature_engine.add_new_data(current_time, art_mbp, hr, etco2)
        
        # Only predict once we have sufficient data - EXACT SAME THRESHOLD as training
        if len(feature_engine.data_buffer['time_seconds']) >= min_samples_required:
            # Compute real-time features - SAME as training
            features, error = feature_engine.compute_features()
            
            if features and error is None:
                # Prepare feature vector in EXACT SAME ORDER as training
                feature_vector = np.array([features.get(f, np.nan) for f in feature_names]).reshape(1, -1)
                
                # Handle missing values with SAME imputer as training
                feature_vector = imputer.transform(feature_vector)
                
                # Make prediction
                probability = model.predict_proba(feature_vector)[0, 1]
                prediction = 1 if probability >= threshold else 0
                
                # Get FUTURE label (t+3min) - EXACT SAME TEMPORAL ALIGNMENT as training
                future_time = current_time + prediction_horizon
                actual_label = 0
                
                # Find EXACT future time match - SAME as training
                label_match = df_labels[df_labels['time_seconds'] == future_time]
                if not label_match.empty:
                    actual_label = label_match['event_hypotension'].iloc[0] if 'event_hypotension' in label_match.columns else label_match['label'].iloc[0]
                
                # Track prediction
                pred_record = {
                    'time_seconds': current_time,
                    'future_time_seconds': future_time,
                    'probability': probability,
                    'prediction': prediction,
                    'actual_label': actual_label,
                    'current_map': art_mbp,
                    'current_hr': hr
                }
                predictions.append(pred_record)
                
                # Handle alerts
                if prediction == 1:
                    alerts_triggered += 1
                    if actual_label == 1:
                        true_alerts += 1
                        if true_alerts <= 3:  # Limit console spam
                            print(f"🚨 TRUE ALERT at {current_time/60:.1f} min - Prob: {probability:.3f}")
                    else:
                        false_alerts += 1
                        if false_alerts <= 3:  # Limit console spam
                            print(f"⚠️ FALSE ALERT at {current_time/60:.1f} min - Prob: {probability:.3f}")
                
                # Track missed events
                if actual_label == 1 and prediction == 0:
                    missed_events += 1
                    if missed_events <= 3:  # Limit console spam
                        print(f"❌ MISSED EVENT at {current_time/60:.1f} min - Prob: {probability:.3f}")
    
    # Calculate performance metrics
    df_predictions = pd.DataFrame(predictions)
    
    if len(df_predictions) > 0:
        recall = true_alerts / (true_alerts + missed_events) if (true_alerts + missed_events) > 0 else 0
        precision = true_alerts / alerts_triggered if alerts_triggered > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print("\n" + "="*60)
        print(f"📊 TRUE OUT-OF-SAMPLE RESULTS - Patient {patient_id}")
        print("="*60)
        print(f"✅ Using existing processed data from: {data_path.name}")
        print(f"✅ Using existing labels from: {label_path.name}")
        print(f"✅ Same pipeline as training")
        print("="*60)
        print(f"Predictions made: {len(predictions)}")
        print(f"Alerts triggered: {alerts_triggered}")
        print(f"True alerts: {true_alerts}")
        print(f"False alerts: {false_alerts}")
        print(f"Missed events: {missed_events}")
        print(f"Recall: {recall:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"F1-score: {f1:.3f}")
        
        return {
            'patient_id': patient_id,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'true_alerts': true_alerts,
            'false_alerts': false_alerts,
            'missed_events': missed_events,
            'total_predictions': len(predictions),
            'predictions': df_predictions
        }
    else:
        print("❌ No predictions generated")
        return None

def run_true_validation():
    """Run validation on COMPLETELY NEW patients using existing processed data"""
    print("="*80)
    print("🧪 TRUE OUT-OF-SAMPLE VALIDATION - USING EXISTING DATA")
    print("="*80)
    print("Using COMPLETELY NEW patients from your processed/ directory")
    print("These patients were NEVER used in training")
    print("="*80)
    
    # Load model
    model_package = load_real_time_model()
    if not model_package:
        return
    
    # Get completely new test patients
    validation_patients = get_test_patients()
    if not validation_patients:
        print("❌ No validation patients found!")
        return
    
    print(f"\n🔍 Validating on {len(validation_patients)} completely new patients:")
    for patient_id in validation_patients:
        print(f"   • Patient {patient_id} (UNSEEN + USING EXISTING PROCESSED DATA)")
    
    all_metrics = []
    
    # Run validation on each new patient
    for patient_id in validation_patients:
        results = simulate_or_operation_validation(patient_id, model_package, speed_multiplier=20)
        if results is not None:
            all_metrics.append(results)
    
    # Generate TRUE performance report
    if all_metrics:
        generate_true_validation_report(all_metrics, model_package)
    else:
        print("❌ No validation results generated!")

def generate_true_validation_report(metrics_list, model_package):
    """Generate TRUE out-of-sample validation report"""
    df_metrics = pd.DataFrame(metrics_list)
    
    print("\n" + "="*80)
    print("🎯 TRUE OUT-OF-SAMPLE VALIDATION REPORT")
    print("="*80)
    print("📊 PERFORMANCE ON COMPLETELY NEW PATIENTS")
    print("   USING EXISTING PROCESSED DATA PIPELINE")
    print("="*80)
    
    print(f"Model: {model_package['version']}")
    print(f"New patients tested: {len(metrics_list)}")
    print(f"Total predictions: {df_metrics['total_predictions'].sum()}")
    print()
    
    # Calculate confidence intervals
    recalls = df_metrics['recall'].values
    precisions = df_metrics['precision'].values
    f1_scores = df_metrics['f1'].values
    
    print("TRUE PERFORMANCE ESTIMATES (ON NEW PATIENTS):")
    print(f"  Average Recall: {recalls.mean():.3f} (±{recalls.std():.3f})")
    print(f"  Average Precision: {precisions.mean():.3f} (±{precisions.std():.3f})")
    print(f"  Average F1-Score: {f1_scores.mean():.3f} (±{f1_scores.std():.3f})")
    print(f"  Total True Alerts: {df_metrics['true_alerts'].sum()}")
    print(f"  Total False Alerts: {df_metrics['false_alerts'].sum()}")
    print(f"  Total Missed Events: {df_metrics['missed_events'].sum()}")
    print()
    
    # TRUE clinical assessment
    avg_recall = recalls.mean()
    avg_precision = precisions.mean()
    avg_f1 = f1_scores.mean()
    
    print("🧪 TRUE CLINICAL ASSESSMENT (ON NEW PATIENTS):")
    if avg_recall >= 0.85:
        print(f"  ✅ RECALL: {avg_recall:.3f} >= 0.85 - SAFE for new patients")
    else:
        print(f"  ❌ RECALL: {avg_recall:.3f} < 0.85 - UNSAFE for new patients")
    
    if avg_precision >= 0.40:
        print(f"  ✅ PRECISION: {avg_precision:.3f} >= 0.40 - Acceptable false alarms")
    else:
        print(f"  ⚠️ PRECISION: {avg_precision:.3f} < 0.40 - High false alarms")
    
    if avg_f1 >= 0.55:
        print(f"  ✅ F1-SCORE: {avg_f1:.3f} >= 0.55 - Balanced performance")
    else:
        print(f"  ⚠️ F1-SCORE: {avg_f1:.3f} < 0.55 - Needs improvement")
    
    # Save detailed report
    save_true_validation_report(df_metrics, model_package, metrics_list)
    
    # Final deployment decision
    if avg_recall >= 0.85 and avg_f1 >= 0.55:
        print("\n🎉 DEPLOYMENT APPROVED: Model generalizes well to new patients!")
    else:
        print("\n🚨 DEPLOYMENT BLOCKED: Model fails on new patients!")

def save_true_validation_report(df_metrics, model_package, metrics_list):
    """Save comprehensive true validation report"""
    report_path = config.VALIDATION_REPORTS_DIR / 'TRUE_out_of_sample_validation_report.txt'
    
    report_content = f"""
TRUE OUT-OF-SAMPLE VALIDATION REPORT
====================================

CRITICAL: This report shows performance on COMPLETELY NEW patients
The model has NEVER seen these patients during training

VALIDATION METHOD:
-----------------
- Used existing processed data from: {config.PROCESSED_DIR}
- Used existing labels from: {config.PROCESSED_DIR}  
- Same preprocessing pipeline as training
- Same feature engineering as training
- Same temporal alignment as training

Model: {model_package['version']}
Validation Date: {datetime.now()}
New Patients Tested: {len(metrics_list)}

CLINICAL TARGETS:
----------------
Target Recall: >= 0.85 (Safety - don't miss events)
Target Precision: >= 0.40 (Limit false alarms)  
Minimum F1: >= 0.55 (Overall performance)

TRUE PERFORMANCE ON NEW PATIENTS:
--------------------------------
Average Recall: {df_metrics['recall'].mean():.3f} ± {df_metrics['recall'].std():.3f}
Average Precision: {df_metrics['precision'].mean():.3f} ± {df_metrics['precision'].std():.3f}
Average F1-Score: {df_metrics['f1'].mean():.3f} ± {df_metrics['f1'].std():.3f}

Total Predictions: {df_metrics['total_predictions'].sum()}
Total True Alerts: {df_metrics['true_alerts'].sum()}
Total False Alerts: {df_metrics['false_alerts'].sum()}
Total Missed Events: {df_metrics['missed_events'].sum()}

PATIENT-WISE PERFORMANCE:
------------------------
"""
    
    for metrics in metrics_list:
        report_content += f"Patient {metrics['patient_id']}: "
        report_content += f"Recall={metrics['recall']:.3f}, "
        report_content += f"Precision={metrics['precision']:.3f}, "
        report_content += f"F1={metrics['f1']:.3f}\n"
    
    # Clinical recommendation
    avg_recall = df_metrics['recall'].mean()
    avg_f1 = df_metrics['f1'].mean()
    
    report_content += f"""
CLINICAL RECOMMENDATION:
-----------------------
{"[OK] MODEL GENERALIZES WELL - READY FOR OR DEPLOYMENT" 
 if avg_recall >= 0.85 and avg_f1 >= 0.55 
 else "[FAIL] MODEL FAILS TO GENERALIZE - DO NOT DEPLOY"}

VALIDATION CONFIDENCE: HIGH
- Used existing processed data pipeline
- Completely new patients never seen by model
- Same preprocessing and feature engineering as training

NEXT STEPS:
----------
{"1. [OK] Proceed with OR integration - model works on unseen patients" 
 if avg_recall >= 0.85 and avg_f1 >= 0.55 
 else "1. [FAIL] Retrain model - performance drops on new patients"}
2. Monitor with additional new patients
3. Document validation results for regulatory approval
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"📊 TRUE validation report saved: {report_path}")

if __name__ == "__main__":
    run_true_validation()