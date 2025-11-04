# diagnostic_script.py
"""
COMPREHENSIVE DIAGNOSTIC SCRIPT for VitalDB Hypotension Prediction Project
Verifies data access, file structures, temporal alignment, and feature computation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def check_directory_structure():
    """Verify all required directories exist"""
    print("="*80)
    print("📁 DIRECTORY STRUCTURE VERIFICATION")
    print("="*80)
    
    directories = [
        config.DATA_DIR,
        config.PROCESSED_DIR,
        config.REAL_TIME_MODELS_DIR,
        config.STREAMING_FEATURES_DIR,
        config.VALIDATION_REPORTS_DIR,
        config.DOCUMENTATION_DIR,
        config.REAL_TIME_SIMULATIONS_DIR,
        config.RESULTS_DIR,
        config.MODELS_DIR
    ]
    
    all_exist = True
    for directory in directories:
        exists = directory.exists()
        status = "✅" if exists else "❌"
        print(f"{status} {directory.name}: {directory}")
        if not exists:
            all_exist = False
    
    return all_exist

def check_file_naming_patterns():
    """Verify file naming conventions in data/ and processed/ directories"""
    print("\n" + "="*80)
    print("📄 FILE NAMING PATTERN VERIFICATION")
    print("="*80)
    
    # Check data directory files
    data_files = list(config.DATA_DIR.glob("case_*.csv"))
    raw_files = [f for f in data_files if '_processed' not in f.name and '_labels' not in f.name]
    
    print(f"Raw data files found: {len(raw_files)}")
    
    if raw_files:
        sample_files = raw_files[:5]  # Check first 5 files
        print("\nSample raw files:")
        for file in sample_files:
            print(f"  {file.name}")
        
        # Check naming pattern
        pattern_issues = []
        for file in raw_files:
            if not file.name.startswith('case_') or not file.name.endswith('.csv'):
                pattern_issues.append(file.name)
            # Check if it's 4-digit zero-padded
            try:
                case_num = file.stem.split('_')[1]
                if len(case_num) != 4 or not case_num.isdigit():
                    pattern_issues.append(file.name)
            except:
                pattern_issues.append(file.name)
        
        if pattern_issues:
            print(f"❌ Naming pattern issues found in {len(pattern_issues)} files")
            for issue in pattern_issues[:5]:
                print(f"  - {issue}")
        else:
            print("✅ All raw files follow naming convention: case_XXXX.csv")
    
    # Check processed directory files
    processed_files = list(config.PROCESSED_DIR.glob("case_*.csv"))
    label_files = [f for f in processed_files if '_labels' in f.name]
    processed_data_files = [f for f in processed_files if '_processed' in f.name]
    
    print(f"\nProcessed data files: {len(processed_data_files)}")
    print(f"Label files: {len(label_files)}")
    
    if processed_data_files:
        print("\nSample processed files:")
        for file in processed_data_files[:3]:
            print(f"  {file.name}")
    
    if label_files:
        print("\nSample label files:")
        for file in label_files[:3]:
            print(f"  {file.name}")
    
    return len(raw_files) > 0

def verify_data_consistency(patient_id=1):
    """Verify data consistency for a sample patient"""
    print("\n" + "="*80)
    print("🔍 DATA CONSISTENCY VERIFICATION")
    print("="*80)
    
    # Get file paths with proper zero-padding
    def get_patient_paths(pid):
        if pid < 10:
            prefix = f"000{pid}"
        elif pid < 100:
            prefix = f"00{pid}"
        elif pid < 1000:
            prefix = f"0{pid}"
        else:
            prefix = f"{pid}"
        
        raw_path = config.DATA_DIR / f"case_{prefix}.csv"
        processed_path = config.PROCESSED_DIR / f"case_{prefix}_processed.csv"
        label_path = config.PROCESSED_DIR / f"case_{prefix}_labels.csv"
        
        return raw_path, processed_path, label_path
    
    raw_path, processed_path, label_path = get_patient_paths(patient_id)
    
    print(f"Checking patient {patient_id}:")
    print(f"  Raw: {raw_path.name} - {'✅' if raw_path.exists() else '❌'}")
    print(f"  Processed: {processed_path.name} - {'✅' if processed_path.exists() else '❌'}")
    print(f"  Labels: {label_path.name} - {'✅' if label_path.exists() else '❌'}")
    
    checks_passed = True
    
    # Check raw data
    if raw_path.exists():
        try:
            df_raw = pd.read_csv(raw_path)
            print(f"\n📊 Raw Data Analysis:")
            print(f"  Shape: {df_raw.shape}")
            print(f"  Columns: {list(df_raw.columns)}")
            print(f"  Time range: {df_raw['time_seconds'].min():.1f} - {df_raw['time_seconds'].max():.1f} seconds")
            print(f"  Duration: {(df_raw['time_seconds'].max() - df_raw['time_seconds'].min())/60:.1f} minutes")
            
            # Check required columns
            required_cols = ['time_seconds', 'ART_MBP', 'HR']
            missing_cols = [col for col in required_cols if col not in df_raw.columns]
            if missing_cols:
                print(f"  ❌ Missing columns: {missing_cols}")
                checks_passed = False
            else:
                print(f"  ✅ All required columns present")
                
                # Check data quality
                map_stats = df_raw['ART_MBP'].describe()
                hr_stats = df_raw['HR'].describe()
                print(f"  ART_MBP stats: mean={map_stats['mean']:.1f}, range=[{map_stats['min']:.1f}, {map_stats['max']:.1f}]")
                print(f"  HR stats: mean={hr_stats['mean']:.1f}, range=[{hr_stats['min']:.1f}, {hr_stats['max']:.1f}]")
                
        except Exception as e:
            print(f"  ❌ Error reading raw data: {e}")
            checks_passed = False
    
    # Check processed data
    if processed_path.exists():
        try:
            df_processed = pd.read_csv(processed_path)
            print(f"\n🔄 Processed Data Analysis:")
            print(f"  Shape: {df_processed.shape}")
            print(f"  Columns: {list(df_processed.columns)}")
            
            # Check if data is normalized
            if 'ART_MBP' in df_processed.columns:
                map_range = df_processed['ART_MBP'].max() - df_processed['ART_MBP'].min()
                if map_range < 5:  # Likely normalized
                    print(f"  ✅ Data appears normalized (MAP range: {map_range:.3f})")
                else:
                    print(f"  ⚠ Data may not be normalized (MAP range: {map_range:.1f})")
                    
        except Exception as e:
            print(f"  ❌ Error reading processed data: {e}")
            checks_passed = False
    
    # Check labels
    if label_path.exists():
        try:
            df_labels = pd.read_csv(label_path)
            print(f"\n🏷️ Label Data Analysis:")
            print(f"  Shape: {df_labels.shape}")
            print(f"  Columns: {list(df_labels.columns)}")
            
            if 'label' in df_labels.columns:
                positive_count = df_labels['label'].sum()
                positive_ratio = positive_count / len(df_labels)
                print(f"  Positive labels: {positive_count}/{len(df_labels)} ({positive_ratio:.1%})")
                
                if 'time_seconds' in df_labels.columns:
                    print(f"  Time range: {df_labels['time_seconds'].min():.1f} - {df_labels['time_seconds'].max():.1f} seconds")
            
        except Exception as e:
            print(f"  ❌ Error reading label data: {e}")
            checks_passed = False
    
    return checks_passed

def test_feature_engine_computation():
    """Test the real-time feature engine with sample data"""
    print("\n" + "="*80)
    print("⚙️ FEATURE ENGINE COMPUTATION TEST")
    print("="*80)
    
    try:
        from src.real_time_feature_engine import RealTimeFeatureEngine
        from src.real_time_improved_fe import ImprovedRealTimeFeatureEngine
        
        # Test basic feature engine
        basic_engine = RealTimeFeatureEngine()
        
        # Simulate streaming data
        print("Testing Basic Feature Engine...")
        test_data = []
        for i in range(20):  # 100 seconds of data at 5s intervals
            time = i * 5
            map_val = 75 + 5 * np.sin(time/30)  # Simulated MAP with some variation
            hr_val = 70 + 3 * np.cos(time/25)   # Simulated HR
            etco2_val = 35 + 2 * np.sin(time/40) # Simulated ETCO2
            
            basic_engine.add_new_data(time, map_val, hr_val, etco2_val)
            test_data.append((time, map_val, hr_val, etco2_val))
        
        # Compute features
        features, error = basic_engine.compute_features()
        
        if features and not error:
            print(f"✅ Basic Feature Engine: Computed {len(features)} features")
            print(f"   Sample features: ART_MBP_mean={features.get('ART_MBP_mean', 'N/A'):.2f}, "
                  f"HR_mean={features.get('HR_mean', 'N/A'):.2f}")
        else:
            print(f"❌ Basic Feature Engine failed: {error}")
            return False
        
        # Test enhanced feature engine
        print("\nTesting Enhanced Feature Engine...")
        enhanced_engine = ImprovedRealTimeFeatureEngine()
        
        for time, map_val, hr_val, etco2_val in test_data:
            enhanced_engine.add_new_data(time, map_val, hr_val, etco2_val)
        
        enhanced_features, enhanced_error = enhanced_engine.compute_enhanced_features()
        
        if enhanced_features and not enhanced_error:
            print(f"✅ Enhanced Feature Engine: Computed {len(enhanced_features)} features")
            # Check for enhanced features
            enhanced_feature_count = len([k for k in enhanced_features.keys() 
                                        if k not in features.keys()])
            print(f"   Additional enhanced features: {enhanced_feature_count}")
            
            # Show some enhanced features
            sample_enhanced = ['map_trend_slope', 'map_dip_magnitude', 'hr_map_decoupling']
            for feat in sample_enhanced:
                if feat in enhanced_features:
                    print(f"   {feat}: {enhanced_features[feat]:.3f}")
                    
        else:
            print(f"❌ Enhanced Feature Engine failed: {enhanced_error}")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Feature engine test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_saved_datasets():
    """Check for existing saved datasets to avoid regeneration"""
    print("\n" + "="*80)
    print("💾 SAVED DATASETS CHECK")
    print("="*80)
    
    dataset_files = list(config.PROCESSED_DIR.glob("real_time_datasets_*.pkl"))
    latest_path = config.PROCESSED_DIR / "real_time_datasets_latest.pkl"
    
    if dataset_files:
        print(f"Found {len(dataset_files)} saved dataset files:")
        for file in sorted(dataset_files)[-3:]:  # Show last 3
            print(f"  📁 {file.name}")
    
    if latest_path.exists():
        try:
            import pickle
            with open(latest_path, 'rb') as f:
                saved_data = pickle.load(f)
            
            print(f"\n✅ Latest dataset loaded successfully:")
            print(f"   Timestamp: {saved_data.get('timestamp', 'Unknown')}")
            print(f"   Total samples: {saved_data.get('total_samples', 0):,}")
            print(f"   Training: {len(saved_data.get('X_train', [])):,}")
            print(f"   Validation: {len(saved_data.get('X_val', [])):,}")
            print(f"   Test: {len(saved_data.get('X_test', [])):,}")
            
            return True
        except Exception as e:
            print(f"❌ Error loading saved dataset: {e}")
            return False
    else:
        print("❌ No saved datasets found")
        return False

def verify_model_files():
    """Check for existing trained models"""
    print("\n" + "="*80)
    print("🤖 TRAINED MODELS CHECK")
    print("="*80)
    
    # Check real-time models
    real_time_models = list(config.REAL_TIME_MODELS_DIR.glob("*.pkl"))
    original_models = list(config.MODELS_DIR.glob("*.pkl"))
    
    print(f"Real-time models: {len(real_time_models)}")
    print(f"Original models: {len(original_models)}")
    
    if real_time_models:
        print("\nReal-time model files:")
        for model_file in sorted(real_time_models)[-5:]:  # Last 5 models
            print(f"  🤖 {model_file.name}")
    
    # Check if we can load a model
    latest_real_time = config.REAL_TIME_MODELS_DIR / "clinical_real_time_model_latest.pkl"
    if latest_real_time.exists():
        try:
            import pickle
            with open(latest_real_time, 'rb') as f:
                model_package = pickle.load(f)
            
            print(f"\n✅ Latest real-time model loaded:")
            print(f"   Version: {model_package.get('version', 'Unknown')}")
            print(f"   Training date: {model_package.get('training_date', 'Unknown')}")
            print(f"   Features: {len(model_package.get('feature_names', []))}")
            
            if 'validation_performance' in model_package:
                perf = model_package['validation_performance']
                print(f"   Performance: Recall={perf.get('recall', 0):.3f}, "
                      f"Precision={perf.get('precision', 0):.3f}")
                      
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    else:
        print("❌ No latest real-time model found")
        return False

def main():
    """Run comprehensive diagnostic"""
    print("🚀 STARTING COMPREHENSIVE DIAGNOSTIC...")
    print("This will verify all project components are working correctly")
    print("="*80)
    
    results = {}
    
    # Run all diagnostics
    results['directory_structure'] = check_directory_structure()
    results['file_naming'] = check_file_naming_patterns()
    results['data_consistency'] = verify_data_consistency(patient_id=1)
    results['feature_engine'] = test_feature_engine_computation()
    results['saved_datasets'] = check_saved_datasets()
    results['model_files'] = verify_model_files()
    
    # Summary
    print("\n" + "="*80)
    print("📋 DIAGNOSTIC SUMMARY")
    print("="*80)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name.replace('_', ' ').title()}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 ALL SYSTEMS GO! Project structure is healthy.")
        print("Ready to proceed with model training and validation.")
    else:
        print(f"\n⚠️ {total - passed} issues found that need attention.")
        print("Please address the failed tests before proceeding.")
    
    print("="*80)

if __name__ == "__main__":
    main()