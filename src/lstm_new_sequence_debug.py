# sequence_generation_debug.py
"""
DETAILED DEBUGGING OF SEQUENCE GENERATION FAILURE
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def debug_single_patient(patient_id="0001"):
    """Debug sequence generation for a single patient"""
    print(f"🔍 DEBUGGING PATIENT {patient_id}")
    print("="*60)
    
    # File paths
    processed_path = config.PROCESSED_DIR / f"case_{patient_id}_processed.csv"
    label_path = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
    
    print(f"📁 Processed file: {processed_path.exists()}")
    print(f"📁 Label file: {label_path.exists()}")
    
    if not processed_path.exists() or not label_path.exists():
        print("❌ Missing files!")
        return False
    
    # Load data
    df_processed = pd.read_csv(processed_path)
    df_labels = pd.read_csv(label_path)
    
    print(f"📊 Processed data shape: {df_processed.shape}")
    print(f"📊 Label data shape: {df_labels.shape}")
    
    # Check columns
    print(f"🔍 Processed columns: {list(df_processed.columns)}")
    print(f"🔍 Label columns: {list(df_labels.columns)}")
    
    # Check for required columns
    required_processed = ['time_seconds', 'ART_MBP', 'HR', 'ETCO2']
    required_labels = ['time_seconds', 'label']
    
    missing_processed = [col for col in required_processed if col not in df_processed.columns]
    missing_labels = [col for col in required_labels if col not in df_labels.columns]
    
    if missing_processed:
        print(f"❌ Missing processed columns: {missing_processed}")
    if missing_labels:
        print(f"❌ Missing label columns: {missing_labels}")
    
    if missing_processed or missing_labels:
        return False
    
    # Check data quality
    print(f"🔍 Processed data info:")
    print(f"   Time range: {df_processed['time_seconds'].min():.1f} to {df_processed['time_seconds'].max():.1f}")
    print(f"   Duration: {(df_processed['time_seconds'].max() - df_processed['time_seconds'].min())/60:.1f} minutes")
    
    # Check NaN values
    nan_counts = df_processed[['ART_MBP', 'HR', 'ETCO2']].isna().sum()
    print(f"   NaN counts: {dict(nan_counts)}")
    
    # Check label distribution
    print(f"🔍 Label info:")
    print(f"   Time range: {df_labels['time_seconds'].min():.1f} to {df_labels['time_seconds'].max():.1f}")
    print(f"   Positive labels: {df_labels['label'].sum()} out of {len(df_labels)} ({df_labels['label'].mean()*100:.1f}%)")
    
    # Check if times overlap
    processed_times = set(df_processed['time_seconds'].astype(int))
    label_times = set(df_labels['time_seconds'].astype(int))
    overlap = processed_times.intersection(label_times)
    
    print(f"🔍 Time alignment:")
    print(f"   Processed unique times: {len(processed_times)}")
    print(f"   Label unique times: {len(label_times)}")
    print(f"   Overlapping times: {len(overlap)}")
    
    # Check sequence generation parameters
    sequence_length = 60
    prediction_horizon = 36
    sampling_rate = 5
    
    print(f"🔍 Sequence generation feasibility:")
    total_positions = len(df_processed) - sequence_length - prediction_horizon
    print(f"   Possible sequence positions: {total_positions}")
    
    if total_positions <= 0:
        print("❌ Not enough data for even one sequence!")
        return False
    
    # Test sequence creation manually
    print(f"🔍 Testing manual sequence creation...")
    
    vital_data = df_processed[['ART_MBP', 'HR', 'ETCO2']].values
    time_values = df_processed['time_seconds'].values
    
    # Create label lookup
    label_lookup = {}
    for _, row in df_labels.iterrows():
        label_lookup[int(row['time_seconds'])] = row['label']
    
    sequences_created = 0
    problems = []
    
    for i in range(sequence_length, min(sequence_length + 100, len(df_processed) - prediction_horizon)):
        current_time = time_values[i]
        
        # Extract sequence
        sequence = vital_data[i - sequence_length:i]
        
        # Check NaN
        nan_count = np.isnan(sequence).sum()
        nan_percent = (nan_count / sequence.size) * 100
        
        # Find future time for label
        future_time = current_time + (prediction_horizon * sampling_rate)
        
        # Find closest label
        label_times = np.array(list(label_lookup.keys()))
        time_diffs = np.abs(label_times - future_time)
        
        if len(label_times) == 0:
            problems.append("No label times available")
            continue
            
        closest_idx = np.argmin(time_diffs)
        closest_diff = time_diffs[closest_idx]
        
        if closest_diff > 10:  # 10-second tolerance
            problems.append(f"Label time mismatch: {closest_diff:.1f}s")
            continue
        
        if nan_percent > 5:
            problems.append(f"Too many NaN: {nan_percent:.1f}%")
            continue
        
        sequences_created += 1
    
    print(f"   Test sequences created: {sequences_created}/100")
    if problems:
        print(f"   Common problems: {set(problems)}")
    
    return sequences_created > 0

def check_all_patients_sample():
    """Check a sample of patients to identify common patterns"""
    print("\n" + "="*60)
    print("CHECKING SAMPLE OF PATIENTS")
    print("="*60)
    
    processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
    
    sample_size = min(5, len(processed_files))
    results = []
    
    for i, proc_file in enumerate(processed_files[:sample_size]):
        patient_id = proc_file.stem.split('_')[1]
        print(f"\n🔍 Patient {patient_id}:")
        
        try:
            # Quick check without full sequence generation
            processed_path = config.PROCESSED_DIR / f"case_{patient_id}_processed.csv"
            label_path = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
            
            if not processed_path.exists() or not label_path.exists():
                print("   ❌ Missing files")
                results.append((patient_id, "missing_files"))
                continue
            
            df_processed = pd.read_csv(processed_path)
            df_labels = pd.read_csv(label_path)
            
            # Basic checks
            has_required_cols = all(col in df_processed.columns for col in ['time_seconds', 'ART_MBP', 'HR', 'ETCO2'])
            has_label_cols = all(col in df_labels.columns for col in ['time_seconds', 'label'])
            
            if not has_required_cols:
                print("   ❌ Missing required columns")
                results.append((patient_id, "missing_columns"))
                continue
                
            if not has_label_cols:
                print("   ❌ Missing label columns")
                results.append((patient_id, "missing_label_columns"))
                continue
            
            # Data length check
            sequence_length = 60
            prediction_horizon = 36
            min_required = sequence_length + prediction_horizon + 1
            
            if len(df_processed) < min_required:
                print(f"   ❌ Insufficient data: {len(df_processed)} < {min_required}")
                results.append((patient_id, "insufficient_data"))
                continue
            
            # Time alignment check
            processed_times = set(df_processed['time_seconds'].astype(int))
            label_times = set(df_labels['time_seconds'].astype(int))
            overlap = len(processed_times.intersection(label_times))
            
            if overlap == 0:
                print("   ❌ No time overlap between processed and label data")
                results.append((patient_id, "no_time_overlap"))
                continue
            
            print(f"   ✅ Looks good - {len(df_processed)} samples, {overlap} time matches")
            results.append((patient_id, "ok"))
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            results.append((patient_id, f"error: {str(e)}"))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY OF SAMPLE CHECK")
    print("="*60)
    
    from collections import Counter
    result_counts = Counter([r[1] for r in results])
    
    for result_type, count in result_counts.items():
        print(f"   {result_type}: {count} patients")
    
    return results

def check_preprocessing_issue():
    """Check if preprocessing is the root cause"""
    print("\n" + "="*60)
    print("CHECKING PREPROCESSING ISSUES")
    print("="*60)
    
    # Check if processed files exist and have expected structure
    processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
    label_files = list(config.PROCESSED_DIR.glob("case_*_labels.csv"))
    
    print(f"📁 Found {len(processed_files)} processed files")
    print(f"📁 Found {len(label_files)} label files")
    
    if len(processed_files) == 0:
        print("❌ No processed files found! Preprocessing may have failed.")
        return False
    
    # Check one processed file in detail
    sample_file = processed_files[0]
    df_sample = pd.read_csv(sample_file)
    
    print(f"🔍 Sample processed file: {sample_file.name}")
    print(f"   Shape: {df_sample.shape}")
    print(f"   Columns: {list(df_sample.columns)}")
    print(f"   Time column range: {df_sample['time_seconds'].min()} to {df_sample['time_seconds'].max()}")
    
    # Check if data is normalized (should be between -1 and 1 roughly)
    vital_stats = {}
    for col in ['ART_MBP', 'HR', 'ETCO2']:
        if col in df_sample.columns:
            data = df_sample[col].dropna()
            vital_stats[col] = {
                'min': data.min(),
                'max': data.max(), 
                'mean': data.mean(),
                'std': data.std(),
                'nan_count': df_sample[col].isna().sum()
            }
    
    print("🔍 Vital sign statistics (should be normalized):")
    for col, stats in vital_stats.items():
        print(f"   {col}: min={stats['min']:.3f}, max={stats['max']:.3f}, mean={stats['mean']:.3f}, std={stats['std']:.3f}, NaN={stats['nan_count']}")
    
    # Check if data looks normalized
    is_normalized = all(
        abs(stats['mean']) < 1 and stats['std'] < 2 
        for stats in vital_stats.values()
    )
    
    print(f"   Data appears normalized: {is_normalized}")
    
    return True

def main():
    """Run comprehensive debugging"""
    print("="*80)
    print("🔧 COMPREHENSIVE SEQUENCE GENERATION DEBUGGING")
    print("="*80)
    
    # Step 1: Check preprocessing
    preprocessing_ok = check_preprocessing_issue()
    
    # Step 2: Debug single patient in detail
    print("\n" + "="*80)
    print("DETAILED SINGLE PATIENT DEBUGGING")
    print("="*80)
    
    single_patient_ok = debug_single_patient("0001")
    
    # Step 3: Check sample of patients
    sample_results = check_all_patients_sample()
    
    # Step 4: Recommendations
    print("\n" + "="*80)
    print("🎯 RECOMMENDATIONS")
    print("="*80)
    
    if not preprocessing_ok:
        print("1. 🚨 PREPROCESSING ISSUE DETECTED")
        print("   Run preprocessing again or check preprocessing logs")
    
    if not single_patient_ok:
        print("2. 🚨 SINGLE PATIENT DEBUGGING FAILED")
        print("   Check the detailed output above for specific issues")
    
    # Analyze sample results
    from collections import Counter
    result_types = Counter([r[1] for r in sample_results])
    
    if "no_time_overlap" in result_types:
        print("3. 🚨 TIME ALIGNMENT ISSUE")
        print("   Processed data and labels don't have matching time points")
        print("   This is likely the root cause!")
    
    if "insufficient_data" in result_types:
        print("4. 🚨 INSUFFICIENT DATA")
        print("   Some patients don't have enough data for sequence generation")
    
    if "missing_files" in result_types:
        print("5. 🚨 MISSING FILES")
        print("   Some patients are missing processed or label files")
    
    print("\n🛠️ IMMEDIATE ACTIONS:")
    print("   A. Check if preprocessing completed successfully")
    print("   B. Verify that labeling completed successfully") 
    print("   C. Ensure time alignment between processed data and labels")
    print("   D. Consider regenerating sequences with looser time matching")

if __name__ == "__main__":
    main()