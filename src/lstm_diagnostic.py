# diagnostic_nan_tracer.py
"""
TRACE NaN VALUES THROUGH THE ENTIRE PIPELINE
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle

def trace_nan_origins():
    print("🔍 TRACING NaN VALUE ORIGINS")
    print("="*80)
    
    # Check 1: Raw data files
    print("1. CHECKING RAW DATA FILES...")
    raw_files = list(Path('data').glob('case_*.csv'))
    raw_nan_count = 0
    raw_total = 0
    
    for raw_file in raw_files[:5]:  # Check first 5 files
        df = pd.read_csv(raw_file)
        nan_in_file = df[['ART_MBP', 'HR', 'ETCO2']].isna().sum().sum()
        raw_nan_count += nan_in_file
        raw_total += df[['ART_MBP', 'HR', 'ETCO2']].size
        print(f"   {raw_file.name}: {nan_in_file} NaN values")
    
    print(f"   First 5 files: {raw_nan_count} NaN out of {raw_total} values")
    
    # Check 2: Processed data files
    print("\n2. CHECKING PROCESSED DATA FILES...")
    processed_files = list(Path('processed').glob('case_*_processed.csv'))
    processed_nan_count = 0
    processed_total = 0
    
    for proc_file in processed_files[:5]:
        df = pd.read_csv(proc_file)
        nan_in_file = df[['ART_MBP', 'HR', 'ETCO2']].isna().sum().sum()
        processed_nan_count += nan_in_file
        processed_total += df[['ART_MBP', 'HR', 'ETCO2']].size
        print(f"   {proc_file.name}: {nan_in_file} NaN values")
    
    print(f"   First 5 processed files: {processed_nan_count} NaN out of {processed_total} values")
    
    # Check 3: Label files
    print("\n3. CHECKING LABEL FILES...")
    label_files = list(Path('processed').glob('case_*_labels.csv'))
    label_nan_count = 0
    
    for label_file in label_files[:5]:
        df = pd.read_csv(label_file)
        nan_in_file = df.isna().sum().sum()
        label_nan_count += nan_in_file
        print(f"   {label_file.name}: {nan_in_file} NaN values")
    
    # Check 4: Sequence data structure
    print("\n4. CHECKING SEQUENCE GENERATION...")
    seq_file = Path('lstm_sequences/lstm_sequences_all.pkl')
    
    if seq_file.exists():
        with open(seq_file, 'rb') as f:
            seq_data = pickle.load(f)
        
        X = seq_data['X']
        print(f"   Sequence shape: {X.shape}")
        print(f"   Total sequence elements: {X.size:,}")
        
        # Check where NaN are located
        nan_by_feature = np.isnan(X).sum(axis=(0,1))  # Sum over sequences and time
        features = seq_data['feature_columns']
        
        print("   NaN distribution by feature:")
        for feat, nan_count in zip(features, nan_by_feature):
            print(f"     {feat}: {nan_count:,} NaN values")
        
        # Check sequences with high NaN counts
        nan_per_sequence = np.isnan(X).sum(axis=(1,2))
        high_nan_sequences = np.sum(nan_per_sequence > (X.shape[1] * X.shape[2] * 0.5))  # >50% NaN
        print(f"   Sequences with >50% NaN: {high_nan_sequences:,}")
        
        # Check specific patient patterns
        patient_ids = seq_data['patient_ids']
        unique_patients = np.unique(patient_ids)
        print(f"   Unique patients in sequences: {len(unique_patients)}")
        
        # Sample a few problematic sequences
        problematic_indices = np.where(nan_per_sequence > 100)[0]
        if len(problematic_indices) > 0:
            print(f"   Found {len(problematic_indices)} highly problematic sequences")
            sample_idx = problematic_indices[0]
            sample_patient = patient_ids[sample_idx]
            print(f"   Sample problematic sequence - Patient: {sample_patient}, NaN count: {nan_per_sequence[sample_idx]}")
    
    return {
        'raw_nan_percent': (raw_nan_count / raw_total * 100) if raw_total > 0 else 0,
        'processed_nan_percent': (processed_nan_count / processed_total * 100) if processed_total > 0 else 0,
        'sequence_nan_count': np.isnan(X).sum() if seq_file.exists() else 0
    }

def analyze_sequence_generation_issue():
    """Analyze potential issues in sequence generation logic"""
    print("\n" + "="*80)
    print("ANALYZING SEQUENCE GENERATION LOGIC")
    print("="*80)
    
    # The key issue is likely in the sequence creation logic
    # Let's trace through what should happen:
    
    print("SEQUENCE GENERATION EXPECTED BEHAVIOR:")
    print("1. For each patient, load processed data (time_seconds, ART_MBP, HR, ETCO2)")
    print("2. For each time point t, take previous 60 time steps (5 minutes)")
    print("3. Look ahead 36 steps (3 minutes) to get label")
    print("4. If future data exists, create sequence")
    
    print("\nPOTENTIAL ISSUES:")
    print("❌ ISSUE 1: Missing future data for labels")
    print("   - When creating sequence at time t, we need data up to t+36 for the label")
    print("   - If patient data ends before t+36, we skip but might have edge cases")
    
    print("❌ ISSUE 2: Time alignment problems")
    print("   - Processed data has uniform 5-second intervals")
    print("   - Label data might not align perfectly with these intervals")
    print("   - Our matching logic might fail for some time points")
    
    print("❌ ISSUE 3: Patient data quality issues")
    print("   - Some patients might have large gaps in their data")
    print("   - When we create sequences across these gaps, we get NaN")
    
    print("❌ ISSUE 4: Feature extraction problems")
    print("   - The real-time feature engine might return NaN for some features")
    print("   - When we can't compute a feature (insufficient data), it becomes NaN")

def check_specific_patient_issue():
    """Check a specific patient to understand the pattern"""
    print("\n" + "="*80)
    print("DETAILED PATIENT ANALYSIS")
    print("="*80)
    
    # Let's examine one patient in detail
    test_patient = "0001"  # Change this as needed
    
    raw_path = Path('data') / f'case_{test_patient}.csv'
    processed_path = Path('processed') / f'case_{test_patient}_processed.csv'
    label_path = Path('processed') / f'case_{test_patient}_labels.csv'
    
    if raw_path.exists() and processed_path.exists():
        df_raw = pd.read_csv(raw_path)
        df_processed = pd.read_csv(processed_path)
        
        print(f"Patient {test_patient} Analysis:")
        print(f"  Raw data shape: {df_raw.shape}")
        print(f"  Processed data shape: {df_processed.shape}")
        
        # Check for gaps in time
        raw_time_gaps = np.diff(df_raw['time_seconds']).max()
        processed_time_gaps = np.diff(df_processed['time_seconds']).max()
        
        print(f"  Max time gap in raw: {raw_time_gaps} seconds")
        print(f"  Max time gap in processed: {processed_time_gaps} seconds")
        
        # Check NaN in vital signs
        raw_nan = df_raw[['ART_MBP', 'HR', 'ETCO2']].isna().sum()
        processed_nan = df_processed[['ART_MBP', 'HR', 'ETCO2']].isna().sum()
        
        print(f"  Raw NaN counts: {dict(raw_nan)}")
        print(f"  Processed NaN counts: {dict(processed_nan)}")

if __name__ == "__main__":
    results = trace_nan_origins()
    analyze_sequence_generation_issue()
    check_specific_patient_issue()
    
    print("\n" + "="*80)
    print("🎯 LIKELY ROOT CAUSES IDENTIFIED:")
    print("="*80)
    
    if results['sequence_nan_count'] > 1000000:
        print("1. 🚨 MASSIVE NaN IN SEQUENCES - Sequence generation logic is broken")
        print("   - The way we create sequences from patient data is producing invalid data")
        print("   - Likely: Time alignment issues or missing future data handling")
    
    if results['raw_nan_percent'] > 10:
        print("2. 🚨 RAW DATA QUALITY ISSUES")
        print("   - Original downloaded data has significant missing values")
        print("   - Need to check data downloader and preprocessing")
    
    if results['processed_nan_percent'] > results['raw_nan_percent']:
        print("3. 🚨 PREPROCESSING IS MAKING DATA WORSE")
        print("   - The preprocessing steps are introducing NaN values")
        print("   - Check normalization, filtering, and resampling logic")