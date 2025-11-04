"""
Feature Diagnostics - Identify Missing Data Sources
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def diagnose_feature_issues():
    """Diagnose why features have missing values"""
    
    # Load feature matrix
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    df = pd.read_csv(feature_path)
    
    print("FEATURE DIAGNOSTICS REPORT")
    print("="*60)
    
    # Check specific problematic features
    problematic_features = ['ART_MBP_ma_30s', 'HR_ma_30s', 'etco2_hr_correlation']
    
    for feature in problematic_features:
        if feature in df.columns:
            missing_pct = 100 * df[feature].isna().sum() / len(df)
            print(f"{feature}: {missing_pct:.1f}% missing")
            
            # Sample some values to understand the issue
            non_missing = df[feature].dropna()
            if len(non_missing) > 0:
                print(f"  Range: {non_missing.min():.3f} to {non_missing.max():.3f}")
            else:
                print("  ALL VALUES ARE MISSING")
    
    # Check sampling intervals
    print(f"\nData sampling analysis:")
    print(f"Total samples: {len(df):,}")
    print(f"Unique cases: {df['case_id'].nunique()}")
    
    # Check time intervals for a sample case
    sample_case = df['case_id'].iloc[0]
    case_data = df[df['case_id'] == sample_case]
    time_diffs = case_data['time_seconds'].diff().dropna()
    
    print(f"Time intervals (seconds): min={time_diffs.min()}, max={time_diffs.max()}, mean={time_diffs.mean():.2f}")
    
    # Check if we have the expected number of samples per window
    expected_samples_60s = 60 / 5  # 60 seconds at 5-second intervals
    print(f"Expected samples in 60s window: {expected_samples_60s}")

if __name__ == "__main__":
    diagnose_feature_issues()