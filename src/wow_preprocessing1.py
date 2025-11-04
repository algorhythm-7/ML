# preprocessing_absolute.py
"""
CORRECTED PREPROCESSING - PRESERVES ABSOLUTE VALUES FOR HYPOTENSION PREDICTION

Key Changes:
1. Preserves absolute MAP values (critical for 65 mmHg threshold)
2. Adds relative changes as ADDITIONAL features (not replacements)
3. Uses 5-second intervals (clinically meaningfu
4. Better gap handling without creating artificial patterns
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# ============================================================================
# CORRECTED CONFIGURATION
# ============================================================================

# CLINICAL TIME SCALES (evidence-based)
TARGET_SAMPLING_RATE = 5.0    # seconds (5s = clinically meaningful, reduces noise)
MEDIAN_FILTER_WINDOW = 3      # samples (15 seconds for trend preservation)
BASELINE_WINDOW = 300         # seconds (5 minutes for rolling baseline)

# Physiological ranges for ABSOLUTE values (mmHg, bpm)
PHYSIOLOGICAL_RANGES_ABSOLUTE = {
    'ART_MBP': (25, 250),     # Mean arterial pressure (mmHg) - ABSOLUTE
    'HR': (30, 220),          # Heart rate (bpm) - ABSOLUTE  
    'ETCO2': (10, 60)         # End-tidal CO2 (mmHg) - ABSOLUTE
}

# ============================================================================
# CORRECTED PREPROCESSING FUNCTIONS
# ============================================================================

def load_and_validate_raw_case(case_path):
    """Load raw case and validate it has required absolute values"""
    try:
        df = pd.read_csv(case_path)
        
        # CRITICAL: Verify we have absolute MAP values
        required_cols = ['time_seconds', 'ART_MBP', 'HR', 'ETCO2']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            return None, f"Missing columns: {missing_cols}"
        
        # Validate absolute value ranges (not normalized)
        map_values = df['ART_MBP'].dropna()
        if len(map_values) > 0:
            median_map = map_values.median()
            if median_map < 30 or median_map > 150:
                return None, f"Suspicious MAP range (median={median_map:.1f} - may be normalized)"
        
        return df, None
        
    except Exception as e:
        return None, f"Error loading file: {str(e)}"

def resample_to_clinical_intervals(df, target_interval=5.0, max_gap=30):
    """
    Resample to clinically meaningful intervals
    Uses interpolation instead of forward-fill to avoid artificial plateaus
    """
    # Create uniform time index at target interval
    start_time = df['time_seconds'].min()
    end_time = df['time_seconds'].max()
    uniform_times = np.arange(start_time, end_time + target_interval, target_interval)
    
    # Create new DataFrame with uniform times
    df_resampled = pd.DataFrame({'time_seconds': uniform_times})
    
    # Set time as index for resampling
    df_indexed = df.set_index('time_seconds')
    
    # For each vital sign, resample using linear interpolation for small gaps
    vital_cols = ['ART_MBP', 'HR', 'ETCO2']
    
    for col in vital_cols:
        if col in df.columns:
            # Reindex to uniform times with linear interpolation
            resampled_series = df_indexed[col].reindex(uniform_times)
            
            # Interpolate small gaps (up to max_gap seconds)
            max_gap_samples = int(max_gap / target_interval)
            resampled_series = resampled_series.interpolate(
                method='linear', 
                limit=max_gap_samples,
                limit_direction='both'
            )
            
            df_resampled[col] = resampled_series.values
    
    return df_resampled

def remove_artifacts_preserve_absolute(df, ranges_dict):
    """
    Remove physiologically impossible values but PRESERVE ABSOLUTE VALUES
    """
    df_cleaned = df.copy()
    
    for vital_sign, (min_val, max_val) in ranges_dict.items():
        if vital_sign in df_cleaned.columns:
            # Set out-of-range values to NaN (they will be interpolated)
            mask = (df_cleaned[vital_sign] < min_val) | (df_cleaned[vital_sign] > max_val)
            num_outliers = mask.sum()
            
            if num_outliers > 0:
                print(f"   Removed {num_outliers} out-of-range {vital_sign} values")
                df_cleaned.loc[mask, vital_sign] = np.nan
    
    return df_cleaned

def apply_clinical_filter(df, window_size=3):
    """
    Apply median filter to reduce noise while preserving clinical trends
    Window size is in samples (3 samples = 15 seconds at 5s intervals)
    """
    df_filtered = df.copy()
    
    vital_cols = ['ART_MBP', 'HR', 'ETCO2']
    
    for col in vital_cols:
        if col in df_filtered.columns:
            # Apply median filter (handles NaN automatically)
            df_filtered[col] = df_filtered[col].rolling(
                window=window_size,
                center=True,
                min_periods=1
            ).median()
    
    return df_filtered

def add_relative_features(df, baseline_window=300):
    """
    ADD relative features WITHOUT replacing absolute values
    Uses rolling baseline instead of fixed first-5-minutes
    """
    df_with_features = df.copy()
    
    # CRITICAL: Preserve absolute values with clear naming
    df_with_features['ART_MBP_absolute'] = df_with_features['ART_MBP']
    df_with_features['HR_absolute'] = df_with_features['HR']
    df_with_features['ETCO2_absolute'] = df_with_features['ETCO2']
    
    # Calculate rolling baseline (median of past 5 minutes)
    samples_in_window = int(baseline_window / TARGET_SAMPLING_RATE)
    
    # Compute relative changes from rolling baseline
    for vital in ['ART_MBP', 'HR', 'ETCO2']:
        baseline = df_with_features[vital].rolling(
            window=samples_in_window, 
            min_periods=1
        ).median()
        
        # Relative change: (current - baseline) / baseline
        relative_change = (df_with_features[vital] - baseline) / (baseline + 1e-8)  # Avoid division by zero
        
        # Clip extreme relative changes (±100%)
        relative_change = np.clip(relative_change, -1.0, 1.0)
        
        df_with_features[f'{vital}_relative'] = relative_change
    
    return df_with_features

def calculate_data_quality(df):
    """Calculate quality metrics for the processed data"""
    vital_cols = ['ART_MBP_absolute', 'HR_absolute', 'ETCO2_absolute']
    quality = {}
    
    for col in vital_cols:
        if col in df.columns:
            missing_pct = 100 * df[col].isna().sum() / len(df)
            quality[f'{col}_missing_pct'] = missing_pct
            
            # Check if values are in reasonable absolute ranges
            valid_data = df[col].dropna()
            if len(valid_data) > 0:
                quality[f'{col}_range'] = (valid_data.min(), valid_data.max())
    
    quality['total_samples'] = len(df)
    quality['duration_minutes'] = (df['time_seconds'].max() - df['time_seconds'].min()) / 60
    
    return quality

def preprocess_case_absolute(case_path, output_dir):
    """
    CORRECTED preprocessing pipeline for a single case
    Preserves absolute values critical for hypotension prediction
    """
    caseid = Path(case_path).stem.split('_')[1]
    
    print(f"🔄 Processing case {caseid} with ABSOLUTE value preservation")
    
    # Step 1: Load and validate raw data has absolute values
    df, error = load_and_validate_raw_case(case_path)
    if df is None:
        return False, None, error
    
    initial_samples = len(df)
    initial_duration = (df['time_seconds'].max() - df['time_seconds'].min()) / 60
    
    # Step 2: Resample to clinical intervals (5 seconds)
    df = resample_to_clinical_intervals(df, TARGET_SAMPLING_RATE)
    
    # Step 3: Remove artifacts while preserving absolute values
    df = remove_artifacts_preserve_absolute(df, PHYSIOLOGICAL_RANGES_ABSOLUTE)
    
    # Step 4: Apply clinical filtering
    df = apply_clinical_filter(df, MEDIAN_FILTER_WINDOW)
    
    # Step 5: ADD relative features WITHOUT replacing absolute values
    df = add_relative_features(df, BASELINE_WINDOW)
    
    # Step 6: Final cleanup - interpolate remaining small gaps
    vital_cols = ['ART_MBP_absolute', 'HR_absolute', 'ETCO2_absolute', 
                  'ART_MBP_relative', 'HR_relative', 'ETCO2_relative']
    
    for col in vital_cols:
        if col in df.columns:
            # Interpolate small gaps (up to 30 seconds)
            df[col] = df[col].interpolate(method='linear', limit=6)  # 6 samples = 30 seconds
    
    # Step 7: Calculate quality metrics
    quality = calculate_data_quality(df)
    
    # Step 8: Save processed data
    output_path = output_dir / f"case_{caseid}_processed_absolute.csv"
    df.to_csv(output_path, index=False)
    
    # Collect metrics
    metrics = {
        'caseid': caseid,
        'initial_samples': initial_samples,
        'final_samples': len(df),
        'initial_duration_min': initial_duration,
        'final_duration_min': quality['duration_minutes'],
        'output_path': str(output_path),
        'status': 'success'
    }
    metrics.update(quality)
    
    print(f"   ✅ Case {caseid}: {len(df)} samples, "
          f"MAP range [{quality.get('ART_MBP_absolute_range', (0,0))[0]:.1f}, "
          f"{quality.get('ART_MBP_absolute_range', (0,0))[1]:.1f}] mmHg")
    
    return True, metrics, None

# ============================================================================
# MAIN CORRECTED PIPELINE
# ============================================================================

def main():
    """Main corrected preprocessing pipeline"""
    
    print("="*80)
    print("🔄 CORRECTED PREPROCESSING PIPELINE - ABSOLUTE VALUE PRESERVATION")
    print("="*80)
    print("KEY CHANGES:")
    print("  ✅ Preserves ABSOLUTE MAP values (critical for 65 mmHg threshold)")
    print("  ✅ Adds relative changes as ADDITIONAL features (not replacements)") 
    print("  ✅ Uses 5-second intervals (clinically meaningful)")
    print("  ✅ Better gap handling without artificial plateaus")
    print("="*80)
    
    # Ensure output directory exists
    config.PROCESSED_DIR.mkdir(exist_ok=True)
    
    # Find all raw case files
    raw_files = sorted(config.DATA_DIR.glob("case_*.csv"))
    raw_files = [f for f in raw_files if '_processed' not in f.name]
    
    if len(raw_files) == 0:
        print("❌ No raw case files found")
        return
    
    print(f"📁 Found {len(raw_files)} raw case files")
    print("="*80)
    
    successful_cases = []
    failed_cases = []
    quality_records = []
    
    pbar = tqdm(raw_files, desc="Processing cases", unit="case")
    
    for case_path in pbar:
        caseid = case_path.stem.split('_')[1]
        pbar.set_description(f"Processing case {caseid}")
        
        # Check if already processed with new method
        output_path = config.PROCESSED_DIR / f"case_{caseid}_processed_absolute.csv"
        if output_path.exists():
            pbar.set_description(f"Skipping case {caseid} (already processed)")
            successful_cases.append(caseid)
            continue
        
        # Process case with corrected pipeline
        success, metrics, error = preprocess_case_absolute(case_path, config.PROCESSED_DIR)
        
        if success:
            successful_cases.append(caseid)
            quality_records.append(metrics)
            pbar.set_postfix({
                'success': len(successful_cases),
                'failed': len(failed_cases)
            })
        else:
            failed_cases.append(caseid)
            quality_records.append({
                'caseid': caseid,
                'status': 'failed', 
                'error': error
            })
    
    pbar.close()
    
    # Save quality report
    print("\n💾 Saving quality report...")
    df_quality = pd.DataFrame(quality_records)
    quality_report_path = config.PROJECT_ROOT / 'preprocessing_absolute_quality.csv'
    df_quality.to_csv(quality_report_path, index=False)
    
    # Summary
    print("\n" + "="*80)
    print("CORRECTED PREPROCESSING SUMMARY")
    print("="*80)
    print(f"✅ Successfully processed: {len(successful_cases)} cases")
    print(f"❌ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_quality[df_quality['status'] == 'success']
        
        print(f"\n📊 Data Quality (successful cases):")
        print(f"  Mean duration: {df_success['final_duration_min'].mean():.1f} minutes")
        print(f"  Total samples: {df_success['final_samples'].sum():,}")
        
        # Verify absolute values are preserved
        if 'ART_MBP_absolute_range' in df_success.columns:
            map_ranges = df_success['ART_MBP_absolute_range'].apply(lambda x: eval(x) if isinstance(x, str) else (0,0))
            avg_min_map = np.mean([r[0] for r in map_ranges])
            avg_max_map = np.mean([r[1] for r in map_ranges])
            print(f"  MAP range: [{avg_min_map:.1f}, {avg_max_map:.1f}] mmHg ← ABSOLUTE VALUES PRESERVED")
    
    print("="*80)
    print("\n✅ Corrected preprocessing complete!")
    print(f"📁 Output: {config.PROCESSED_DIR}")
    print(f"📊 Quality report: {quality_report_path}")
    print(f"\n🔜 Next: Run corrected labeling with absolute values")
    print("="*80)

if __name__ == "__main__":
    main()