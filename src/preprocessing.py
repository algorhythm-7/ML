"""
VitalDB Preprocessing Pipeline for Hypotension Prediction

This module preprocesses raw vital signs data to create clean, normalized time series
suitable for machine learning. All preprocessing steps follow clinical safety principles
and are designed to remove artifacts while preserving genuine physiological patterns.

Clinical Context:
- Operating room monitoring produces artifacts from patient movement, electrocautery,
  sensor displacement, and line flushing
- Conservative filtering prevents training on corrupted data that would cause false alarms
- Per-patient normalization accounts for individual baseline differences

Author: Cursor AI & Medical Team
Date: October 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path to import config
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# ============================================================================
# CONFIGURATION
# ============================================================================

# Resampling parameters
TARGET_SAMPLING_RATE = 1.0  # seconds (1 Hz for ML)
FORWARD_FILL_MAX_GAP = 10   # seconds (max gap to fill)

# Physiological ranges (conservative bounds)
PHYSIOLOGICAL_RANGES = {
    'ART_MBP': (25, 250),   # Mean arterial pressure (mmHg)
    'HR': (30, 220),        # Heart rate (bpm)
    'SpO2': (50, 100),      # Oxygen saturation (%)
    'ETCO2': (10, 60)       # End-tidal CO2 (mmHg)
}

# Artifact removal
MEDIAN_FILTER_WINDOW = 5    # seconds (removes spikes while preserving trends)

# Baseline normalization
BASELINE_DURATION = 300     # seconds (5 minutes for baseline)

# Quality thresholds
MAX_MISSING_PERCENT = 15    # Maximum allowed missing data after cleaning
MIN_DURATION_MINUTES = 30   # Minimum case duration to keep

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_raw_case(case_path):
    """
    Load raw case data from CSV
    
    Args:
        case_path: Path to case CSV file
    
    Returns:
        DataFrame with raw vital signs
    """
    try:
        df = pd.read_csv(case_path)
        
        # Ensure required columns exist
        required_cols = ['time_seconds', 'ART_MBP', 'HR', 'ETCO2']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            return None, f"Missing columns: {missing_cols}"
        
        return df, None
        
    except Exception as e:
        return None, f"Error loading file: {str(e)}"


def resample_to_uniform_intervals(df, target_interval=1.0, max_gap=10):
    """
    Resample vital signs to uniform time intervals
    
    Args:
        df: DataFrame with time_seconds and vital sign columns
        target_interval: Target sampling interval in seconds
        max_gap: Maximum gap to forward-fill in seconds
    
    Returns:
        Resampled DataFrame
    """
    # Create uniform time index
    start_time = df['time_seconds'].min()
    end_time = df['time_seconds'].max()
    uniform_times = np.arange(start_time, end_time + target_interval, target_interval)
    
    # Create new DataFrame with uniform times
    df_resampled = pd.DataFrame({'time_seconds': uniform_times})
    
    # Set time as index for resampling
    df_indexed = df.set_index('time_seconds')
    
    # For each vital sign, resample using forward fill
    vital_cols = ['ART_MBP', 'HR', 'SpO2', 'ETCO2']
    
    for col in vital_cols:
        if col in df.columns:
            # Reindex to uniform times
            resampled_series = df_indexed[col].reindex(uniform_times, method='nearest', tolerance=target_interval)
            
            # Forward fill small gaps (<= max_gap)
            # Convert max_gap to number of samples
            max_fill_samples = int(max_gap / target_interval)
            resampled_series = resampled_series.fillna(method='ffill', limit=max_fill_samples)
            
            df_resampled[col] = resampled_series.values
    
    return df_resampled


def remove_physiologically_impossible_values(df, ranges_dict):
    """
    Remove values outside physiologically plausible ranges
    
    Args:
        df: DataFrame with vital signs
        ranges_dict: Dictionary of (min, max) ranges for each vital
    
    Returns:
        DataFrame with out-of-range values set to NaN
    """
    df_cleaned = df.copy()
    
    for vital_sign, (min_val, max_val) in ranges_dict.items():
        if vital_sign in df_cleaned.columns:
            # Set out-of-range values to NaN
            mask = (df_cleaned[vital_sign] < min_val) | (df_cleaned[vital_sign] > max_val)
            num_outliers = mask.sum()
            
            if num_outliers > 0:
                df_cleaned.loc[mask, vital_sign] = np.nan
    
    return df_cleaned


def apply_median_filter(df, window_size=5):
    """
    Apply median filter to reduce noise and artifacts
    
    Clinical rationale: Median filter removes isolated spikes (e.g., from line flushing,
    electrocautery interference) while preserving genuine physiological trends.
    
    Args:
        df: DataFrame with vital signs
        window_size: Window size in samples (seconds at 1 Hz)
    
    Returns:
        DataFrame with filtered signals
    """
    df_filtered = df.copy()
    
    vital_cols = ['ART_MBP', 'HR', 'SpO2', 'ETCO2']
    
    for col in vital_cols:
        if col in df_filtered.columns:
            # Apply median filter (handles NaN automatically)
            df_filtered[col] = df_filtered[col].rolling(
                window=window_size,
                center=True,
                min_periods=1
            ).median()
    
    return df_filtered


def calculate_baseline(df, baseline_duration=300):
    """
    Calculate baseline values from initial stable period
    
    Clinical rationale: Patients have different baseline vital signs. A 70-year-old
    may normally have MAP of 75, while a 25-year-old has MAP of 85. Normalizing by
    baseline allows model to learn deviations, not absolute values.
    
    Args:
        df: DataFrame with vital signs
        baseline_duration: Duration in seconds to use for baseline (default 5 min)
    
    Returns:
        Dictionary of baseline values for each vital sign
    """
    # Get first baseline_duration seconds of data
    baseline_mask = df['time_seconds'] <= (df['time_seconds'].min() + baseline_duration)
    df_baseline = df[baseline_mask]
    
    baselines = {}
    vital_cols = ['ART_MBP', 'HR', 'SpO2', 'ETCO2']
    
    for col in vital_cols:
        if col in df_baseline.columns:
            # Use median for robustness to outliers
            baseline_val = df_baseline[col].median()
            
            # If baseline has too many NaN or is invalid, use dataset median
            if pd.isna(baseline_val) or baseline_val == 0:
                baseline_val = df[col].median()
            
            baselines[col] = baseline_val
    
    return baselines


def normalize_by_baseline(df, baselines):
    """
    Normalize vital signs by patient-specific baseline
    
    Args:
        df: DataFrame with vital signs
        baselines: Dictionary of baseline values
    
    Returns:
        DataFrame with normalized vital signs
    """
    df_normalized = df.copy()
    
    for vital_sign, baseline_val in baselines.items():
        if vital_sign in df_normalized.columns and baseline_val > 0:
            # Normalize: (value - baseline) / baseline
            # This creates relative change from baseline (e.g., -0.15 = 15% below baseline)
            df_normalized[vital_sign] = (df_normalized[vital_sign] - baseline_val) / baseline_val
    
    return df_normalized


def calculate_missing_percentage(df):
    """
    Calculate percentage of missing data for each vital sign
    
    Args:
        df: DataFrame with vital signs
    
    Returns:
        Dictionary of missing percentages
    """
    vital_cols = ['ART_MBP', 'HR', 'SpO2', 'ETCO2']
    missing_pct = {}
    
    for col in vital_cols:
        if col in df.columns:
            missing_pct[col] = 100 * df[col].isna().sum() / len(df)
    
    # Overall missing (average across vitals)
    missing_pct['overall'] = np.mean(list(missing_pct.values()))
    
    return missing_pct


def preprocess_case(case_path, output_dir):
    """
    Complete preprocessing pipeline for a single case
    
    Args:
        case_path: Path to raw case CSV
        output_dir: Directory to save processed case
    
    Returns:
        Tuple of (success, quality_metrics, error_message)
    """
    caseid = Path(case_path).stem.split('_')[1]  # Extract case ID from filename
    
    # Step 1: Load raw data
    df, error = load_raw_case(case_path)
    if df is None:
        return False, None, error
    
    initial_samples = len(df)
    initial_duration = (df['time_seconds'].max() - df['time_seconds'].min()) / 60
    
    # Check minimum duration
    if initial_duration < MIN_DURATION_MINUTES:
        return False, None, f"Duration too short: {initial_duration:.1f} min"
    
    # Step 2: Resample to uniform intervals
    df = resample_to_uniform_intervals(df, TARGET_SAMPLING_RATE, FORWARD_FILL_MAX_GAP)
    
    # Step 3: Remove physiologically impossible values
    df = remove_physiologically_impossible_values(df, PHYSIOLOGICAL_RANGES)
    
    # Step 4: Check missing data before filtering
    missing_before = calculate_missing_percentage(df)
    if missing_before['overall'] > MAX_MISSING_PERCENT:
        return False, None, f"Too much missing data before filtering: {missing_before['overall']:.1f}%"
    
    # Step 5: Apply median filter
    df = apply_median_filter(df, MEDIAN_FILTER_WINDOW)
    
    # Step 6: Calculate patient baseline
    baselines = calculate_baseline(df, BASELINE_DURATION)
    
    # Step 7: Normalize by baseline
    df = normalize_by_baseline(df, baselines)
    
    # Step 8: Final quality check
    missing_after = calculate_missing_percentage(df)
    if missing_after['overall'] > MAX_MISSING_PERCENT:
        return False, None, f"Too much missing data after processing: {missing_after['overall']:.1f}%"
    
    final_samples = len(df)
    final_duration = (df['time_seconds'].max() - df['time_seconds'].min()) / 60
    
    # Step 9: Save processed data
    output_path = output_dir / f"case_{caseid}_processed.csv"
    df.to_csv(output_path, index=False)
    
    # Collect quality metrics
    quality_metrics = {
        'caseid': caseid,
        'initial_samples': initial_samples,
        'final_samples': final_samples,
        'initial_duration_min': initial_duration,
        'final_duration_min': final_duration,
        'baseline_map': baselines.get('ART_MBP', np.nan),
        'baseline_hr': baselines.get('HR', np.nan),
        'baseline_spo2': baselines.get('SpO2', np.nan),
        'baseline_etco2': baselines.get('ETCO2', np.nan),
        'missing_map_pct': missing_after.get('ART_MBP', np.nan),
        'missing_hr_pct': missing_after.get('HR', np.nan),
        'missing_spo2_pct': missing_after.get('SpO2', np.nan),
        'missing_etco2_pct': missing_after.get('ETCO2', np.nan),
        'missing_overall_pct': missing_after['overall'],
        'status': 'success',
        'output_path': str(output_path)
    }
    
    return True, quality_metrics, None


# ============================================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================================

def main():
    """Main preprocessing pipeline"""
    
    print("="*80)
    print("VitalDB Preprocessing Pipeline - Hypotension Prediction Project")
    print("="*80)
    print(f"\nInput directory: {config.DATA_DIR}")
    print(f"Output directory: {config.PROCESSED_DIR}")
    print(f"\nPreprocessing parameters:")
    print(f"  - Target sampling rate: {TARGET_SAMPLING_RATE} seconds")
    print(f"  - Median filter window: {MEDIAN_FILTER_WINDOW} seconds")
    print(f"  - Baseline duration: {BASELINE_DURATION / 60:.1f} minutes")
    print(f"  - Max missing data: {MAX_MISSING_PERCENT}%")
    print(f"  - Min duration: {MIN_DURATION_MINUTES} minutes")
    print("="*80)
    
    # Ensure output directory exists
    config.PROCESSED_DIR.mkdir(exist_ok=True)
    
    # Find all raw case files
    case_files = sorted(config.DATA_DIR.glob("case_*.csv"))
    case_files = [f for f in case_files if '_processed' not in f.name]  # Exclude processed files
    
    if len(case_files) == 0:
        print("\n✗ No raw case files found in data/ directory")
        print("  Please run data_downloader.py first")
        return
    
    print(f"\nFound {len(case_files)} raw case files to process")
    print("="*80)
    
    # Process each case
    successful_cases = []
    failed_cases = []
    quality_records = []
    
    pbar = tqdm(case_files, desc="Processing cases", unit="case")
    
    for case_path in pbar:
        caseid = case_path.stem.split('_')[1]
        pbar.set_description(f"Processing case {caseid}")
        
        # Check if already processed
        output_path = config.PROCESSED_DIR / f"case_{caseid}_processed.csv"
        if output_path.exists():
            pbar.set_description(f"Skipping case {caseid} (already processed)")
            successful_cases.append(caseid)
            continue
        
        # Preprocess case
        success, quality_metrics, error_msg = preprocess_case(case_path, config.PROCESSED_DIR)
        
        if success:
            successful_cases.append(caseid)
            quality_records.append(quality_metrics)
            pbar.set_postfix({
                'success': len(successful_cases),
                'failed': len(failed_cases)
            })
        else:
            failed_cases.append(caseid)
            quality_records.append({
                'caseid': caseid,
                'status': 'failed',
                'error': error_msg
            })
    
    pbar.close()
    
    # Save quality report
    print("\nSaving quality report...")
    df_quality = pd.DataFrame(quality_records)
    quality_report_path = config.PROJECT_ROOT / 'preprocessing_quality_report.csv'
    df_quality.to_csv(quality_report_path, index=False)
    print(f"✓ Quality report saved to: {quality_report_path}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("PREPROCESSING SUMMARY")
    print("="*80)
    print(f"✓ Successfully processed: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_quality[df_quality['status'] == 'success']
        
        print(f"\nQuality Metrics (successful cases):")
        print(f"  Mean duration: {df_success['final_duration_min'].mean():.1f} minutes")
        print(f"  Mean missing data: {df_success['missing_overall_pct'].mean():.2f}%")
        print(f"\n  Baseline vital signs (median across patients):")
        print(f"    - MAP: {df_success['baseline_map'].median():.1f} mmHg")
        print(f"    - HR: {df_success['baseline_hr'].median():.1f} bpm")
        print(f"    - SpO2: {df_success['baseline_spo2'].median():.1f} %")
        print(f"    - ETCO2: {df_success['baseline_etco2'].median():.1f} mmHg")
    
    if len(failed_cases) > 0:
        print(f"\nCommon failure reasons:")
        df_failed = df_quality[df_quality['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  - {error}: {count}")
    
    print("="*80)
    print("\n✓ Preprocessing complete!")
    print(f"\nProcessed files saved to: {config.PROCESSED_DIR}")
    print(f"Quality report: {quality_report_path}")
    print(f"\nNext steps:")
    print(f"  1. Review preprocessing_quality_report.csv")
    print(f"  2. Run labeling.py to create hypotension event labels")
    print(f"  3. Run feature_engineering.py to generate ML features")
    print("="*80)


if __name__ == "__main__":
    main()

