"""
Hypotension Event Labeling for VitalDB Dataset - FIXED VERSION

This module creates binary labels for hypotension prediction BEFORE normalization.
Labels indicate whether sustained hypotension will occur in the next 3 minutes.

Key Fix: Labels are created from raw (absolute) MAP values at the resampling stage,
before baseline normalization, so the 65 mmHg threshold can be properly applied.

Clinical Definition:
- Sustained hypotension = MAP < 65 mmHg for ≥60 consecutive seconds
- Prediction horizon = 180 seconds (3 minutes ahead)
- Based on: JAMA 2022 guidelines for perioperative MAP management

Author: Claude & Cursor AI & Team
Date: October 2025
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
# CONFIGURATION
# ============================================================================

# Clinical thresholds (evidence-based)
HYPOTENSION_THRESHOLD = 65  # mmHg MAP (widely accepted threshold)
SUSTAINED_DURATION = 60     # seconds (minimum duration to be "sustained")

# Prediction window
PREDICTION_START = 60       # seconds (ignore immediate 60s to focus on prevention)
PREDICTION_END = 240        # seconds (predict up to 4 minutes ahead)
PREDICTION_HORIZON = PREDICTION_END - PREDICTION_START  # 180s = 3 minutes

# Labeling parameters
SAMPLING_INTERVAL = 5       # seconds (match your raw data sampling)
MIN_VALID_SAMPLES = 0.8     # Require 80% valid (non-NaN) samples in future window

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def detect_sustained_hypotension(map_values, threshold=65, min_duration=60, sampling_interval=5):
    """
    Detect if there is sustained hypotension in a MAP time series
    
    Clinical definition: MAP < threshold for at least min_duration consecutive seconds
    
    Args:
        map_values: Array of MAP values (sampled at sampling_interval)
        threshold: MAP threshold in mmHg
        min_duration: Minimum duration in seconds
        sampling_interval: Time between samples in seconds
    
    Returns:
        Tuple of (is_hypotensive, min_map, duration_below_threshold)
    """
    if len(map_values) == 0:
        return False, np.nan, 0
    
    # Handle NaN values - consider them as "unknown" (not counted as hypotensive)
    valid_mask = ~np.isnan(map_values)
    
    if np.sum(valid_mask) < MIN_VALID_SAMPLES * len(map_values):
        # Too many missing values - cannot reliably determine
        return False, np.nan, 0
    
    # Find continuous segments below threshold
    below_threshold = map_values < threshold
    below_threshold[~valid_mask] = False  # NaN values not counted as hypotensive
    
    # Find runs of consecutive True values
    # Add padding to detect boundaries
    padded = np.concatenate([[False], below_threshold, [False]])
    edges = np.diff(padded.astype(int))
    
    starts = np.where(edges == 1)[0]  # Start of hypotensive periods
    ends = np.where(edges == -1)[0]   # End of hypotensive periods
    
    # Calculate durations in seconds
    durations = (ends - starts) * sampling_interval
    
    # Check if any duration >= min_duration
    if len(durations) > 0 and np.max(durations) >= min_duration:
        min_map = np.nanmin(map_values)
        max_duration = np.max(durations)
        return True, min_map, max_duration
    
    return False, np.nanmin(map_values), np.max(durations) if len(durations) > 0 else 0


def create_labels_for_case(df, caseid, sampling_interval=5):
    """
    Create hypotension prediction labels for a single case
    
    For each time point t:
    - Look at future window [t+60s, t+240s]
    - Label = 1 if sustained hypotension occurs in this window
    - Label = 0 otherwise
    
    Args:
        df: DataFrame with raw (absolute) vital signs
        caseid: Case ID for logging
        sampling_interval: Time between samples in seconds
    
    Returns:
        DataFrame with labels or None if insufficient data
    """
    # Check if we have MAP data
    if 'ART_MBP' not in df.columns:
        return None, "Missing ART_MBP column"
    
    # Check if we have time column
    if 'time_seconds' not in df.columns:
        return None, "Missing time_seconds column"
    
    map_values = df['ART_MBP'].values
    time_values = df['time_seconds'].values
    
    # Verify this is absolute (not normalized) MAP data
    non_nan_map = map_values[~np.isnan(map_values)]
    if len(non_nan_map) == 0:
        return None, "All MAP values are NaN"
    
    map_range = np.max(np.abs(non_nan_map))
    if map_range < 5:
        # Data appears normalized - this shouldn't happen
        return None, "Data appears normalized - need absolute MAP values"
    
    # Check if MAP values are in reasonable range
    median_map = np.nanmedian(non_nan_map)
    if median_map < 30 or median_map > 150:
        return None, f"Unusual MAP range (median={median_map:.1f})"
    
    # Create labels using sliding window
    labels = []
    num_samples = len(df)
    
    # Calculate how many samples we need in prediction window
    samples_per_second = 1.0 / sampling_interval
    prediction_window_samples = int(PREDICTION_HORIZON * samples_per_second)
    
    # Iterate through time points
    # Use stride of 1 sample (every 5 seconds) for efficiency
    for i in range(num_samples):
        current_time = time_values[i]
        
        # Define future window: [t+60s, t+240s]
        future_start_time = current_time + PREDICTION_START
        future_end_time = current_time + PREDICTION_END
        
        # Find samples in this future window
        future_mask = (time_values >= future_start_time) & (time_values < future_end_time)
        
        # Check if we have enough future data
        actual_samples = np.sum(future_mask)
        expected_samples = prediction_window_samples
        
        if actual_samples < 0.5 * expected_samples:
            # Not enough future data (near end of surgery) - skip this time point
            continue
        
        # Get future MAP values
        future_map = map_values[future_mask]
        
        # Detect sustained hypotension in future window
        is_hypotensive, min_future_map, duration_below = detect_sustained_hypotension(
            future_map, 
            HYPOTENSION_THRESHOLD, 
            SUSTAINED_DURATION,
            sampling_interval
        )
        
        # Create label record
        label_record = {
            'time_index': i,
            'time_seconds': current_time,
            'label': 1 if is_hypotensive else 0,
            'future_MAP_min': min_future_map,
            'future_hypotension_duration': duration_below,
            'future_samples_available': actual_samples
        }
        
        labels.append(label_record)
    
    if len(labels) == 0:
        return None, "No valid time points for labeling (insufficient future data)"
    
    df_labels = pd.DataFrame(labels)
    
    return df_labels, None


def create_labels_for_all_cases():
    """
    Create labels for all raw cases
    
    Returns:
        Summary statistics and quality metrics
    """
    print("="*80)
    print("Hypotension Event Labeling - VitalDB Dataset")
    print("="*80)
    print(f"\nClinical Definition:")
    print(f"  - Sustained hypotension: MAP < {HYPOTENSION_THRESHOLD} mmHg for ≥{SUSTAINED_DURATION}s")
    print(f"  - Prediction horizon: {PREDICTION_HORIZON}s ({PREDICTION_HORIZON/60:.0f} minutes)")
    print(f"  - Prediction window: [{PREDICTION_START}s, {PREDICTION_END}s] ahead")
    print(f"\nLabeling Parameters:")
    print(f"  - Sampling interval: {SAMPLING_INTERVAL} seconds")
    print(f"  - Minimum valid samples: {MIN_VALID_SAMPLES*100:.0f}%")
    print("="*80)
    
    # Find all raw case files (NOT processed files)
    raw_files = sorted(config.DATA_DIR.glob("case_*.csv"))
    raw_files = [f for f in raw_files if '_processed' not in f.name]
    
    if len(raw_files) == 0:
        print("\n✗ No raw case files found in data/ directory")
        print("  Labels must be created from raw data (with absolute MAP values)")
        return
    
    print(f"\nFound {len(raw_files)} raw case files")
    print("="*80)
    
    successful_cases = []
    failed_cases = []
    label_statistics = []
    
    # Ensure output directory exists
    config.PROCESSED_DIR.mkdir(exist_ok=True)
    
    pbar = tqdm(raw_files, desc="Creating labels", unit="case")
    
    for raw_path in pbar:
        caseid = raw_path.stem.split('_')[1]
        pbar.set_description(f"Labeling case {caseid}")
        
        # Check if labels already exist
        label_path = config.PROCESSED_DIR / f"case_{caseid}_labels.csv"
        if label_path.exists():
            pbar.set_description(f"Skipping case {caseid} (labels exist)")
            successful_cases.append(caseid)
            continue
        
        # Load raw data
        try:
            df_raw = pd.read_csv(raw_path)
            
            # Check for required columns
            if 'ART_MBP' not in df_raw.columns or 'time_seconds' not in df_raw.columns:
                failed_cases.append(caseid)
                label_statistics.append({
                    'caseid': caseid,
                    'status': 'failed',
                    'error': 'Missing required columns'
                })
                continue
                
        except Exception as e:
            failed_cases.append(caseid)
            label_statistics.append({
                'caseid': caseid,
                'status': 'failed',
                'error': f'Error loading file: {str(e)}'
            })
            continue
        
        # Create labels
        df_labels, error = create_labels_for_case(df_raw, caseid, SAMPLING_INTERVAL)
        
        if df_labels is None:
            failed_cases.append(caseid)
            label_statistics.append({
                'caseid': caseid,
                'status': 'failed',
                'error': error
            })
            continue
        
        # Save labels
        df_labels.to_csv(label_path, index=False)
        
        # Collect statistics
        num_labels = len(df_labels)
        num_positive = df_labels['label'].sum()
        positive_rate = 100 * num_positive / num_labels if num_labels > 0 else 0
        
        label_statistics.append({
            'caseid': caseid,
            'status': 'success',
            'num_time_points': num_labels,
            'num_positive': num_positive,
            'num_negative': num_labels - num_positive,
            'positive_rate_percent': positive_rate,
            'min_future_map': df_labels['future_MAP_min'].min(),
            'mean_future_map': df_labels['future_MAP_min'].mean(),
            'max_hypotension_duration': df_labels['future_hypotension_duration'].max(),
            'label_file': str(label_path)
        })
        
        successful_cases.append(caseid)
        
        pbar.set_postfix({
            'success': len(successful_cases),
            'failed': len(failed_cases),
            'pos_rate': f'{positive_rate:.1f}%'
        })
    
    pbar.close()
    
    # Save statistics
    print("\nSaving labeling statistics...")
    df_stats = pd.DataFrame(label_statistics)
    stats_path = config.PROJECT_ROOT / 'labeling_statistics.csv'
    df_stats.to_csv(stats_path, index=False)
    print(f"✓ Statistics saved to: {stats_path}")
    
    # Summary
    print("\n" + "="*80)
    print("LABELING SUMMARY")
    print("="*80)
    print(f"✓ Successfully labeled: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_stats[df_stats['status'] == 'success']
        
        total_time_points = df_success['num_time_points'].sum()
        total_positive = df_success['num_positive'].sum()
        overall_positive_rate = 100 * total_positive / total_time_points if total_time_points > 0 else 0
        
        print(f"\nClass Distribution:")
        print(f"  Total time points: {total_time_points:,}")
        print(f"  Positive (pre-hypotensive): {total_positive:,} ({overall_positive_rate:.2f}%)")
        print(f"  Negative (stable): {total_time_points - total_positive:,} ({100-overall_positive_rate:.2f}%)")
        
        print(f"\nPer-Case Statistics:")
        print(f"  Mean time points per case: {df_success['num_time_points'].mean():.0f}")
        print(f"  Mean positive rate: {df_success['positive_rate_percent'].mean():.2f}%")
        print(f"  Median positive rate: {df_success['positive_rate_percent'].median():.2f}%")
        print(f"  Range: {df_success['positive_rate_percent'].min():.1f}% - {df_success['positive_rate_percent'].max():.1f}%")
        
        print(f"\nFuture MAP Statistics (in prediction windows):")
        print(f"  Mean minimum MAP: {df_success['min_future_map'].mean():.1f} mmHg")
        print(f"  Lowest MAP observed: {df_success['min_future_map'].min():.1f} mmHg")
        print(f"  Max hypotension duration: {df_success['max_hypotension_duration'].max():.0f} seconds")
        
        # Class imbalance assessment
        print(f"\n⚠ Class Imbalance Assessment:")
        if overall_positive_rate < 5:
            print(f"  Severe imbalance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Use SMOTE or class weights (scale_pos_weight={100/overall_positive_rate:.1f})")
        elif overall_positive_rate < 15:
            print(f"  Moderate imbalance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Use class weights (scale_pos_weight={50/overall_positive_rate:.1f})")
        else:
            print(f"  Reasonable balance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Standard training with threshold tuning")
    
    if len(failed_cases) > 0:
        print(f"\nCommon failure reasons:")
        df_failed = df_stats[df_stats['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  • {error}: {count}")
    
    print("="*80)
    print("\n✓ Labeling complete!")
    print(f"\nLabel files saved to: {config.PROCESSED_DIR}")
    print(f"Statistics: {stats_path}")
    print(f"\nNext steps:")
    print(f"  1. Review labeling_statistics.csv for class distribution")
    print(f"  2. Run feature_engineering.py to create ML features from PROCESSED data")
    print(f"  3. Merge labels with features for training dataset")
    print(f"  4. Address class imbalance in model training")
    print("="*80)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main labeling pipeline"""
    create_labels_for_all_cases()


if __name__ == "__main__":
    main()