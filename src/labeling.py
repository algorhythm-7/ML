"""
Hypotension Event Labeling for VitalDB Dataset

This module creates binary labels for hypotension prediction. Labels indicate whether
sustained hypotension will occur in the next 3 minutes, giving clinicians time to
intervene before hemodynamic instability develops.

Clinical Definition:
- Sustained hypotension = MAP < 65 mmHg for ≥60 consecutive seconds
- Prediction horizon = 180 seconds (3 minutes ahead)
- Based on: JAMA 2022 guidelines for perioperative MAP management

Why 3 minutes?
- Sufficient time for anesthesiologist to assess situation
- Time to prepare vasopressor (e.g., phenylephrine, ephedrine)
- Time to adjust anesthetic depth or fluid administration
- Too short: no time to act; Too long: prediction becomes uncertain

Why MAP < 65 mmHg?
- Strong evidence for adverse outcomes below this threshold
- Associated with acute kidney injury, myocardial injury, stroke
- Widely accepted in perioperative medicine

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
PREDICTION_END = 240        # seconds (predict up to 4 minutes, check 60-240s window)
PREDICTION_HORIZON = PREDICTION_END - PREDICTION_START  # 180s = 3 minutes

# Labeling parameters
SLIDING_STRIDE = 5          # seconds (create label every 5 seconds)
MIN_VALID_SAMPLES = 0.8     # Require 80% valid (non-NaN) samples in future window

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def detect_sustained_hypotension(map_values, threshold=65, min_duration=60):
    """
    Detect if there is sustained hypotension in a MAP time series
    
    Clinical definition: MAP < threshold for at least min_duration consecutive seconds
    
    Args:
        map_values: Array of MAP values (1 sample per second)
        threshold: MAP threshold in mmHg
        min_duration: Minimum duration in seconds
    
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
    
    durations = ends - starts
    
    # Check if any duration >= min_duration
    if len(durations) > 0 and np.max(durations) >= min_duration:
        min_map = np.nanmin(map_values)
        max_duration = np.max(durations)
        return True, min_map, max_duration
    
    return False, np.nanmin(map_values), np.max(durations) if len(durations) > 0 else 0


def create_labels_for_case(df, caseid):
    """
    Create hypotension prediction labels for a single case
    
    For each time point t:
    - Look at future window [t+60s, t+240s]
    - Label = 1 if sustained hypotension occurs in this window
    - Label = 0 otherwise
    
    Args:
        df: DataFrame with preprocessed vital signs
        caseid: Case ID for logging
    
    Returns:
        DataFrame with labels or None if insufficient data
    """
    # Check if we have MAP data
    if 'ART_MBP' not in df.columns:
        return None, "Missing ART_MBP column"
    
    # Convert normalized MAP back to absolute values for threshold detection
    # We need absolute MAP values to apply the 65 mmHg threshold
    # Normalized values are relative changes, so we need baseline
    
    # Check if we have time column
    if 'time_seconds' not in df.columns:
        return None, "Missing time_seconds column"
    
    # Note: The preprocessed data is normalized, but for labeling we need absolute MAP
    # We'll need to work with the original (non-normalized) MAP or denormalize
    # For now, let's check if this is normalized data or raw data
    
    map_values = df['ART_MBP'].values
    time_values = df['time_seconds'].values
    
    # Check if data looks normalized (values between -1 and 1) or absolute (>10)
    non_nan_map = map_values[~np.isnan(map_values)]
    if len(non_nan_map) > 0:
        map_range = np.max(np.abs(non_nan_map))
        is_normalized = map_range < 5  # Normalized data typically in [-0.5, 0.5]
    else:
        return None, "All MAP values are NaN"
    
    if is_normalized:
        return None, "Data appears to be normalized - labels should be created from raw data"
    
    # Create labels using sliding window
    labels = []
    num_samples = len(df)
    
    # Iterate through time points with stride
    for i in range(0, num_samples, SLIDING_STRIDE):
        current_time = time_values[i]
        
        # Define future window: [t+60s, t+240s]
        future_start_time = current_time + PREDICTION_START
        future_end_time = current_time + PREDICTION_END
        
        # Find samples in this future window
        future_mask = (time_values >= future_start_time) & (time_values < future_end_time)
        
        # Check if we have enough future data
        expected_samples = PREDICTION_HORIZON  # 180 samples at 1 Hz
        actual_samples = np.sum(future_mask)
        
        if actual_samples < 0.5 * expected_samples:
            # Not enough future data (near end of surgery) - skip this time point
            continue
        
        # Get future MAP values
        future_map = map_values[future_mask]
        
        # Detect sustained hypotension in future window
        is_hypotensive, min_future_map, duration_below = detect_sustained_hypotension(
            future_map, 
            HYPOTENSION_THRESHOLD, 
            SUSTAINED_DURATION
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
        return None, "No valid time points for labeling"
    
    df_labels = pd.DataFrame(labels)
    
    return df_labels, None


def load_raw_case_for_labeling(processed_path):
    """
    Load processed case but check if we need raw data for labeling
    
    Since preprocessed data is normalized, we need the raw (absolute) MAP values
    to apply the 65 mmHg threshold. This function attempts to load the corresponding
    raw file.
    
    Args:
        processed_path: Path to processed CSV
    
    Returns:
        DataFrame with absolute MAP values, or None
    """
    # Extract case ID
    caseid = processed_path.stem.split('_')[1]
    
    # Try to find corresponding raw file
    raw_path = config.DATA_DIR / f"case_{caseid}.csv"
    
    if not raw_path.exists():
        return None, "Raw data file not found - needed for absolute MAP values"
    
    try:
        df_raw = pd.read_csv(raw_path)
        
        # Check for required columns
        if 'ART_MBP' not in df_raw.columns or 'time_seconds' not in df_raw.columns:
            return None, "Raw data missing required columns"
        
        return df_raw, None
        
    except Exception as e:
        return None, f"Error loading raw data: {str(e)}"


def create_labels_for_all_cases():
    """
    Create labels for all processed cases
    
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
    print(f"  - Sliding stride: {SLIDING_STRIDE} seconds")
    print(f"  - Minimum valid samples: {MIN_VALID_SAMPLES*100:.0f}%")
    print("="*80)
    
    # Find all raw case files (we need raw data for absolute MAP values)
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
        df_raw, error = load_raw_case_for_labeling(raw_path)
        if df_raw is None:
            failed_cases.append(caseid)
            label_statistics.append({
                'caseid': caseid,
                'status': 'failed',
                'error': error
            })
            continue
        
        # Create labels
        df_labels, error = create_labels_for_case(df_raw, caseid)
        
        if df_labels is None:
            failed_cases.append(caseid)
            label_statistics.append({
                'caseid': caseid,
                'status': 'failed',
                'error': error
            })
            continue
        
        # Save labels
        label_path.parent.mkdir(exist_ok=True)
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
        overall_positive_rate = 100 * total_positive / total_time_points
        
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
        
        # Class imbalance assessment
        print(f"\n⚠ Class Imbalance:")
        if overall_positive_rate < 5:
            print(f"  Severe imbalance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Use SMOTE or class weights in training")
        elif overall_positive_rate < 15:
            print(f"  Moderate imbalance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Use class weights or scale_pos_weight in XGBoost")
        else:
            print(f"  Reasonable balance ({overall_positive_rate:.2f}% positive)")
            print(f"  Recommendation: Standard training with careful threshold tuning")
    
    if len(failed_cases) > 0:
        print(f"\nCommon failure reasons:")
        df_failed = df_stats[df_stats['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  - {error}: {count}")
    
    print("="*80)
    print("\n✓ Labeling complete!")
    print(f"\nLabel files saved to: {config.PROCESSED_DIR}")
    print(f"Statistics: {stats_path}")
    print(f"\nNext steps:")
    print(f"  1. Review labeling_statistics.csv for class distribution")
    print(f"  2. Run feature_engineering.py to create ML features")
    print(f"  3. Address class imbalance in model training")
    print("="*80)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main labeling pipeline"""
    create_labels_for_all_cases()


if __name__ == "__main__":
    main()

