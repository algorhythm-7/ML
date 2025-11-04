# labeling_absolute.py
"""
CORRECTED LABELING - USES ABSOLUTE MAP VALUES & 5-SECOND INTERVALS

Key Changes:
1. Uses absolute MAP values from corrected preprocessing
2. Aligns with 5-second intervals (not raw data timing)
3. Consistent clinical definition but with proper time alignment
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
# CORRECTED LABELING CONFIGURATION
# ============================================================================

# Clinical thresholds (evidence-based)
HYPOTENSION_THRESHOLD = 65  # mmHg MAP (ABSOLUTE VALUE)
SUSTAINED_DURATION = 60     # seconds (minimum duration)

# Prediction window (using 5-second intervals)
PREDICTION_START = 60       # seconds (ignore immediate 60s)
PREDICTION_END = 240        # seconds (predict up to 4 minutes ahead)
PREDICTION_HORIZON = PREDICTION_END - PREDICTION_START  # 180s = 3 minutes

# Labeling parameters (ALIGNED with processed data)
SAMPLING_INTERVAL = 5       # seconds (matches our processed data)

# ============================================================================
# CORRECTED LABELING FUNCTIONS
# ============================================================================

def detect_sustained_hypotension_absolute(map_values, threshold=65, min_duration=60, sampling_interval=5):
    """
    Detect sustained hypotension using ABSOLUTE MAP values
    
    Args:
        map_values: Array of ABSOLUTE MAP values (mmHg)
        threshold: MAP threshold in mmHg
        min_duration: Minimum duration in seconds
        sampling_interval: Time between samples in seconds
    
    Returns:
        Boolean indicating if sustained hypotension occurred
    """
    if len(map_values) == 0:
        return False
    
    # Handle NaN values - consider them as "unknown" (not hypotensive)
    valid_mask = ~np.isnan(map_values)
    
    if np.sum(valid_mask) < 0.5 * len(map_values):  # Require at least 50% valid data
        return False
    
    # Find continuous segments below threshold
    below_threshold = map_values < threshold
    below_threshold[~valid_mask] = False  # NaN values not counted as hypotensive
    
    # Find runs of consecutive True values
    padded = np.concatenate([[False], below_threshold, [False]])
    edges = np.diff(padded.astype(int))
    
    starts = np.where(edges == 1)[0]  # Start of hypotensive periods
    ends = np.where(edges == -1)[0]   # End of hypotensive periods
    
    # Calculate durations in seconds
    durations = (ends - starts) * sampling_interval
    
    # Check if any duration >= min_duration
    if len(durations) > 0 and np.max(durations) >= min_duration:
        return True
    
    return False

def create_labels_for_case_absolute(df_processed, caseid, sampling_interval=5):
    """
    Create hypotension prediction labels using ABSOLUTE MAP values
    
    For each time point t:
    - Look at future window [t+60s, t+240s] (in 5-second intervals)
    - Label = 1 if sustained hypotension occurs in this window
    - Label = 0 otherwise
    
    Args:
        df_processed: DataFrame with ABSOLUTE vital signs (from corrected preprocessing)
        caseid: Case ID for logging
        sampling_interval: Time between samples in seconds (5)
    
    Returns:
        DataFrame with labels or None if insufficient data
    """
    # Check if we have absolute MAP data
    if 'ART_MBP_absolute' not in df_processed.columns:
        return None, "Missing ART_MBP_absolute column"
    
    # Check if we have time column
    if 'time_seconds' not in df_processed.columns:
        return None, "Missing time_seconds column"
    
    map_values = df_processed['ART_MBP_absolute'].values
    time_values = df_processed['time_seconds'].values
    
    # Verify this is absolute MAP data (not normalized)
    non_nan_map = map_values[~np.isnan(map_values)]
    if len(non_nan_map) == 0:
        return None, "All MAP values are NaN"
    
    map_median = np.median(non_nan_map)
    if map_median < 30 or map_median > 150:
        return None, f"Suspicious MAP range (median={map_median:.1f})"
    
    # Create labels using sliding window
    labels = []
    num_samples = len(df_processed)
    
    # Calculate how many samples we need in prediction window
    prediction_window_samples = int(PREDICTION_HORIZON / sampling_interval)
    
    # Iterate through time points (every 5 seconds)
    for i in range(num_samples):
        current_time = time_values[i]
        
        # Define future window: [t+60s, t+240s]
        future_start_time = current_time + PREDICTION_START
        future_end_time = current_time + PREDICTION_END
        
        # Find samples in this future window
        future_mask = (time_values >= future_start_time) & (time_values < future_end_time)
        future_indices = np.where(future_mask)[0]
        
        # Check if we have enough future data
        if len(future_indices) < 0.5 * prediction_window_samples:
            # Not enough future data (near end of surgery) - skip this time point
            continue
        
        # Get future MAP values (ABSOLUTE)
        future_map = map_values[future_indices]
        
        # Detect sustained hypotension in future window
        is_hypotensive = detect_sustained_hypotension_absolute(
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
            'current_MAP_absolute': map_values[i],
            'future_samples_available': len(future_indices)
        }
        
        # Add relative values if available
        if 'ART_MBP_relative' in df_processed.columns:
            label_record['current_MAP_relative'] = df_processed['ART_MBP_relative'].iloc[i]
        
        labels.append(label_record)
    
    if len(labels) == 0:
        return None, "No valid time points for labeling (insufficient future data)"
    
    df_labels = pd.DataFrame(labels)
    
    return df_labels, None

def create_labels_for_all_cases_absolute():
    """
    Create labels for all corrected processed cases
    """
    print("="*80)
    print("CORRECTED HYPOTENSION LABELING - ABSOLUTE VALUES")
    print("="*80)
    print(f"\nClinical Definition:")
    print(f"  - Sustained hypotension: MAP < {HYPOTENSION_THRESHOLD} mmHg for ≥{SUSTAINED_DURATION}s")
    print(f"  - Prediction horizon: {PREDICTION_HORIZON}s ({PREDICTION_HORIZON/60:.0f} minutes)")
    print(f"  - Prediction window: [{PREDICTION_START}s, {PREDICTION_END}s] ahead")
    print(f"\nLabeling Parameters:")
    print(f"  - Sampling interval: {SAMPLING_INTERVAL} seconds")
    print("="*80)
    
    # Find all corrected processed case files
    processed_files = sorted(config.PROCESSED_DIR.glob("*_processed_absolute.csv"))
    
    if len(processed_files) == 0:
        print("\n❌ No corrected processed case files found")
        print("   Please run preprocessing_absolute.py first")
        return
    
    print(f"\nFound {len(processed_files)} corrected processed case files")
    print("="*80)
    
    successful_cases = []
    failed_cases = []
    label_statistics = []
    
    pbar = tqdm(processed_files, desc="Creating labels", unit="case")
    
    for processed_path in pbar:
        caseid = processed_path.stem.split('_')[1]
        pbar.set_description(f"Labeling case {caseid}")
        
        # Check if labels already exist
        label_path = config.PROCESSED_DIR / f"case_{caseid}_labels_absolute.csv"
        if label_path.exists():
            pbar.set_description(f"Skipping case {caseid} (labels exist)")
            successful_cases.append(caseid)
            continue
        
        # Load processed data
        try:
            df_processed = pd.read_csv(processed_path)
        except Exception as e:
            failed_cases.append(caseid)
            label_statistics.append({
                'caseid': caseid,
                'status': 'failed',
                'error': f'Error loading file: {str(e)}'
            })
            continue
        
        # Create labels
        df_labels, error = create_labels_for_case_absolute(df_processed, caseid, SAMPLING_INTERVAL)
        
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
    print("\n💾 Saving labeling statistics...")
    df_stats = pd.DataFrame(label_statistics)
    stats_path = config.PROJECT_ROOT / 'labeling_absolute_statistics.csv'
    df_stats.to_csv(stats_path, index=False)
    
    # Summary
    print("\n" + "="*80)
    print("CORRECTED LABELING SUMMARY")
    print("="*80)
    print(f"✅ Successfully labeled: {len(successful_cases)} cases")
    print(f"❌ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_stats[df_success['status'] == 'success']
        
        total_time_points = df_success['num_time_points'].sum()
        total_positive = df_success['num_positive'].sum()
        overall_positive_rate = 100 * total_positive / total_time_points if total_time_points > 0 else 0
        
        print(f"\n📊 Class Distribution:")
        print(f"  Total time points: {total_time_points:,}")
        print(f"  Positive (pre-hypotensive): {total_positive:,} ({overall_positive_rate:.2f}%)")
        print(f"  Negative (stable): {total_time_points - total_positive:,} ({100-overall_positive_rate:.2f}%)")
        
        print(f"\n📈 Per-Case Statistics:")
        print(f"  Mean time points per case: {df_success['num_time_points'].mean():.0f}")
        print(f"  Mean positive rate: {df_success['positive_rate_percent'].mean():.2f}%")
        print(f"  Range: {df_success['positive_rate_percent'].min():.1f}% - {df_success['positive_rate_percent'].max():.1f}%")
    
    if len(failed_cases) > 0:
        print(f"\n❌ Common failure reasons:")
        df_failed = df_stats[df_stats['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  • {error}: {count}")
    
    print("="*80)
    print("\n✅ Corrected labeling complete!")
    print(f"📁 Label files saved to: {config.PROCESSED_DIR}")
    print(f"📊 Statistics: {stats_path}")
    print(f"\n🔜 Next: Generate clinical sequences with absolute values")
    print("="*80)

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main corrected labeling pipeline"""
    create_labels_for_all_cases_absolute()

if __name__ == "__main__":
    main()