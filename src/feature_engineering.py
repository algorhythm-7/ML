"""
Feature Engineering for Hypotension Prediction

This module extracts time-series features from vital sign windows to create
a feature matrix suitable for machine learning. Features capture cardiovascular
physiology, temporal trends, and compensatory responses that precede hypotension.

Clinical Rationale:
- Declining MAP + Rising HR = Compensatory response to hypovolemia
- Increasing variability = Hemodynamic instability
- Rate-pressure product = Cardiac workload indicator
- Trend slope = Direction and speed of change

All features use ONLY past 60 seconds to ensure no data leakage.
Labels use future windows as defined in labeling.py.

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

# Feature extraction window
FEATURE_WINDOW = 60  # seconds (use past 60 seconds for features)

# Moving average windows
MA_WINDOWS = [10, 30]  # seconds (short and medium term trends)

# Minimum valid samples for feature calculation
MIN_VALID_RATIO = 0.7  # Require 70% non-NaN values

# Vital sign columns (from raw data)
VITAL_COLS = ['ART_MBP', 'HR', 'ETCO2']

# ============================================================================
# STATISTICAL FEATURES
# ============================================================================

def compute_statistical_features(window_data, vital_name):
    """
    Compute statistical features for a vital sign window
    
    Args:
        window_data: Array of values (60 samples)
        vital_name: Name of vital sign
    
    Returns:
        Dictionary of features
    """
    features = {}
    prefix = f"{vital_name}_"
    
    # Remove NaN values for computation
    valid_data = window_data[~np.isnan(window_data)]
    
    if len(valid_data) < MIN_VALID_RATIO * len(window_data):
        # Too many missing values - return NaN features
        return {
            f"{prefix}mean": np.nan,
            f"{prefix}median": np.nan,
            f"{prefix}std": np.nan,
            f"{prefix}min": np.nan,
            f"{prefix}max": np.nan,
            f"{prefix}range": np.nan,
            f"{prefix}cv": np.nan,  # Coefficient of variation
            f"{prefix}slope": np.nan,
        }
    
    # Basic statistics
    features[f"{prefix}mean"] = np.mean(valid_data)
    features[f"{prefix}median"] = np.median(valid_data)
    features[f"{prefix}std"] = np.std(valid_data)
    features[f"{prefix}min"] = np.min(valid_data)
    features[f"{prefix}max"] = np.max(valid_data)
    features[f"{prefix}range"] = features[f"{prefix}max"] - features[f"{prefix}min"]
    
    # Coefficient of variation (normalized variability)
    if features[f"{prefix}mean"] != 0:
        features[f"{prefix}cv"] = features[f"{prefix}std"] / abs(features[f"{prefix}mean"])
    else:
        features[f"{prefix}cv"] = np.nan
    
    # Linear trend slope (change per second)
    if len(valid_data) >= 3:  # Need at least 3 points for trend
        x = np.arange(len(window_data))
        valid_mask = ~np.isnan(window_data)
        if np.sum(valid_mask) >= 3:
            # Use valid points only
            x_valid = x[valid_mask]
            y_valid = window_data[valid_mask]
            # Linear regression
            slope, _ = np.polyfit(x_valid, y_valid, 1)
            features[f"{prefix}slope"] = slope
        else:
            features[f"{prefix}slope"] = np.nan
    else:
        features[f"{prefix}slope"] = np.nan
    
    return features


# ============================================================================
# CARDIOVASCULAR FEATURES
# ============================================================================

def compute_cardiovascular_features(map_window, hr_window):
    """
    Compute cardiovascular physiology features
    
    Clinical significance:
    - Rate-pressure product (RPP): Cardiac workload indicator
    - MAP variability: Hemodynamic stability
    - Pulse pressure: Stroke volume and arterial stiffness (approximated)
    
    Args:
        map_window: Array of MAP values
        hr_window: Array of HR values
    
    Returns:
        Dictionary of cardiovascular features
    """
    features = {}
    
    # Rate-Pressure Product (RPP = HR × MAP)
    # Clinical: Higher RPP = Higher myocardial oxygen demand
    valid_map = map_window[~np.isnan(map_window)]
    valid_hr = hr_window[~np.isnan(hr_window)]
    
    if len(valid_map) > 0 and len(valid_hr) > 0:
        # Use mean values for RPP
        mean_map = np.mean(valid_map)
        mean_hr = np.mean(valid_hr)
        features['rate_pressure_product'] = mean_hr * mean_map
        
        # MAP variability (normalized)
        if mean_map > 0:
            features['map_variability'] = np.std(valid_map) / mean_map
        else:
            features['map_variability'] = np.nan
        
        # HR variability (normalized) - indicator of autonomic regulation
        if mean_hr > 0:
            features['hr_variability'] = np.std(valid_hr) / mean_hr
        else:
            features['hr_variability'] = np.nan
    else:
        features['rate_pressure_product'] = np.nan
        features['map_variability'] = np.nan
        features['hr_variability'] = np.nan
    
    # Pulse pressure approximation
    # Note: We don't have direct SBP/DBP, but MAP ≈ DBP + 1/3(SBP-DBP)
    # For now, we'll use MAP variability as a proxy for pulse pressure variability
    # In clinical practice, pulse pressure = SBP - DBP
    # A more sophisticated approach would estimate from waveform if available
    
    return features


# ============================================================================
# CROSS-SIGNAL FEATURES
# ============================================================================

def compute_cross_signal_features(map_window, hr_window, spo2_window):
    """
    Compute features capturing relationships between vital signs
    
    Clinical significance:
    - HR-MAP correlation: Normal compensatory response shows negative correlation
      (MAP drops → HR rises to compensate)
    - HR-SpO2 correlation: Hypoxia typically increases HR
    
    Args:
        map_window: Array of MAP values
        hr_window: Array of HR values
        spo2_window: Array of SpO2 values
    
    Returns:
        Dictionary of cross-signal features
    """
    features = {}
    
    # Remove NaN values
    valid_indices = ~(np.isnan(map_window) | np.isnan(hr_window))
    
    if np.sum(valid_indices) >= 10:  # Need at least 10 valid paired samples
        map_valid = map_window[valid_indices]
        hr_valid = hr_window[valid_indices]
        
        # HR-MAP correlation
        # Clinical: Negative correlation suggests compensatory response
        if len(map_valid) >= 3 and np.std(map_valid) > 0 and np.std(hr_valid) > 0:
            features['hr_map_correlation'] = np.corrcoef(hr_valid, map_valid)[0, 1]
        else:
            features['hr_map_correlation'] = np.nan
    else:
        features['hr_map_correlation'] = np.nan
    
    # HR-SpO2 correlation
    valid_indices_spo2 = ~(np.isnan(hr_window) | np.isnan(spo2_window))
    
    if np.sum(valid_indices_spo2) >= 10:
        hr_valid = hr_window[valid_indices_spo2]
        spo2_valid = spo2_window[valid_indices_spo2]
        
        if len(hr_valid) >= 3 and np.std(hr_valid) > 0 and np.std(spo2_valid) > 0:
            features['hr_spo2_correlation'] = np.corrcoef(hr_valid, spo2_valid)[0, 1]
        else:
            features['hr_spo2_correlation'] = np.nan
    else:
        features['hr_spo2_correlation'] = np.nan
    
    # Rate of change features (delta over window)
    # Clinical: Rapid changes indicate instability
    if np.sum(~np.isnan(map_window)) >= 2:
        valid_map = map_window[~np.isnan(map_window)]
        # Change from start to end of window
        features['delta_map'] = valid_map[-1] - valid_map[0]
        # Rate of change per second
        features['delta_map_rate'] = features['delta_map'] / FEATURE_WINDOW
    else:
        features['delta_map'] = np.nan
        features['delta_map_rate'] = np.nan
    
    if np.sum(~np.isnan(hr_window)) >= 2:
        valid_hr = hr_window[~np.isnan(hr_window)]
        features['delta_hr'] = valid_hr[-1] - valid_hr[0]
        features['delta_hr_rate'] = features['delta_hr'] / FEATURE_WINDOW
    else:
        features['delta_hr'] = np.nan
        features['delta_hr_rate'] = np.nan
    
    return features


# ============================================================================
# TEMPORAL FEATURES
# ============================================================================

def compute_temporal_features(time_seconds, surgery_start_time=0):
    """
    Compute temporal context features
    
    Args:
        time_seconds: Current time in seconds
        surgery_start_time: Surgery start time in seconds (default 0)
    
    Returns:
        Dictionary of temporal features
    """
    features = {}
    
    # Time since surgery start (in minutes)
    # Clinical: Hypotension risk varies through surgery phases
    features['time_since_start_min'] = (time_seconds - surgery_start_time) / 60
    
    # Could add more temporal features if needed:
    # - Time of day (circadian effects)
    # - Surgery phase (induction, maintenance, emergence)
    # - Duration remaining (if known)
    
    return features


def compute_moving_averages(window_data, ma_windows):
    """
    Compute moving averages over different time scales
    
    Args:
        window_data: Array of values
        ma_windows: List of moving average window sizes
    
    Returns:
        Dictionary of moving average features
    """
    features = {}
    
    for ma_size in ma_windows:
        if len(window_data) >= ma_size:
            # Get last ma_size samples
            recent_data = window_data[-ma_size:]
            valid_data = recent_data[~np.isnan(recent_data)]
            
            if len(valid_data) >= ma_size * MIN_VALID_RATIO:
                features[f'ma_{ma_size}s'] = np.mean(valid_data)
            else:
                features[f'ma_{ma_size}s'] = np.nan
        else:
            features[f'ma_{ma_size}s'] = np.nan
    
    return features


# ============================================================================
# MAIN FEATURE EXTRACTION
# ============================================================================

def extract_features_for_case(raw_path, label_path):
    """
    Extract all features for a single case
    
    Args:
        raw_path: Path to raw case data
        label_path: Path to labels
    
    Returns:
        DataFrame with features and labels, or None if error
    """
    caseid = raw_path.stem.split('_')[1]
    
    # Load raw data (for absolute values)
    try:
        df_raw = pd.read_csv(raw_path)
    except Exception as e:
        return None, f"Error loading raw data: {str(e)}"
    
    # Load labels
    try:
        df_labels = pd.read_csv(label_path)
    except Exception as e:
        return None, f"Error loading labels: {str(e)}"
    
    # Check required columns
    required_cols = ['time_seconds'] + VITAL_COLS
    missing_cols = [col for col in required_cols if col not in df_raw.columns]
    if missing_cols:
        return None, f"Missing columns: {missing_cols}"
    
    # Extract features for each time point in labels
    feature_records = []
    
    for _, label_row in df_labels.iterrows():
        time_idx = int(label_row['time_index'])
        time_seconds = label_row['time_seconds']
        label = label_row['label']
        
        # Define feature window: past 60 seconds ending at current time
        window_start_idx = max(0, time_idx - FEATURE_WINDOW)
        window_end_idx = time_idx + 1  # Include current sample
        
        # Extract window data
        window_df = df_raw.iloc[window_start_idx:window_end_idx]
        
        if len(window_df) < FEATURE_WINDOW * MIN_VALID_RATIO:
            # Not enough data in window - skip
            continue
        
        # Initialize feature dict
        features = {
            'case_id': caseid,
            'time_index': time_idx,
            'time_seconds': time_seconds,
        }
        
        # 1. Statistical features for each vital sign
        for vital in VITAL_COLS:
            if vital in window_df.columns:
                window_data = window_df[vital].values
                stat_features = compute_statistical_features(window_data, vital)
                features.update(stat_features)
                
                # Moving averages for MAP and HR (most important)
                if vital in ['ART_MBP', 'HR']:
                    ma_features = compute_moving_averages(window_data, MA_WINDOWS)
                    ma_features = {f"{vital}_{k}": v for k, v in ma_features.items()}
                    features.update(ma_features)
        
        # 2. Cardiovascular features
        if 'ART_MBP' in window_df.columns and 'HR' in window_df.columns:
            map_window = window_df['ART_MBP'].values
            hr_window = window_df['HR'].values
            cardio_features = compute_cardiovascular_features(map_window, hr_window)
            features.update(cardio_features)
        
        # 3. Cross-signal features
        if all(col in window_df.columns for col in ['ART_MBP', 'HR', 'SpO2']):
            map_window = window_df['ART_MBP'].values
            hr_window = window_df['HR'].values
            spo2_window = window_df['SpO2'].values
            cross_features = compute_cross_signal_features(map_window, hr_window, spo2_window)
            features.update(cross_features)
        
        # 4. Temporal features
        temporal_features = compute_temporal_features(time_seconds)
        features.update(temporal_features)
        
        # 5. Add label
        features['label'] = label
        
        # Add diagnostic fields from labels
        if 'future_MAP_min' in label_row:
            features['future_MAP_min'] = label_row['future_MAP_min']
        
        feature_records.append(features)
    
    if len(feature_records) == 0:
        return None, "No valid feature windows extracted"
    
    df_features = pd.DataFrame(feature_records)
    
    return df_features, None


def create_features_for_all_cases():
    """
    Extract features for all cases and combine into master feature matrix
    """
    print("="*80)
    print("Feature Engineering for Hypotension Prediction")
    print("="*80)
    print(f"\nFeature extraction parameters:")
    print(f"  - Feature window: {FEATURE_WINDOW} seconds (past data only)")
    print(f"  - Moving average windows: {MA_WINDOWS} seconds")
    print(f"  - Minimum valid ratio: {MIN_VALID_RATIO * 100:.0f}%")
    print(f"\nFeature categories:")
    print(f"  - Statistical (per vital): mean, median, std, min, max, range, CV, slope")
    print(f"  - Cardiovascular: rate-pressure product, variabilities")
    print(f"  - Cross-signal: correlations, rate of change")
    print(f"  - Temporal: time since surgery start, moving averages")
    print("="*80)
    
    # Find all cases with labels
    label_files = sorted(config.PROCESSED_DIR.glob("case_*_labels.csv"))
    
    if len(label_files) == 0:
        print("\n✗ No label files found. Run labeling.py first!")
        return
    
    print(f"\nFound {len(label_files)} labeled cases")
    print("="*80)
    
    all_features = []
    successful_cases = []
    failed_cases = []
    feature_stats = []
    
    pbar = tqdm(label_files, desc="Extracting features", unit="case")
    
    for label_path in pbar:
        caseid = label_path.stem.split('_')[1]
        pbar.set_description(f"Case {caseid}")
        
        # Find corresponding raw data
        raw_path = config.DATA_DIR / f"case_{caseid}.csv"
        
        if not raw_path.exists():
            failed_cases.append(caseid)
            feature_stats.append({
                'caseid': caseid,
                'status': 'failed',
                'error': 'Raw data not found'
            })
            continue
        
        # Extract features
        df_features, error = extract_features_for_case(raw_path, label_path)
        
        if df_features is None:
            failed_cases.append(caseid)
            feature_stats.append({
                'caseid': caseid,
                'status': 'failed',
                'error': error
            })
            continue
        
        # Append to master list
        all_features.append(df_features)
        successful_cases.append(caseid)
        
        # Collect statistics
        num_samples = len(df_features)
        num_positive = df_features['label'].sum()
        num_features = len(df_features.columns) - 5  # Exclude metadata columns
        
        feature_stats.append({
            'caseid': caseid,
            'status': 'success',
            'num_samples': num_samples,
            'num_positive': num_positive,
            'num_features': num_features,
        })
        
        pbar.set_postfix({
            'success': len(successful_cases),
            'failed': len(failed_cases)
        })
    
    pbar.close()
    
    if len(all_features) == 0:
        print("\n✗ No features extracted!")
        return
    
    # Combine all features
    print("\nCombining feature matrices...")
    df_all_features = pd.concat(all_features, ignore_index=True)
    
    # Save master feature matrix
    output_path = config.PROCESSED_DIR / 'features_all.csv'
    print(f"Saving master feature matrix to: {output_path}")
    df_all_features.to_csv(output_path, index=False)
    
    # Save statistics
    df_stats = pd.DataFrame(feature_stats)
    stats_path = config.PROJECT_ROOT / 'feature_engineering_stats.csv'
    df_stats.to_csv(stats_path, index=False)
    
    # Summary
    print("\n" + "="*80)
    print("FEATURE ENGINEERING SUMMARY")
    print("="*80)
    print(f"✓ Successfully processed: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    print(f"\nMaster Feature Matrix:")
    print(f"  Total samples: {len(df_all_features):,}")
    print(f"  Total features: {len(df_all_features.columns) - 5}")  # Exclude metadata
    print(f"  Positive class: {df_all_features['label'].sum():,} ({100*df_all_features['label'].mean():.2f}%)")
    print(f"  Negative class: {(1-df_all_features['label']).sum():,} ({100*(1-df_all_features['label']).mean():.2f}%)")
    
    print(f"\nFeature completeness:")
    feature_cols = [col for col in df_all_features.columns 
                   if col not in ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']]
    
    missing_pct = 100 * df_all_features[feature_cols].isna().sum() / len(df_all_features)
    high_missing = missing_pct[missing_pct > 20].sort_values(ascending=False)
    
    if len(high_missing) > 0:
        print(f"  Features with >20% missing:")
        for feat, pct in high_missing.head(5).items():
            print(f"    - {feat}: {pct:.1f}%")
    else:
        print(f"  ✓ All features <20% missing")
    
    print(f"\n  Overall missing: {df_all_features[feature_cols].isna().mean().mean() * 100:.2f}%")
    
    print("="*80)
    print("\n✓ Feature engineering complete!")
    print(f"\nOutput files:")
    print(f"  - Master feature matrix: {output_path}")
    print(f"  - Statistics: {stats_path}")
    print(f"\nNext steps:")
    print(f"  1. Review feature distributions and correlations")
    print(f"  2. Handle missing values (if any)")
    print(f"  3. Run model_training.py to train predictive models")
    print("="*80)


def main():
    """Main feature engineering pipeline"""
    create_features_for_all_cases()


if __name__ == "__main__":
    main()

