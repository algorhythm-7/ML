"""
Feature Engineering for Hypotension Prediction - FIXED VERSION

CORRECTIONS APPLIED:
1. Fixed moving average calculation (sample-based instead of time-based)
2. Improved correlation calculation with better NaN handling
3. Added validation for feature window sampling
4. Enhanced cross-signal feature robustness

Author: DeepSeek & Healthcare AI Team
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
# CONFIGURATION - UPDATED
# ============================================================================

# Feature extraction window
FEATURE_WINDOW = 60  # seconds (use past 60 seconds for features)

# Moving average windows (in SAMPLES, not seconds)
MA_WINDOWS_SAMPLES = [2, 6]  # 10s (2 samples) and 30s (6 samples) at 5s intervals

# Minimum valid samples for feature calculation
MIN_VALID_RATIO = 0.7  # Require 70% non-NaN values

# Vital sign columns (from raw data)
CORE_VITAL_COLS = ['ART_MBP', 'HR', 'ETCO2']
OPTIONAL_VITAL_COLS = ['SpO2']

# Sampling interval from raw data (CRITICAL FIX)
RAW_SAMPLING_INTERVAL = 5  # seconds (from data_downloader2.py)

# ============================================================================
# STATISTICAL FEATURES - UNCHANGED
# ============================================================================

def compute_statistical_features(window_data, vital_name):
    """Compute statistical features for a vital sign window"""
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
            f"{prefix}cv": np.nan,
            f"{prefix}slope": np.nan,
        }
    
    # Basic statistics
    features[f"{prefix}mean"] = np.mean(valid_data)
    features[f"{prefix}median"] = np.median(valid_data)
    features[f"{prefix}std"] = np.std(valid_data)
    features[f"{prefix}min"] = np.min(valid_data)
    features[f"{prefix}max"] = np.max(valid_data)
    features[f"{prefix}range"] = features[f"{prefix}max"] - features[f"{prefix}min"]
    
    # Coefficient of variation
    if features[f"{prefix}mean"] != 0:
        features[f"{prefix}cv"] = features[f"{prefix}std"] / abs(features[f"{prefix}mean"])
    else:
        features[f"{prefix}cv"] = np.nan
    
    # Linear trend slope
    if len(valid_data) >= 3:
        x = np.arange(len(window_data))
        valid_mask = ~np.isnan(window_data)
        if np.sum(valid_mask) >= 3:
            x_valid = x[valid_mask]
            y_valid = window_data[valid_mask]
            slope, _ = np.polyfit(x_valid, y_valid, 1)
            features[f"{prefix}slope"] = slope
        else:
            features[f"{prefix}slope"] = np.nan
    else:
        features[f"{prefix}slope"] = np.nan
    
    return features

# ============================================================================
# FIXED MOVING AVERAGE CALCULATION
# ============================================================================

def compute_moving_averages(window_data, ma_windows_samples):
    """
    Compute moving averages over different sample windows
    
    FIX: Uses sample-based windows instead of time-based
    """
    features = {}
    
    for ma_samples in ma_windows_samples:
        if len(window_data) >= ma_samples:
            # Get last ma_samples samples
            recent_data = window_data[-ma_samples:]
            valid_data = recent_data[~np.isnan(recent_data)]
            
            if len(valid_data) >= ma_samples * MIN_VALID_RATIO:
                # Convert sample count back to seconds for feature name
                window_seconds = ma_samples * RAW_SAMPLING_INTERVAL
                features[f'ma_{window_seconds}s'] = np.mean(valid_data)
            else:
                window_seconds = ma_samples * RAW_SAMPLING_INTERVAL
                features[f'ma_{window_seconds}s'] = np.nan
        else:
            window_seconds = ma_samples * RAW_SAMPLING_INTERVAL
            features[f'ma_{window_seconds}s'] = np.nan
    
    return features

# ============================================================================
# IMPROVED CARDIOVASCULAR FEATURES
# ============================================================================

def compute_cardiovascular_features(map_window, hr_window, etco2_window=None):
    """Compute cardiovascular physiology features with better NaN handling"""
    features = {}

    # Basic validity check with improved NaN handling
    valid_map = map_window[~np.isnan(map_window)]
    valid_hr = hr_window[~np.isnan(hr_window)]
    
    if len(valid_map) >= 3 and len(valid_hr) >= 3:
        mean_map = np.mean(valid_map)
        mean_hr = np.mean(valid_hr)
        features['rate_pressure_product'] = mean_hr * mean_map

        features['map_variability'] = np.std(valid_map) / mean_map if mean_map > 0 else np.nan
        features['hr_variability'] = np.std(valid_hr) / mean_hr if mean_hr > 0 else np.nan
    else:
        features['rate_pressure_product'] = np.nan
        features['map_variability'] = np.nan
        features['hr_variability'] = np.nan

    # ETCO2-based features with improved validation
    if etco2_window is not None:
        valid_etco2 = etco2_window[~np.isnan(etco2_window)]
        valid_map_for_etco2 = map_window[~np.isnan(map_window)]
        
        if len(valid_etco2) >= 3 and len(valid_map_for_etco2) >= 3:
            mean_etco2 = np.mean(valid_etco2)
            mean_map_etco2 = np.mean(valid_map_for_etco2)
            features['etco2_map_ratio'] = mean_etco2 / mean_map_etco2 if mean_map_etco2 > 0 else np.nan
            features['etco2_variability'] = np.std(valid_etco2) / mean_etco2 if mean_etco2 > 0 else np.nan
        else:
            features['etco2_map_ratio'] = np.nan
            features['etco2_variability'] = np.nan
    else:
        features['etco2_map_ratio'] = np.nan
        features['etco2_variability'] = np.nan

    return features

# ============================================================================
# IMPROVED CROSS-SIGNAL FEATURES
# ============================================================================

def compute_cross_signal_features(map_window, hr_window, etco2_window=None):
    """
    Compute features capturing relationships between vital signs
    
    IMPROVEMENTS:
    - Better NaN handling in correlations
    - More robust correlation calculations
    - Minimum sample requirements adjusted
    """
    features = {}
    
    # HR-MAP correlation with improved validation
    valid_indices = ~(np.isnan(map_window) | np.isnan(hr_window))
    
    if np.sum(valid_indices) >= 6:  # Reduced from 10 to 6 for robustness
        map_valid = map_window[valid_indices]
        hr_valid = hr_window[valid_indices]
        
        # Additional validation for correlation
        if (len(map_valid) >= 5 and 
            np.std(map_valid) > 0.1 and  # Small threshold for real variability
            np.std(hr_valid) > 0.1):
            try:
                correlation = np.corrcoef(hr_valid, map_valid)[0, 1]
                # Handle potential NaN in correlation
                features['hr_map_correlation'] = correlation if not np.isnan(correlation) else 0.0
            except:
                features['hr_map_correlation'] = 0.0
        else:
            features['hr_map_correlation'] = 0.0  # No real variability
    else:
        features['hr_map_correlation'] = np.nan
    
    # ETCO2-MAP correlation (if ETCO2 available)
    if etco2_window is not None:
        valid_indices_etco2 = ~(np.isnan(map_window) | np.isnan(etco2_window))
        
        if np.sum(valid_indices_etco2) >= 6:
            map_valid = map_window[valid_indices_etco2]
            etco2_valid = etco2_window[valid_indices_etco2]
            
            if (len(map_valid) >= 5 and 
                np.std(map_valid) > 0.1 and 
                np.std(etco2_valid) > 0.1):
                try:
                    correlation = np.corrcoef(etco2_valid, map_valid)[0, 1]
                    features['etco2_map_correlation'] = correlation if not np.isnan(correlation) else 0.0
                except:
                    features['etco2_map_correlation'] = 0.0
            else:
                features['etco2_map_correlation'] = 0.0
        else:
            features['etco2_map_correlation'] = np.nan
        
        # ETCO2-HR correlation
        valid_indices_hr_etco2 = ~(np.isnan(hr_window) | np.isnan(etco2_window))
        
        if np.sum(valid_indices_hr_etco2) >= 6:
            hr_valid = hr_window[valid_indices_hr_etco2]
            etco2_valid = etco2_window[valid_indices_hr_etco2]
            
            if (len(hr_valid) >= 5 and 
                np.std(hr_valid) > 0.1 and 
                np.std(etco2_valid) > 0.1):
                try:
                    correlation = np.corrcoef(etco2_valid, hr_valid)[0, 1]
                    features['etco2_hr_correlation'] = correlation if not np.isnan(correlation) else 0.0
                except:
                    features['etco2_hr_correlation'] = 0.0
            else:
                features['etco2_hr_correlation'] = 0.0
        else:
            features['etco2_hr_correlation'] = np.nan
    
    # Rate of change features with improved validation
    valid_map = map_window[~np.isnan(map_window)]
    valid_hr = hr_window[~np.isnan(hr_window)]
    
    if len(valid_map) >= 4:  # Need enough points for meaningful delta
        # Use first and last valid values
        features['delta_map'] = valid_map[-1] - valid_map[0]
        features['delta_map_rate'] = features['delta_map'] / FEATURE_WINDOW
    else:
        features['delta_map'] = np.nan
        features['delta_map_rate'] = np.nan
    
    if len(valid_hr) >= 4:
        features['delta_hr'] = valid_hr[-1] - valid_hr[0]
        features['delta_hr_rate'] = features['delta_hr'] / FEATURE_WINDOW
    else:
        features['delta_hr'] = np.nan
        features['delta_hr_rate'] = np.nan
    
    if etco2_window is not None:
        valid_etco2 = etco2_window[~np.isnan(etco2_window)]
        if len(valid_etco2) >= 4:
            features['delta_etco2'] = valid_etco2[-1] - valid_etco2[0]
            features['delta_etco2_rate'] = features['delta_etco2'] / FEATURE_WINDOW
        else:
            features['delta_etco2'] = np.nan
            features['delta_etco2_rate'] = np.nan
    else:
        features['delta_etco2'] = np.nan
        features['delta_etco2_rate'] = np.nan
    
    return features

# ============================================================================
# TEMPORAL FEATURES - UNCHANGED
# ============================================================================

def compute_temporal_features(time_seconds, surgery_start_time=0):
    """Compute temporal context features"""
    features = {}
    features['time_since_start_min'] = (time_seconds - surgery_start_time) / 60
    return features

# ============================================================================
# UPDATED MAIN FEATURE EXTRACTION
# ============================================================================

def extract_features_for_case(raw_path, label_path):
    """
    Extract all features for a single case with improved validation
    """
    caseid = raw_path.stem.split('_')[1]
    
    # Load raw data
    try:
        df_raw = pd.read_csv(raw_path)
    except Exception as e:
        return None, f"Error loading raw data: {str(e)}"
    
    # Load labels
    try:
        df_labels = pd.read_csv(label_path)
    except Exception as e:
        return None, f"Error loading labels: {str(e)}"
    
    # Check REQUIRED columns
    required_cols = ['time_seconds'] + CORE_VITAL_COLS
    missing_cols = [col for col in required_cols if col not in df_raw.columns]
    if missing_cols:
        return None, f"Missing required columns: {missing_cols}"
    
    # Check which optional signals are available
    has_spo2 = 'SpO2' in df_raw.columns
    
    # Calculate samples in feature window (FIXED: based on actual sampling)
    samples_in_window = int(FEATURE_WINDOW / RAW_SAMPLING_INTERVAL)  # 12 samples for 60s at 5s intervals
    
    # Extract features for each time point in labels
    feature_records = []
    
    for _, label_row in df_labels.iterrows():
        time_idx = int(label_row['time_index'])
        time_seconds = label_row['time_seconds']
        label = label_row['label']
        
        # Define feature window: past 60 seconds ending at current time
        window_start_idx = max(0, time_idx - samples_in_window)
        window_end_idx = time_idx + 1  # Include current sample
        
        # Extract window data
        window_df = df_raw.iloc[window_start_idx:window_end_idx]
        
        # More flexible window validation
        if len(window_df) < samples_in_window * 0.5:  # Reduced from 0.7 to 0.5
            # Not enough data in window - skip
            continue
        
        # Initialize feature dict
        features = {
            'case_id': caseid,
            'time_index': time_idx,
            'time_seconds': time_seconds,
        }
        
        # 1. Statistical features for each CORE vital sign
        for vital in CORE_VITAL_COLS:
            if vital in window_df.columns:
                window_data = window_df[vital].values
                stat_features = compute_statistical_features(window_data, vital)
                features.update(stat_features)
                
                # MOVING AVERAGES FIX: Use sample-based windows
                if vital in ['ART_MBP', 'HR']:
                    ma_features = compute_moving_averages(window_data, MA_WINDOWS_SAMPLES)
                    ma_features_prefixed = {f"{vital}_{k}": v for k, v in ma_features.items()}
                    features.update(ma_features_prefixed)
        
        # Optional: Statistical features for SpO2 if available
        if has_spo2:
            window_data = window_df['SpO2'].values
            stat_features = compute_statistical_features(window_data, 'SpO2')
            features.update(stat_features)
        
        # 2. Cardiovascular features
        if 'ART_MBP' in window_df.columns and 'HR' in window_df.columns:
            map_window = window_df['ART_MBP'].values
            hr_window = window_df['HR'].values
            etco2_window = window_df['ETCO2'].values if 'ETCO2' in window_df.columns else None
            
            cardio_features = compute_cardiovascular_features(map_window, hr_window, etco2_window)
            features.update(cardio_features)
        
        # 3. Cross-signal features (IMPROVED)
        if 'ART_MBP' in window_df.columns and 'HR' in window_df.columns:
            map_window = window_df['ART_MBP'].values
            hr_window = window_df['HR'].values
            etco2_window = window_df['ETCO2'].values if 'ETCO2' in window_df.columns else None
            
            cross_features = compute_cross_signal_features(map_window, hr_window, etco2_window)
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

# ============================================================================
# MAIN FUNCTION - UPDATED (keep the rest of the function the same)
# ============================================================================

def create_features_for_all_cases():
    """
    Extract features for all cases and combine into master feature matrix
    """
    print("="*80)
    print("Feature Engineering for Hypotension Prediction - FIXED VERSION")
    print("="*80)
    print(f"\nFeature extraction parameters:")
    print(f"  - Feature window: {FEATURE_WINDOW} seconds")
    print(f"  - Raw sampling interval: {RAW_SAMPLING_INTERVAL} seconds")
    print(f"  - Samples in window: {int(FEATURE_WINDOW/RAW_SAMPLING_INTERVAL)}")
    print(f"  - Moving average windows: {MA_WINDOWS_SAMPLES} samples ({[x * RAW_SAMPLING_INTERVAL for x in MA_WINDOWS_SAMPLES]}s)")
    print(f"  - Minimum valid ratio: {MIN_VALID_RATIO * 100:.0f}%")
    print(f"\nCore vital signs (REQUIRED):")
    for vital in CORE_VITAL_COLS:
        print(f"  ✓ {vital}")
    print(f"\nOptional signals (if available):")
    for vital in OPTIONAL_VITAL_COLS:
        print(f"  ○ {vital}")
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
    print("FEATURE ENGINEERING SUMMARY - FIXED VERSION")
    print("="*80)
    print(f"✓ Successfully processed: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_stats[df_stats['status'] == 'success']  # FIXED
        
        total_time_points = df_success['num_time_points'].sum()
        total_positive = df_success['num_positive'].sum()
        overall_positive_rate = 100 * total_positive / total_time_points if total_time_points > 0 else 0
        
        print(f"\nClass Distribution:")
        print(f"  Total samples: {len(df_all_features):,}")
        print(f"  Positive (pre-hypotensive): {df_all_features['label'].sum():,} ({100*df_all_features['label'].mean():.2f}%)")
        print(f"  Negative (stable): {(1-df_all_features['label']).sum():,} ({100*(1-df_all_features['label'].mean()):.2f}%)")
        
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
    print(f"  1. Run model_training.py to train predictive models")
    print("="*80)

def main():
    """Main feature engineering pipeline"""
    create_features_for_all_cases()

if __name__ == "__main__":
    main()