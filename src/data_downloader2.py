"""
VitalDB Data Downloader for Hypotension Prediction Project - V3 OPTIMIZED

This script downloads cases for major resection surgeries with validated vital sign data.
Optimized based on real-world VitalDB data availability analysis.

Key Features V3:
- Two-tier data collection: Core signals (required) + Optional signals (bonus)
- Core: ART_MBP, HR, ETCO2 (clinically sufficient for hypotension prediction)
- Optional: SpO2 (nice to have but not required - often missing in VitalDB)
- Pre-filtering for arterial line presence
- Realistic quality thresholds based on surgical data

Author: Claude & Cursor AI & Team
Date: October 2025
"""

import pandas as pd
import numpy as np
import vitaldb
from pathlib import Path
from tqdm import tqdm
import sys
import os
import warnings
import time
warnings.filterwarnings('ignore')

# Add parent directory to path to import config
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# ============================================================================
# CONFIGURATION - TWO-TIER APPROACH
# ============================================================================

# Target surgery types - Specific for major resections with arterial lines
TARGET_SURGERY_KEYWORDS = {
    'hepatic': [
        'hepatectomy', 'liver resection', 'hemihepatectomy', 
        'segmentectomy', 'hepatic resection', 'liver tumor'
    ],
    'colorectal': [
        'low anterior resection', 'lar', 'total colectomy',
        'proctectomy', 'rectal resection', 'colorectal resection',
        'anterior resection', 'rectosigmoid'
    ],
    'pancreatic': [
        'whipple', 'pancreaticoduodenectomy', 'pancreatectomy',
        'distal pancreatectomy', 'pancreatic resection'
    ],
    'esophageal': [
        'esophagectomy', 'esophageal resection', 'ivor lewis'
    ],
    'gastric': [
        'gastrectomy', 'total gastrectomy', 'gastric resection'
    ]
}

# CORE SIGNALS - REQUIRED (Clinically essential for hypotension prediction)
CORE_TRACKS = {
    'ART_MBP': ['Solar8000/ART_MBP', 'SNUADC/ART'],  # Arterial BP - PRIMARY signal
    'HR': ['Solar8000/HR'],                           # Heart Rate - HRV is predictive
    'ETCO2': ['Solar8000/ETCO2']                      # End-tidal CO2 - cardiac output proxy
}

# OPTIONAL SIGNALS - Nice to have but not required (often missing in VitalDB)
OPTIONAL_TRACKS = {
    'SpO2': ['Solar8000/SpO2']  # Oxygen Saturation - lagging indicator
}

# Data quality thresholds (realistic for surgical data)
MIN_DURATION_MINUTES = 20   # Minimum surgery duration
MAX_MISSING_PERCENT = 30    # Maximum allowed missing data
SAMPLING_INTERVAL = 5.0     # seconds (resampled for efficiency)

# Physiological ranges for validation
PHYSIOLOGICAL_RANGES = {
    'ART_MBP': (25, 250),   # Mean arterial pressure (mmHg)
    'HR': (20, 220),        # Heart rate (bpm)
    'SpO2': (50, 100),      # Oxygen saturation (%)
    'ETCO2': (10, 60)       # End-tidal CO2 (mmHg)
}

# Out-of-range tolerance (surgical artifacts are common)
MAX_OUT_OF_RANGE_PERCENT = 15

# Target number of cases
TARGET_CASES = 250

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_case_metadata(metadata_path):
    """Load VitalDB case metadata from CSV"""
    print(f"Loading case metadata from: {metadata_path}")
    df = pd.read_csv(metadata_path)
    print(f"✓ Loaded {len(df)} total cases")
    return df


def filter_target_surgeries(df_cases):
    """Filter cases for target surgery types"""
    print("\n" + "="*80)
    print("FILTERING FOR MAJOR RESECTION SURGERIES")
    print("="*80)
    
    mask = pd.Series([False] * len(df_cases))
    surgery_counts = {}
    
    for surgery_type, keywords in TARGET_SURGERY_KEYWORDS.items():
        type_mask = pd.Series([False] * len(df_cases))
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if 'optype' in df_cases.columns:
                type_mask |= df_cases['optype'].fillna('').str.lower().str.contains(keyword_lower)
            if 'opname' in df_cases.columns:
                type_mask |= df_cases['opname'].fillna('').str.lower().str.contains(keyword_lower)
        
        count = type_mask.sum()
        if count > 0:
            surgery_counts[surgery_type] = count
            mask |= type_mask
    
    df_filtered = df_cases[mask].copy()
    
    print(f"\n✓ Found {len(df_filtered)} cases matching major resection surgeries")
    print(f"\nBreakdown by surgery category:")
    for surgery_type, count in sorted(surgery_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  • {surgery_type.capitalize()}: {count} cases")
    
    if 'optype' in df_filtered.columns and len(df_filtered) > 0:
        print(f"\nTop 10 specific surgery types:")
        for i, (optype, count) in enumerate(df_filtered['optype'].value_counts().head(10).items(), 1):
            print(f"  {i:2d}. {optype}: {count}")
    
    return df_filtered


def quick_check_arterial_line(caseid, timeout=10):
    """
    Quick pre-check if case has arterial BP data
    
    Args:
        caseid: Case ID to check
        timeout: Timeout in seconds
    
    Returns:
        Boolean indicating if arterial line data exists
    """
    try:
        vf = vitaldb.VitalFile(caseid, track_names=['Solar8000/ART_MBP'])
        df = vf.to_pandas(['Solar8000/ART_MBP'], interval=60)
        
        if df is not None and 'Solar8000/ART_MBP' in df.columns:
            data = df['Solar8000/ART_MBP'].values
            if len(data) > 10 and np.sum(~np.isnan(data)) > 5:
                return True
    except:
        try:
            vf = vitaldb.VitalFile(caseid, track_names=['SNUADC/ART'])
            df = vf.to_pandas(['SNUADC/ART'], interval=60)
            
            if df is not None and 'SNUADC/ART' in df.columns:
                data = df['SNUADC/ART'].values
                if len(data) > 10 and np.sum(~np.isnan(data)) > 5:
                    return True
        except:
            pass
    
    return False


def try_load_track(caseid, track_alternatives, timeout=30):
    """
    Try to load a vital sign track, trying alternative track names
    
    Args:
        caseid: Case ID to load
        track_alternatives: List of alternative track names to try
        timeout: Timeout in seconds for each attempt
    
    Returns:
        Tuple of (success, track_name, data)
    """
    for track_name in track_alternatives:
        try:
            vf = vitaldb.VitalFile(caseid, track_names=[track_name])
            df = vf.to_pandas([track_name], interval=SAMPLING_INTERVAL)
            
            if df is not None and len(df) > 0 and track_name in df.columns:
                data = df[track_name].values
                if len(data) > 0 and not np.all(np.isnan(data)):
                    return True, track_name, data
        except Exception as e:
            continue
    
    return False, None, None


def validate_vital_sign(data, vital_type):
    """
    Validate vital sign data quality
    
    Args:
        data: Numpy array of vital sign values
        vital_type: Type of vital sign ('ART_MBP', 'HR', 'SpO2', 'ETCO2')
    
    Returns:
        Tuple of (is_valid, quality_score, issues)
    """
    issues = []
    
    # Check minimum duration
    min_samples = (MIN_DURATION_MINUTES * 60) / SAMPLING_INTERVAL
    if len(data) < min_samples:
        issues.append(f"Duration too short: {len(data)*SAMPLING_INTERVAL/60:.1f} min")
        return False, 0.0, issues
    
    # Calculate missing data percentage
    missing_percent = 100 * np.sum(np.isnan(data)) / len(data)
    if missing_percent > MAX_MISSING_PERCENT:
        issues.append(f"Too many missing values: {missing_percent:.1f}%")
        return False, missing_percent, issues
    
    # Check physiological range
    valid_data = data[~np.isnan(data)]
    if len(valid_data) == 0:
        issues.append("All values are NaN")
        return False, 0.0, issues
    
    min_valid, max_valid = PHYSIOLOGICAL_RANGES[vital_type]
    out_of_range = np.sum((valid_data < min_valid) | (valid_data > max_valid))
    out_of_range_percent = 100 * out_of_range / len(valid_data)
    
    if out_of_range_percent > MAX_OUT_OF_RANGE_PERCENT:
        issues.append(f"Too many out-of-range values: {out_of_range_percent:.1f}%")
        return False, 100 - out_of_range_percent, issues
    
    # Calculate quality score
    quality_score = 100 - missing_percent - out_of_range_percent
    
    return True, quality_score, issues


def download_case(caseid, case_info=None):
    """
    Download and validate CORE vital signs for a case
    Optional signals are attempted but not required
    
    Args:
        caseid: Case ID to download
        case_info: Optional dictionary with case metadata
    
    Returns:
        Tuple of (success, data_dict, metadata_dict)
    """
    data_dict = {}
    metadata_dict = {
        'caseid': caseid,
        'optype': case_info.get('optype', 'Unknown') if case_info else 'Unknown',
        'opname': case_info.get('opname', 'Unknown') if case_info else 'Unknown',
    }
    
    # === STEP 1: Load and validate CORE tracks (REQUIRED) ===
    min_length = float('inf')
    
    for vital_type, track_alternatives in CORE_TRACKS.items():
        success, track_name, data = try_load_track(caseid, track_alternatives)
        
        if not success:
            return False, None, {
                'caseid': caseid, 
                'error': f'Missing CORE signal: {vital_type}', 
                'status': 'failed'
            }
        
        # Validate data quality
        is_valid, quality_score, issues = validate_vital_sign(data, vital_type)
        
        if not is_valid:
            return False, None, {
                'caseid': caseid, 
                'error': f'CORE {vital_type}: {", ".join(issues)}', 
                'status': 'failed'
            }
        
        data_dict[vital_type] = data
        metadata_dict[f'{vital_type}_track'] = track_name
        metadata_dict[f'{vital_type}_quality'] = quality_score
        
        min_length = min(min_length, len(data))
    
    # === STEP 2: Try to load OPTIONAL tracks (best effort) ===
    optional_loaded = []
    
    for vital_type, track_alternatives in OPTIONAL_TRACKS.items():
        success, track_name, data = try_load_track(caseid, track_alternatives)
        
        if success:
            # Validate data quality
            is_valid, quality_score, issues = validate_vital_sign(data, vital_type)
            
            if is_valid:
                data_dict[vital_type] = data[:min_length]  # Trim to match core signals
                metadata_dict[f'{vital_type}_track'] = track_name
                metadata_dict[f'{vital_type}_quality'] = quality_score
                optional_loaded.append(vital_type)
            else:
                # Optional signal failed validation - that's OK
                metadata_dict[f'{vital_type}_status'] = f'Available but low quality: {", ".join(issues)}'
        else:
            # Optional signal not available - that's OK
            metadata_dict[f'{vital_type}_status'] = 'Not available'
    
    # Trim all core signals to same length
    for vital_type in CORE_TRACKS.keys():
        data_dict[vital_type] = data_dict[vital_type][:min_length]
    
    # Calculate overall metrics
    metadata_dict['duration_minutes'] = (min_length * SAMPLING_INTERVAL) / 60
    metadata_dict['num_samples'] = min_length
    metadata_dict['sampling_interval'] = SAMPLING_INTERVAL
    
    # Calculate core quality (only from required signals)
    core_qualities = [metadata_dict[f'{vt}_quality'] for vt in CORE_TRACKS.keys()]
    metadata_dict['core_quality'] = np.mean(core_qualities)
    
    # Track which optional signals were loaded
    metadata_dict['optional_signals_loaded'] = ', '.join(optional_loaded) if optional_loaded else 'None'
    metadata_dict['has_all_signals'] = len(optional_loaded) == len(OPTIONAL_TRACKS)
    
    return True, data_dict, metadata_dict


def save_case(caseid, data_dict, output_dir):
    """
    Save case data to CSV
    
    Args:
        caseid: Case ID
        data_dict: Dictionary of vital sign data
        output_dir: Output directory path
    
    Returns:
        Path to saved file
    """
    # Create DataFrame
    df = pd.DataFrame(data_dict)
    
    # Add time column (in seconds)
    df.insert(0, 'time_seconds', np.arange(len(df)) * SAMPLING_INTERVAL)
    
    # Save to CSV
    output_path = output_dir / f"case_{caseid:04d}.csv"
    df.to_csv(output_path, index=False)
    
    return output_path


# ============================================================================
# MAIN DOWNLOAD FUNCTION
# ============================================================================

def main():
    """Main download pipeline with two-tier approach"""
    
    print("="*80)
    print("VitalDB Data Downloader - Hypotension Prediction Project")
    print("V3 - TWO-TIER APPROACH (Core + Optional Signals)")
    print("="*80)
    print(f"\nTarget: {TARGET_CASES} cases with high-quality CORE vital signs")
    print(f"\nCORE Signals (REQUIRED):")
    for signal in CORE_TRACKS.keys():
        print(f"  ✓ {signal} - Essential for hypotension prediction")
    print(f"\nOPTIONAL Signals (Nice to have):")
    for signal in OPTIONAL_TRACKS.keys():
        print(f"  ○ {signal} - Will be included if available")
    print(f"\nSurgery types: Major resections (Hepatic, Colorectal, Pancreatic, etc.)")
    print(f"Minimum duration: {MIN_DURATION_MINUTES} minutes")
    print(f"Max missing data: {MAX_MISSING_PERCENT}%")
    print(f"Max out-of-range: {MAX_OUT_OF_RANGE_PERCENT}%")
    print("="*80)
    
    # Locate metadata file
    metadata_paths = [
        Path("Other Stuff/Hypotension Hypertension/Real-Time-Surgical-Vital-Forecasting-And-Anomaly-Detection-main/datasets/cases.csv"),
        Path("data/cases.csv"),
        Path("cases.csv"),
    ]
    
    metadata_path = None
    for path in metadata_paths:
        if path.exists():
            metadata_path = path
            break
    
    if metadata_path is None:
        print("\n✗ Error: Could not find cases.csv metadata file")
        return
    
    # Load and filter cases
    df_cases = load_case_metadata(metadata_path)
    df_target = filter_target_surgeries(df_cases)
    
    if len(df_target) == 0:
        print("\n✗ No target cases found!")
        return
    
    # PRE-FILTERING: Check for arterial line presence
    print("\n" + "="*80)
    print("PRE-FILTERING: Checking for arterial line presence")
    print("="*80)
    
    case_ids = sorted([cid for cid in df_target['caseid'].tolist() if cid <= 5000])
    cases_to_check = min(len(case_ids), TARGET_CASES * 3)
    
    valid_case_ids = []
    pbar_prefilter = tqdm(case_ids[:cases_to_check], desc="Checking arterial lines", unit="case")
    
    for caseid in pbar_prefilter:
        if quick_check_arterial_line(caseid):
            valid_case_ids.append(caseid)
            pbar_prefilter.set_postfix({'with_arterial': len(valid_case_ids)})
        
        if len(valid_case_ids) >= TARGET_CASES * 2:
            break
    
    pbar_prefilter.close()
    
    print(f"\n✓ Found {len(valid_case_ids)} cases with arterial lines")
    print(f"  (Checked {min(cases_to_check, len(case_ids))} total cases)")
    
    # Ensure output directories exist
    output_dir = config.DATA_DIR
    output_dir.mkdir(exist_ok=True)
    
    # Download cases
    print("\n" + "="*80)
    print(f"DOWNLOADING VALIDATED CASES")
    print("="*80)
    print(f"Target: {TARGET_CASES} cases")
    print(f"Candidates with arterial lines: {len(valid_case_ids)}")
    print("="*80 + "\n")
    
    successful_cases = []
    failed_cases = []
    metadata_records = []
    
    # Progress bar
    pbar = tqdm(valid_case_ids, desc="Downloading cases", unit="case")
    
    for caseid in pbar:
        # Stop if we've reached target
        if len(successful_cases) >= TARGET_CASES:
            pbar.set_description(f"✓ Target reached ({TARGET_CASES} cases)")
            break
        
        # Check if case already downloaded
        output_path = output_dir / f"case_{caseid:04d}.csv"
        if output_path.exists():
            pbar.set_description(f"Skipping case {caseid} (exists)")
            successful_cases.append(caseid)
            try:
                df_existing = pd.read_csv(output_path)
                case_info = df_target[df_target['caseid'] == caseid].iloc[0].to_dict()
                metadata_dict = {
                    'caseid': caseid,
                    'optype': case_info.get('optype', 'Unknown'),
                    'opname': case_info.get('opname', 'Unknown'),
                    'duration_minutes': df_existing['time_seconds'].max() / 60 if 'time_seconds' in df_existing.columns else 0,
                    'num_samples': len(df_existing),
                    'status': 'success',
                    'file_path': str(output_path),
                    'note': 'Previously downloaded'
                }
                metadata_records.append(metadata_dict)
            except:
                pass
            continue
        
        pbar.set_description(f"Processing case {caseid}")
        
        # Get case info
        case_info = df_target[df_target['caseid'] == caseid].iloc[0].to_dict()
        
        # Download and validate
        try:
            success, data_dict, metadata_dict = download_case(caseid, case_info)
        except Exception as e:
            error_msg = str(e)[:100]
            metadata_dict = {
                'caseid': caseid, 
                'status': 'failed', 
                'error': f'Exception: {error_msg}'
            }
            metadata_records.append(metadata_dict)
            failed_cases.append(caseid)
            continue
        
        if success:
            # Save to file
            output_path = save_case(caseid, data_dict, output_dir)
            
            metadata_dict['file_path'] = str(output_path)
            metadata_dict['status'] = 'success'
            metadata_records.append(metadata_dict)
            successful_cases.append(caseid)
            
            # Show which signals were loaded
            has_all = '✓' if metadata_dict.get('has_all_signals', False) else '○'
            
            pbar.set_postfix({
                'success': len(successful_cases),
                'failed': len(failed_cases),
                'quality': f"{metadata_dict['core_quality']:.1f}%",
                'complete': has_all
            })
        else:
            metadata_records.append(metadata_dict)
            failed_cases.append(caseid)
    
    pbar.close()
    
    # Save metadata
    print("\nSaving metadata...")
    df_metadata = pd.DataFrame(metadata_records)
    metadata_file = config.PROJECT_ROOT / 'data_download_metadata.csv'
    df_metadata.to_csv(metadata_file, index=False)
    print(f"✓ Metadata saved to: {metadata_file}")
    
    # Save failed cases log
    if len(failed_cases) > 0:
        failed_file = config.PROJECT_ROOT / 'failed_cases_log.csv'
        df_failed = df_metadata[df_metadata['status'] == 'failed']
        df_failed.to_csv(failed_file, index=False)
        print(f"✓ Failed cases log saved to: {failed_file}")
    
    # SUMMARY
    print("\n" + "="*80)
    print("DOWNLOAD SUMMARY")
    print("="*80)
    print(f"✓ Successfully downloaded: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_metadata[df_metadata['status'] == 'success']
        
        print(f"\nQuality Metrics:")
        print(f"  Core signal quality: {df_success['core_quality'].mean():.1f}%")
        print(f"  Mean duration: {df_success['duration_minutes'].mean():.1f} minutes")
        print(f"  Total data hours: {df_success['duration_minutes'].sum()/60:.1f} hours")
        
        # Count cases with optional signals
        if 'has_all_signals' in df_success.columns:
            complete_cases = df_success['has_all_signals'].sum()
            print(f"\n  Cases with ALL signals (core + optional): {complete_cases}")
            print(f"  Cases with CORE signals only: {len(df_success) - complete_cases}")
        
        print(f"\n  Surgery type distribution:")
        for optype, count in df_success['optype'].value_counts().head(10).items():
            print(f"    • {optype}: {count}")
    
    if len(failed_cases) > 0:
        print(f"\nCommon failure reasons:")
        df_failed = df_metadata[df_metadata['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  • {error}: {count}")
    
    print("="*80)
    
    if len(successful_cases) >= TARGET_CASES:
        print(f"\n🎉 SUCCESS! Downloaded {len(successful_cases)} cases")
        print(f"\nYour dataset is READY for hypotension prediction!")
        print(f"Core signals (ART_MBP, HR, ETCO2) are clinically sufficient.")
    else:
        print(f"\n⚠ Downloaded {len(successful_cases)} of {TARGET_CASES} target cases")
    
    print(f"\nNext steps:")
    print(f"  1. Review data_download_metadata.csv")
    print(f"  2. Check which cases have optional SpO2 (bonus data)")
    print(f"  3. Begin preprocessing and feature engineering")
    print(f"  4. Label hypotensive episodes (MAP < 65 mmHg)")
    print(f"  5. Train prediction model!")
    print("="*80)


if __name__ == "__main__":
    main()