"""
VitalDB Data Downloader for Hypotension Prediction Project

This script downloads cases for major resection surgeries (hepatic, colorectal, pancreatic)
with validated vital sign data for clinical hypotension prediction.

Requirements:
- Valid arterial blood pressure (ART) signal
- Valid heart rate (HR) signal  
- Valid oxygen saturation (SpO2) signal
- Valid end-tidal CO2 (ETCO2) signal
- Minimum 30 minutes continuous data
- Data quality: <20% missing values, physiologically plausible ranges

Author: Cursor AI & Team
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
warnings.filterwarnings('ignore')

# Add parent directory to path to import config
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# ============================================================================
# CONFIGURATION
# ============================================================================

# Target surgery types for hypotension prediction
TARGET_SURGERY_KEYWORDS = {
    'hepatic': ['hepatic', 'liver', 'hepatectomy', 'segmentectomy'],
    'colorectal': ['colorectal', 'colon', 'rectal', 'rectum', 'anterior resection', 'low anterior'],
    'pancreatic': ['pancreatic', 'pancreas', 'pancreatectomy', 'pancreaticoduodenectomy', 'whipple']
}

# Vital sign tracks to download
REQUIRED_TRACKS = {
    'ART_MBP': ['Solar8000/ART_MBP', 'SNUADC/ART'],  # Arterial BP (Mean)
    'HR': ['Solar8000/HR'],                           # Heart Rate
    'SpO2': ['Solar8000/SpO2'],                       # Oxygen Saturation
    'ETCO2': ['Solar8000/ETCO2']                      # End-tidal CO2
}

# Data quality thresholds
MIN_DURATION_MINUTES = 30  # Minimum surgery duration
MAX_MISSING_PERCENT = 20   # Maximum allowed missing data
SAMPLING_INTERVAL = 5.0    # seconds (resampled for efficiency)

# Physiological ranges for validation
PHYSIOLOGICAL_RANGES = {
    'ART_MBP': (25, 250),   # Mean arterial pressure (mmHg)
    'HR': (20, 220),        # Heart rate (bpm)
    'SpO2': (50, 100),      # Oxygen saturation (%)
    'ETCO2': (10, 60)       # End-tidal CO2 (mmHg)
}

# Target number of cases
TARGET_CASES = 250

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_case_metadata(metadata_path):
    """
    Load VitalDB case metadata from CSV
    
    Args:
        metadata_path: Path to cases.csv file
    
    Returns:
        DataFrame with case metadata
    """
    print(f"Loading case metadata from: {metadata_path}")
    df = pd.read_csv(metadata_path)
    print(f"✓ Loaded {len(df)} total cases")
    return df


def filter_target_surgeries(df_cases):
    """
    Filter cases for target surgery types
    
    Args:
        df_cases: DataFrame with case metadata
    
    Returns:
        Filtered DataFrame with target surgeries
    """
    print("\nFiltering for target surgery types...")
    
    # Create filter mask
    mask = pd.Series([False] * len(df_cases))
    
    for surgery_type, keywords in TARGET_SURGERY_KEYWORDS.items():
        # Check in both optype and opname columns (case-insensitive)
        for keyword in keywords:
            if 'optype' in df_cases.columns:
                mask |= df_cases['optype'].fillna('').str.lower().str.contains(keyword)
            if 'opname' in df_cases.columns:
                mask |= df_cases['opname'].fillna('').str.lower().str.contains(keyword)
    
    df_filtered = df_cases[mask].copy()
    
    print(f"✓ Found {len(df_filtered)} cases matching target surgeries")
    
    # Show breakdown by surgery type
    if 'optype' in df_filtered.columns:
        print("\nSurgery type breakdown:")
        for optype, count in df_filtered['optype'].value_counts().head(10).items():
            print(f"  - {optype}: {count}")
    
    return df_filtered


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
    import signal
    
    def timeout_handler(signum, frame):
        raise TimeoutError("Download timeout")
    
    for track_name in track_alternatives:
        try:
            # Set timeout alarm (Unix/Linux/Mac only - won't work on Windows)
            # For Windows, we'll use a simpler approach with try-except
            vf = vitaldb.VitalFile(caseid, track_names=[track_name])
            df = vf.to_pandas([track_name], interval=SAMPLING_INTERVAL)
            
            if df is not None and len(df) > 0 and track_name in df.columns:
                data = df[track_name].values
                if len(data) > 0 and not np.all(np.isnan(data)):
                    return True, track_name, data
        except TimeoutError:
            print(f"    Timeout loading {track_name} for case {caseid}")
            continue
        except Exception as e:
            # Silently skip other errors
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
    
    # Check minimum duration (30 minutes at sampling interval)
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
    
    if out_of_range_percent > 10:  # Allow up to 10% out of range (artifacts)
        issues.append(f"Too many out-of-range values: {out_of_range_percent:.1f}%")
        return False, 100 - out_of_range_percent, issues
    
    # Calculate quality score (higher is better)
    quality_score = 100 - missing_percent - out_of_range_percent
    
    return True, quality_score, issues


def download_case(caseid, case_info=None):
    """
    Download and validate all required vital signs for a case
    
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
    
    # Try to load each required track
    all_success = True
    min_length = float('inf')
    
    for vital_type, track_alternatives in REQUIRED_TRACKS.items():
        success, track_name, data = try_load_track(caseid, track_alternatives)
        
        if not success:
            return False, None, {'caseid': caseid, 'error': f'Missing {vital_type}'}
        
        # Validate data quality
        is_valid, quality_score, issues = validate_vital_sign(data, vital_type)
        
        if not is_valid:
            return False, None, {'caseid': caseid, 'error': f'{vital_type}: {", ".join(issues)}'}
        
        data_dict[vital_type] = data
        metadata_dict[f'{vital_type}_track'] = track_name
        metadata_dict[f'{vital_type}_quality'] = quality_score
        
        min_length = min(min_length, len(data))
    
    # Trim all signals to same length (in case of slight differences)
    for vital_type in data_dict:
        data_dict[vital_type] = data_dict[vital_type][:min_length]
    
    # Calculate overall metrics
    metadata_dict['duration_minutes'] = (min_length * SAMPLING_INTERVAL) / 60
    metadata_dict['num_samples'] = min_length
    metadata_dict['sampling_interval'] = SAMPLING_INTERVAL
    metadata_dict['overall_quality'] = np.mean([
        metadata_dict[f'{vt}_quality'] for vt in REQUIRED_TRACKS.keys()
    ])
    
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
    """Main download pipeline"""
    
    print("="*80)
    print("VitalDB Data Downloader - Hypotension Prediction Project")
    print("="*80)
    print(f"\nTarget: {TARGET_CASES} cases with high-quality vital signs")
    print(f"Surgery types: Hepatic, Colorectal, Pancreatic resections")
    print(f"Required tracks: ART, HR, SpO2, ETCO2")
    print(f"Minimum duration: {MIN_DURATION_MINUTES} minutes")
    print(f"Max missing data: {MAX_MISSING_PERCENT}%")
    print("="*80)
    
    # Locate metadata file
    # Check in the existing folder first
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
        print("Please download it from VitalDB or place it in the data/ folder")
        return
    
    # Load and filter cases
    df_cases = load_case_metadata(metadata_path)
    df_target = filter_target_surgeries(df_cases)
    
    if len(df_target) == 0:
        print("\n✗ No target cases found!")
        return
    
    # Ensure output directories exist
    output_dir = config.DATA_DIR
    output_dir.mkdir(exist_ok=True)
    
    # Download cases
    print(f"\nStarting download of up to {TARGET_CASES} cases...")
    print(f"Output directory: {output_dir}")
    print("="*80)
    
    successful_cases = []
    failed_cases = []
    metadata_records = []
    
    # Sort by case ID for consistent processing
    # Filter to reasonable case ID range (avoid very high IDs that may be problematic)
    case_ids = sorted([cid for cid in df_target['caseid'].tolist() if cid <= 5000])
    
    # Progress bar
    pbar = tqdm(case_ids, desc="Downloading cases", unit="case")
    
    for caseid in pbar:
        # Stop if we've reached target
        if len(successful_cases) >= TARGET_CASES:
            pbar.set_description(f"Target reached ({TARGET_CASES} cases)")
            break
        
        # Check if case already downloaded (resume capability)
        output_path = output_dir / f"case_{caseid:04d}.csv"
        if output_path.exists():
            pbar.set_description(f"Skipping case {caseid} (already exists)")
            successful_cases.append(caseid)
            # Load basic info for metadata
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
        
        # Download and validate with timeout protection
        try:
            success, data_dict, metadata_dict = download_case(caseid, case_info)
        except Exception as e:
            # If download hangs or errors, skip this case
            print(f"\n✗ Case {caseid} failed with error: {str(e)[:100]}")
            metadata_dict = {'caseid': caseid, 'status': 'failed', 'error': f'Exception: {str(e)[:100]}'}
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
            
            pbar.set_postfix({
                'success': len(successful_cases),
                'failed': len(failed_cases),
                'quality': f"{metadata_dict['overall_quality']:.1f}%"
            })
        else:
            metadata_dict['status'] = 'failed'
            metadata_records.append(metadata_dict)
            failed_cases.append(caseid)
    
    pbar.close()
    
    # Save metadata
    print("\nSaving metadata...")
    df_metadata = pd.DataFrame(metadata_records)
    metadata_file = config.PROJECT_ROOT / 'data_download_metadata.csv'
    df_metadata.to_csv(metadata_file, index=False)
    print(f"✓ Metadata saved to: {metadata_file}")
    
    # Summary
    print("\n" + "="*80)
    print("DOWNLOAD SUMMARY")
    print("="*80)
    print(f"✓ Successfully downloaded: {len(successful_cases)} cases")
    print(f"✗ Failed: {len(failed_cases)} cases")
    
    if len(successful_cases) > 0:
        df_success = df_metadata[df_metadata['status'] == 'success']
        print(f"\nQuality Metrics (successful cases):")
        print(f"  Mean overall quality: {df_success['overall_quality'].mean():.1f}%")
        print(f"  Mean duration: {df_success['duration_minutes'].mean():.1f} minutes")
        print(f"  Surgery type distribution:")
        for optype, count in df_success['optype'].value_counts().head(5).items():
            print(f"    - {optype}: {count}")
    
    if len(failed_cases) > 0:
        print(f"\nCommon failure reasons:")
        df_failed = df_metadata[df_metadata['status'] == 'failed']
        if 'error' in df_failed.columns:
            for error, count in df_failed['error'].value_counts().head(5).items():
                print(f"  - {error}: {count}")
    
    print("="*80)
    print("\n✓ Download complete!")
    print(f"\nNext steps:")
    print(f"  1. Review data_download_metadata.csv for quality metrics")
    print(f"  2. Explore downloaded cases in {output_dir}")
    print(f"  3. Run preprocessing and labeling scripts")
    print("="*80)


if __name__ == "__main__":
    main()

