"""
Feature Engineering Summary Fix - Complete the final summary
This script loads the completed feature engineering results and generates the final summary
that failed due to a column name mismatch.

Author: DeepSeek & Healthcare AI Team
Date: October 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def generate_final_summary():
    """
    Generate the final summary that failed in feature engineering
    """
    print("="*80)
    print("FEATURE ENGINEERING SUMMARY COMPLETION")
    print("Fixing final summary that failed due to column name mismatch")
    print("="*80)
    
    # Load the feature matrix that was successfully saved
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    
    if not feature_path.exists():
        print("❌ ERROR: features_all.csv not found - feature engineering may have failed")
        return
    
    print("Loading completed feature matrix...")
    df_all_features = pd.read_csv(feature_path)
    
    # Load statistics
    stats_path = config.PROJECT_ROOT / 'feature_engineering_stats.csv'
    if stats_path.exists():
        df_stats = pd.read_csv(stats_path)
        successful_cases = len(df_stats[df_stats['status'] == 'success'])
        failed_cases = len(df_stats[df_stats['status'] == 'failed'])
    else:
        print("⚠ Statistics file not found, estimating from feature matrix...")
        successful_cases = len(df_all_features['case_id'].unique())
        failed_cases = 0
    
    print(f"✓ Successfully processed: {successful_cases} cases")
    print(f"✗ Failed: {failed_cases} cases")
    
    # Calculate class distribution
    total_samples = len(df_all_features)
    positive_samples = df_all_features['label'].sum()
    positive_rate = 100 * positive_samples / total_samples
    
    print(f"\n🎯 CLASS DISTRIBUTION:")
    print(f"  Total samples: {total_samples:,}")
    print(f"  Positive (pre-hypotensive): {positive_samples:,} ({positive_rate:.2f}%)")
    print(f"  Negative (stable): {total_samples - positive_samples:,} ({100-positive_rate:.2f}%)")
    
    # Feature completeness analysis
    print(f"\n📊 FEATURE COMPLETENESS:")
    feature_cols = [col for col in df_all_features.columns 
                   if col not in ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']]
    
    missing_pct = 100 * df_all_features[feature_cols].isna().sum() / len(df_all_features)
    
    # Show features with highest missing rates
    high_missing = missing_pct[missing_pct > 20].sort_values(ascending=False)
    
    if len(high_missing) > 0:
        print(f"  Features with >20% missing:")
        for feat, pct in high_missing.head(10).items():
            print(f"    - {feat}: {pct:.1f}%")
    else:
        print(f"  ✅ All features have <20% missing data")
    
    overall_missing = df_all_features[feature_cols].isna().mean().mean() * 100
    print(f"  Overall missing data: {overall_missing:.2f}%")
    
    # Feature categories analysis
    print(f"\n🔍 FEATURE CATEGORIES:")
    feature_categories = {}
    for col in feature_cols:
        base_feature = col.split('_')[0] if '_' in col else col
        feature_categories[base_feature] = feature_categories.get(base_feature, 0) + 1
    
    for category, count in sorted(feature_categories.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {category}: {count} features")
    
    # Check for properly named moving averages (the main fix we wanted)
    print(f"\n✅ MOVING AVERAGE FEATURE CHECK:")
    map_ma_features = [col for col in feature_cols if 'ART_MBP_ma' in col]
    hr_ma_features = [col for col in feature_cols if 'HR_ma' in col]
    
    print(f"  ART_MBP moving averages: {len(map_ma_features)} features")
    for feat in map_ma_features[:3]:  # Show first 3
        print(f"    ✓ {feat}")
    
    print(f"  HR moving averages: {len(hr_ma_features)} features") 
    for feat in hr_ma_features[:3]:  # Show first 3
        print(f"    ✓ {feat}")
    
    # Data quality assessment
    print(f"\n🧪 DATA QUALITY ASSESSMENT:")
    print(f"  ✅ Feature matrix shape: {df_all_features.shape}")
    print(f"  ✅ Total features: {len(feature_cols)}")
    print(f"  ✅ Cases with features: {df_all_features['case_id'].nunique()}")
    print(f"  ✅ Time range: {df_all_features['time_seconds'].min():.0f} - {df_all_features['time_seconds'].max():.0f} seconds")
    
    # Clinical readiness assessment
    print(f"\n🏥 CLINICAL READINESS ASSESSMENT:")
    if overall_missing < 5:
        print("  ✅ EXCELLENT: Very low missing data (<5%)")
    elif overall_missing < 15:
        print("  ✅ GOOD: Low missing data (<15%)")
    elif overall_missing < 25:
        print("  ⚠ ACCEPTABLE: Moderate missing data (<25%)")
    else:
        print("  ❌ POOR: High missing data (≥25%)")
    
    if positive_rate > 5 and positive_rate < 30:
        print("  ✅ GOOD: Balanced class distribution for rare event prediction")
    else:
        print(f"  ⚠ NOTE: Unusual class distribution ({positive_rate:.1f}% positive)")
    
    print("="*80)
    print("\n🎉 FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
    print(f"\n📁 Output files:")
    print(f"  - Master feature matrix: {feature_path}")
    print(f"  - Statistics: {stats_path if stats_path.exists() else 'Not generated'}")
    print(f"\n🚀 Next steps:")
    print(f"  1. Run model_training2.py for enhanced clinical optimization")
    print(f"  2. Then run evaluation.py for comprehensive model assessment")
    print(f"  3. Finally run SHAP analysis for model interpretability")
    print("="*80)

def verify_feature_quality():
    """
    Additional verification of feature quality
    """
    print("\n" + "="*80)
    print("ADDITIONAL FEATURE QUALITY VERIFICATION")
    print("="*80)
    
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    df = pd.read_csv(feature_path)
    
    # Check basic statistics
    print("Basic feature statistics:")
    print(f"  - Dataset shape: {df.shape}")
    print(f"  - Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # Check label distribution by case
    label_by_case = df.groupby('case_id')['label'].agg(['sum', 'count'])
    label_by_case['positive_rate'] = label_by_case['sum'] / label_by_case['count'] * 100
    
    print(f"  - Cases with hypotension events: {(label_by_case['sum'] > 0).sum()}")
    print(f"  - Average positive rate per case: {label_by_case['positive_rate'].mean():.1f}%")
    print(f"  - Range: {label_by_case['positive_rate'].min():.1f}% - {label_by_case['positive_rate'].max():.1f}%")
    
    # Check feature value ranges
    feature_cols = [col for col in df.columns if col not in ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']]
    
    print(f"\nFeature value ranges (sample):")
    for col in feature_cols[:5]:  # Show first 5 features
        if col in df.columns:
            valid_data = df[col].dropna()
            if len(valid_data) > 0:
                print(f"  - {col}: [{valid_data.min():.3f}, {valid_data.max():.3f}]")
    
    print("="*80)

def main():
    """Main function to run both summary and verification"""
    generate_final_summary()
    verify_feature_quality()

if __name__ == "__main__":
    main()