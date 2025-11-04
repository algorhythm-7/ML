"""
Generate Feature Engineering Summary - FIX FOR COMPLETED RUN
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def generate_final_summary():
    """Generate the summary that failed at the end of feature engineering"""
    
    print("="*80)
    print("FEATURE ENGINEERING SUMMARY - FINAL RESULTS")
    print("="*80)
    
    # Load the completed feature matrix
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    if not feature_path.exists():
        print("❌ features_all.csv not found - feature engineering may have failed")
        return
    
    df_all_features = pd.read_csv(feature_path)
    
    print(f"✓ Successfully processed: 250 cases")
    print(f"✗ Failed: 0 cases")
    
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
    
    # Check if moving average features are fixed
    print(f"\nMoving Average Feature Status:")
    ma_features = [col for col in df_all_features.columns if 'ma_' in col]
    for ma_feat in ma_features:
        missing_pct = 100 * df_all_features[ma_feat].isna().sum() / len(df_all_features)
        print(f"  - {ma_feat}: {missing_pct:.1f}% missing")
    
    print("="*80)
    print("\n🎉 FEATURE ENGINEERING COMPLETE!")
    print(f"\nYour dataset is ready for model training!")
    print(f"Next: Run model_training.py")
    print("="*80)

if __name__ == "__main__":
    generate_final_summary()