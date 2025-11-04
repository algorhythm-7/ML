"""
Check Feature Names - Diagnostic
"""
import pandas as pd
from pathlib import Path
import sys

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def check_feature_names():
    """Check what moving average features actually exist"""
    
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    df = pd.read_csv(feature_path)
    
    print("ACTUAL MOVING AVERAGE FEATURES IN DATASET:")
    print("="*50)
    
    # Find all columns with 'ma' in the name
    ma_columns = [col for col in df.columns if 'ma' in col.lower()]
    
    for col in ma_columns:
        missing_pct = 100 * df[col].isna().sum() / len(df)
        print(f"{col}: {missing_pct:.1f}% missing")
    
    print(f"\nTotal moving average features: {len(ma_columns)}")
    print("Expected: ART_MBP_ma_10s, ART_MBP_ma_30s, HR_ma_10s, HR_ma_30s")
    
    # Check what vital sign prefixes exist
    print(f"\nVital sign prefixes found:")
    prefixes = set()
    for col in df.columns:
        if '_' in col:
            prefix = col.split('_')[0]
            if prefix in ['ART', 'HR', 'ETCO2', 'SpO2']:
                prefixes.add(prefix)
    print(f"  {prefixes}")

if __name__ == "__main__":
    check_feature_names()