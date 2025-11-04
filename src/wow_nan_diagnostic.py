# nan_diagnostic.py
"""
COMPREHENSIVE NAN DIAGNOSIS FOR LSTM TRAINING
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys

def diagnose_nan_issues():
    print("🔍 COMPREHENSIVE NAN DIAGNOSIS")
    print("="*60)
    
    # Check sequence data
    seq_file = Path("lstm_sequences/lstm_sequences_gap_aware.pkl")
    if seq_file.exists():
        print("📊 Analyzing sequence file...")
        with open(seq_file, 'rb') as f:
            seq_data = pickle.load(f)
        
        X = seq_data.get('X')
        y = seq_data.get('y')
        
        print(f"Sequence data shape: {X.shape if X is not None else 'None'}")
        print(f"Labels shape: {y.shape if y is not None else 'None'}")
        
        if X is not None:
            print(f"X NaN count: {np.isnan(X).sum()}")
            print(f"X Inf count: {np.isinf(X).sum()}")
            print(f"X value range: [{np.nanmin(X):.4f}, {np.nanmax(X):.4f}]")
            
            # Check for extreme values
            extreme_mask = np.abs(X) > 1000
            print(f"Extreme values (>1000): {np.sum(extreme_mask)}")
        
        if y is not None:
            print(f"y NaN count: {np.isnan(y).sum()}")
            print(f"y value distribution: {np.unique(y, return_counts=True)}")
    
    # Check processed data
    processed_files = list(Path("processed").glob("*_processed.csv"))
    if processed_files:
        sample_file = processed_files[0]
        print(f"\n📈 Analyzing processed file: {sample_file.name}")
        df = pd.read_csv(sample_file)
        
        print("Columns and NaN counts:")
        for col in df.columns:
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                print(f"  {col}: {nan_count} NaN ({nan_count/len(df)*100:.1f}%)")
        
        # Check value ranges
        vital_cols = ['ART_MBP', 'HR', 'ETCO2']
        for col in vital_cols:
            if col in df.columns:
                values = df[col].dropna()
                if len(values) > 0:
                    print(f"  {col} range: [{values.min():.2f}, {values.max():.2f}]")
    
    # Check label files
    label_files = list(Path("processed").glob("*_labels.csv"))
    if label_files:
        sample_label = label_files[0]
        print(f"\n🏷️ Analyzing label file: {sample_label.name}")
        df_labels = pd.read_csv(sample_label)
        print(f"Label distribution: {df_labels['label'].value_counts().to_dict()}")
        
        if 'future_MAP_min' in df_labels.columns:
            map_vals = df_labels['future_MAP_min'].dropna()
            print(f"Future MAP range: [{map_vals.min():.1f}, {map_vals.max():.1f}]")

if __name__ == "__main__":
    diagnose_nan_issues()