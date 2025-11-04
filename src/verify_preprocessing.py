"""
Preprocessing Verification Script

Quick script to verify preprocessing quality and visualize results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def verify_preprocessing():
    """Verify preprocessing results"""
    
    print("="*80)
    print("Preprocessing Verification")
    print("="*80)
    
    # Check if quality report exists
    quality_report_path = config.PROJECT_ROOT / 'preprocessing_quality_report.csv'
    
    if not quality_report_path.exists():
        print("\n✗ Quality report not found. Run preprocessing.py first!")
        return
    
    # Load quality report
    df_quality = pd.read_csv(quality_report_path)
    
    # Summary statistics
    successful = df_quality[df_quality['status'] == 'success']
    failed = df_quality[df_quality['status'] == 'failed']
    
    print(f"\n✓ Successfully processed: {len(successful)} cases")
    print(f"✗ Failed: {len(failed)} cases")
    print(f"  Success rate: {100 * len(successful) / len(df_quality):.1f}%")
    
    if len(successful) > 0:
        print(f"\nData Quality Metrics:")
        print(f"  Duration: {successful['final_duration_min'].mean():.1f} ± {successful['final_duration_min'].std():.1f} min")
        print(f"  Missing data: {successful['missing_overall_pct'].mean():.2f} ± {successful['missing_overall_pct'].std():.2f} %")
        
        print(f"\nBaseline Vital Signs (median ± IQR):")
        for vital, col in [('MAP', 'baseline_map'), ('HR', 'baseline_hr'), 
                          ('SpO2', 'baseline_spo2'), ('ETCO2', 'baseline_etco2')]:
            median = successful[col].median()
            q25 = successful[col].quantile(0.25)
            q75 = successful[col].quantile(0.75)
            print(f"  {vital:6s}: {median:6.1f} ({q25:.1f} - {q75:.1f})")
    
    # Load and visualize a sample case
    processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
    
    if len(processed_files) > 0:
        sample_file = processed_files[0]
        print(f"\nLoading sample case: {sample_file.name}")
        
        df = pd.read_csv(sample_file)
        
        print(f"  Shape: {df.shape}")
        print(f"  Duration: {df['time_seconds'].max() / 60:.1f} minutes")
        print(f"  Columns: {list(df.columns)}")
        
        # Check for NaN
        print(f"\n  Missing data per vital:")
        for col in ['ART_MBP', 'HR', 'SpO2', 'ETCO2']:
            if col in df.columns:
                missing_pct = 100 * df[col].isna().sum() / len(df)
                print(f"    {col:8s}: {missing_pct:5.2f}%")
        
        # Plot sample
        print(f"\nGenerating visualization...")
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        time_min = df['time_seconds'] / 60
        
        vitals = [
            ('ART_MBP', 'Normalized MAP', 'red'),
            ('HR', 'Normalized Heart Rate', 'blue'),
            ('SpO2', 'Normalized SpO2', 'green'),
            ('ETCO2', 'Normalized ETCO2', 'purple')
        ]
        
        for ax, (col, label, color) in zip(axes, vitals):
            if col in df.columns:
                ax.plot(time_min, df[col], color=color, linewidth=0.5, alpha=0.7)
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.3)
                ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                
                # Show ±20% bands (common threshold for concern)
                ax.axhline(y=0.2, color='orange', linestyle=':', linewidth=1, alpha=0.3)
                ax.axhline(y=-0.2, color='orange', linestyle=':', linewidth=1, alpha=0.3)
        
        axes[-1].set_xlabel('Time (minutes)')
        axes[0].set_title(f'Preprocessed Vital Signs - {sample_file.stem}', fontweight='bold')
        
        plt.tight_layout()
        
        output_path = config.RESULTS_DIR / 'preprocessing_sample_visualization.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to: {output_path}")
        
        plt.show()
    
    print("="*80)
    print("\n✓ Verification complete!")
    print("\nPreprocessed data is ready for labeling and feature engineering.")
    print("="*80)

if __name__ == "__main__":
    verify_preprocessing()

