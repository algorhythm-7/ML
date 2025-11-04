# labeling_summary_fix.py
"""
QUICK FIX FOR LABELING SUMMARY - RUN THIS TO GET PROPER STATISTICS
"""

import pandas as pd
import numpy as np
from pathlib import Path

def main():
    print("🔧 FIXING LABELING SUMMARY STATISTICS")
    print("="*60)
    
    # Load the saved statistics
    stats_path = Path("labeling_absolute_statistics.csv")
    if not stats_path.exists():
        print("❌ Statistics file not found!")
        return
    
    df_stats = pd.read_csv(stats_path)
    
    # Filter successful cases
    df_success = df_stats[df_stats['status'] == 'success']
    
    if len(df_success) == 0:
        print("❌ No successful cases found in statistics")
        return
    
    # Calculate summary statistics
    total_time_points = df_success['num_time_points'].sum()
    total_positive = df_success['num_positive'].sum()
    overall_positive_rate = 100 * total_positive / total_time_points if total_time_points > 0 else 0
    
    print("📊 CORRECTED LABELING SUMMARY")
    print("="*60)
    print(f"✅ Successfully labeled: {len(df_success)} cases")
    print(f"📈 Class Distribution:")
    print(f"  Total time points: {total_time_points:,}")
    print(f"  Positive (pre-hypotensive): {total_positive:,} ({overall_positive_rate:.2f}%)")
    print(f"  Negative (stable): {total_time_points - total_positive:,} ({100-overall_positive_rate:.2f}%)")
    
    print(f"\n📊 Per-Case Statistics:")
    print(f"  Mean time points per case: {df_success['num_time_points'].mean():.0f}")
    print(f"  Mean positive rate: {df_success['positive_rate_percent'].mean():.2f}%")
    print(f"  Range: {df_success['positive_rate_percent'].min():.1f}% - {df_success['positive_rate_percent'].max():.1f}%")
    
    # Check if we have a reasonable class distribution
    print(f"\n🎯 Class Imbalance Assessment:")
    if overall_positive_rate < 5:
        print(f"  ⚠️  Severe imbalance ({overall_positive_rate:.2f}% positive)")
        print(f"  Recommendation: Use SMOTE or class weights")
    elif overall_positive_rate < 15:
        print(f"  ✅ Moderate imbalance ({overall_positive_rate:.2f}% positive)")
        print(f"  Recommendation: Use class weights in model training")
    else:
        print(f"  ✅ Good balance ({overall_positive_rate:.2f}% positive)")
        print(f"  Recommendation: Standard training approach")
    
    print("="*60)
    print("✅ Summary fixed! You can proceed to sequence generation.")

if __name__ == "__main__":
    main()