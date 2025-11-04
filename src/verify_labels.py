"""
Label Verification Script

Verifies label quality and visualizes hypotension events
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

def verify_labels():
    """Verify labeling results and visualize"""
    
    print("="*80)
    print("Label Verification")
    print("="*80)
    
    # Check if statistics file exists
    stats_path = config.PROJECT_ROOT / 'labeling_statistics.csv'
    
    if not stats_path.exists():
        print("\n✗ Labeling statistics not found. Run labeling.py first!")
        return
    
    # Load statistics
    df_stats = pd.read_csv(stats_path)
    successful = df_stats[df_stats['status'] == 'success']
    
    if len(successful) == 0:
        print("\n✗ No successful cases found!")
        return
    
    # Summary
    print(f"\n✓ Labeled cases: {len(successful)}")
    
    total_points = successful['num_time_points'].sum()
    total_positive = successful['num_positive'].sum()
    positive_rate = 100 * total_positive / total_points
    
    print(f"\nOverall Class Distribution:")
    print(f"  Total time points: {total_points:,}")
    print(f"  Positive class: {total_positive:,} ({positive_rate:.2f}%)")
    print(f"  Negative class: {total_points - total_positive:,} ({100-positive_rate:.2f}%)")
    print(f"  Imbalance ratio: 1:{(total_points-total_positive)/total_positive:.1f}")
    
    # Load and visualize a sample case
    label_files = list(config.PROCESSED_DIR.glob("case_*_labels.csv"))
    
    if len(label_files) == 0:
        print("\n✗ No label files found!")
        return
    
    # Find a case with some positive labels
    sample_file = None
    for lf in label_files:
        df = pd.read_csv(lf)
        if df['label'].sum() > 10:  # Has at least 10 positive labels
            sample_file = lf
            break
    
    if sample_file is None:
        sample_file = label_files[0]  # Fallback to first file
    
    print(f"\nLoading sample case: {sample_file.name}")
    df_labels = pd.read_csv(sample_file)
    
    # Get corresponding raw data for visualization
    caseid = sample_file.stem.split('_')[1]
    raw_file = config.DATA_DIR / f"case_{caseid}.csv"
    
    if raw_file.exists():
        df_raw = pd.read_csv(raw_file)
        
        print(f"\nSample Case Statistics:")
        print(f"  Time points: {len(df_labels)}")
        print(f"  Positive: {df_labels['label'].sum()} ({100*df_labels['label'].mean():.2f}%)")
        print(f"  Negative: {(1-df_labels['label']).sum()} ({100*(1-df_labels['label'].mean()):.2f}%)")
        print(f"  Min future MAP: {df_labels['future_MAP_min'].min():.1f} mmHg")
        
        # Create visualization
        print(f"\nGenerating visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        time_min = df_raw['time_seconds'] / 60
        
        # Plot 1: MAP with hypotension threshold
        ax1 = axes[0]
        ax1.plot(time_min, df_raw['ART_MBP'], 'b-', linewidth=0.5, alpha=0.7, label='MAP')
        ax1.axhline(y=65, color='r', linestyle='--', linewidth=2, label='Hypotension Threshold (65 mmHg)')
        ax1.fill_between(time_min, 0, 65, alpha=0.2, color='red')
        ax1.set_ylabel('MAP (mmHg)', fontsize=12)
        ax1.set_title(f'Arterial Blood Pressure and Hypotension Labels - Case {caseid}', 
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(bottom=0, top=max(150, df_raw['ART_MBP'].max()+10))
        
        # Plot 2: Labels over time
        ax2 = axes[1]
        label_times = df_labels['time_seconds'] / 60
        colors = ['green' if l == 0 else 'red' for l in df_labels['label']]
        ax2.scatter(label_times, df_labels['label'], c=colors, s=5, alpha=0.6)
        ax2.set_ylabel('Prediction Label', fontsize=12)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['Stable (0)', 'Pre-Hypotensive (1)'])
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-0.1, 1.1)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', label='Stable (No hypotension in next 3 min)'),
            Patch(facecolor='red', label='Pre-Hypotensive (Hypotension coming)')
        ]
        ax2.legend(handles=legend_elements, loc='upper right')
        
        # Plot 3: Future minimum MAP
        ax3 = axes[2]
        future_map_colors = ['green' if m >= 65 else 'red' for m in df_labels['future_MAP_min']]
        ax3.scatter(label_times, df_labels['future_MAP_min'], c=future_map_colors, s=5, alpha=0.6)
        ax3.axhline(y=65, color='r', linestyle='--', linewidth=2, label='Threshold')
        ax3.set_ylabel('Future Min MAP (mmHg)', fontsize=12)
        ax3.set_xlabel('Time (minutes)', fontsize=12)
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(bottom=0)
        
        plt.tight_layout()
        
        output_path = config.RESULTS_DIR / 'labeling_sample_visualization.png'
        config.RESULTS_DIR.mkdir(exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to: {output_path}")
        
        plt.show()
        
        # Print some example labels
        print(f"\nExample Labels (first 20 positive cases):")
        positive_examples = df_labels[df_labels['label'] == 1].head(20)
        if len(positive_examples) > 0:
            print(f"{'Time (min)':<12} {'Label':<8} {'Future Min MAP':<15} {'Duration Below':<15}")
            print("-" * 60)
            for _, row in positive_examples.iterrows():
                time_min = row['time_seconds'] / 60
                print(f"{time_min:<12.1f} {row['label']:<8} {row['future_MAP_min']:<15.1f} {row['future_hypotension_duration']:<15.0f}s")
        else:
            print("  No positive labels in this case")
    
    print("="*80)
    print("\n✓ Verification complete!")
    print("\nLabels are ready for feature engineering and model training.")
    print("="*80)

if __name__ == "__main__":
    verify_labels()

