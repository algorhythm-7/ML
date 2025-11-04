# pattern_learning_diagnostic.py
"""
DIAGNOSTIC: IS LSTM LEARNING PATTERNS OR JUST THRESHOLDS?

Analyzes if the model is using temporal patterns vs just current MAP values
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import pickle

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def diagnose_pattern_learning():
    print("🔍 DIAGNOSTIC: IS LSTM LEARNING PATTERNS OR JUST THRESHOLDS?")
    print("="*80)
    
    # Load sequences and model
    lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
    sequence_file = lstm_seq_dir / 'lstm_sequences_clinical_absolute.pkl'
    
    with open(sequence_file, 'rb') as f:
        seq_data = pickle.load(f)
    
    X = seq_data['X']
    y = seq_data['y']
    feature_columns = seq_data['feature_columns']
    
    print(f"📊 Dataset: {X.shape[0]:,} sequences")
    print(f"📈 Features: {feature_columns}")
    
    # ANALYSIS 1: Correlation between recent MAP and labels
    map_absolute_idx = feature_columns.index('ART_MBP_absolute')
    
    # Get the most recent MAP value from each sequence
    recent_map = X[:, -1, map_absolute_idx]  # Last time step
    recent_map_5 = X[:, -5, map_absolute_idx]  # 25 seconds ago
    recent_map_10 = X[:, -10, map_absolute_idx]  # 50 seconds ago
    
    print(f"\n📈 CORRELATION ANALYSIS:")
    print(f"   Recent MAP (t-1) vs Label: {np.corrcoef(recent_map, y)[0,1]:.3f}")
    print(f"   MAP (t-5) vs Label: {np.corrcoef(recent_map_5, y)[0,1]:.3f}")
    print(f"   MAP (t-10) vs Label: {np.corrcoef(recent_map_10, y)[0,1]:.3f}")
    
    # ANALYSIS 2: MAP distribution by label
    print(f"\n📊 MAP DISTRIBUTION BY LABEL:")
    map_positive = recent_map[y == 1]
    map_negative = recent_map[y == 0]
    
    print(f"   Positive labels - MAP: {np.mean(map_positive):.1f} ± {np.std(map_positive):.1f}")
    print(f"   Negative labels - MAP: {np.mean(map_negative):.1f} ± {np.std(map_negative):.1f}")
    
    # ANALYSIS 3: Threshold analysis
    thresholds = np.arange(50, 85, 5)
    print(f"\n🎯 SIMPLE THRESHOLD PERFORMANCE:")
    
    for threshold in thresholds:
        # Simple rule: if recent MAP < threshold, predict hypotension
        simple_predictions = (recent_map < threshold).astype(int)
        recall = np.mean(simple_predictions[y == 1])  # True positive rate
        precision = np.sum((simple_predictions == 1) & (y == 1)) / np.sum(simple_predictions == 1)
        
        print(f"   MAP < {threshold}: Recall={recall:.3f}, Precision={precision:.3f}")
    
    # ANALYSIS 4: Temporal pattern analysis
    print(f"\n🕒 TEMPORAL PATTERN ANALYSIS:")
    
    # Calculate MAP trends in sequences
    map_trends = []
    for i in range(len(X)):
        map_sequence = X[i, :, map_absolute_idx]
        if len(map_sequence) >= 10:
            # Slope of last 10 time steps (50 seconds)
            recent_slope = np.polyfit(range(10), map_sequence[-10:], 1)[0]
            map_trends.append(recent_slope)
        else:
            map_trends.append(0)
    
    map_trends = np.array(map_trends)
    
    # Check if downward trends correlate with positive labels
    downward_trend_corr = np.corrcoef(map_trends, y)[0,1]
    print(f"   MAP downward trend vs Label: {downward_trend_corr:.3f}")
    
    # ANALYSIS 5: Plot distributions
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist([map_positive, map_negative], bins=50, alpha=0.7, label=['Positive', 'Negative'])
    plt.xlabel('Most Recent MAP (mmHg)')
    plt.ylabel('Frequency')
    plt.title('MAP Distribution by Label')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    # MAP values over last 5 time steps for positive vs negative sequences
    positive_sequences = X[y == 1][:1000]  # Sample for visualization
    negative_sequences = X[y == 0][:1000]
    
    positive_map_trajectory = np.mean(positive_sequences[:, :, map_absolute_idx], axis=0)
    negative_map_trajectory = np.mean(negative_sequences[:, :, map_absolute_idx], axis=0)
    
    plt.plot(positive_map_trajectory, label='Positive', alpha=0.7)
    plt.plot(negative_map_trajectory, label='Negative', alpha=0.7)
    plt.xlabel('Time Steps Back')
    plt.ylabel('MAP (mmHg)')
    plt.title('Average MAP Trajectory')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    # Trend analysis
    positive_trends = map_trends[y == 1]
    negative_trends = map_trends[y == 0]
    
    plt.hist([positive_trends, negative_trends], bins=50, alpha=0.7, label=['Positive', 'Negative'])
    plt.xlabel('MAP Trend (slope)')
    plt.ylabel('Frequency')
    plt.title('MAP Trends by Label')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('pattern_learning_diagnostic.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n💡 DIAGNOSTIC INSIGHTS:")
    
    # Interpretation
    recent_corr = np.corrcoef(recent_map, y)[0,1]
    if recent_corr > 0.5:
        print("   ⚠️  STRONG LEAKAGE DETECTED: Model is likely using current MAP values")
        print("   🔧 SOLUTION: Add temporal gap between sequence end and prediction")
    elif recent_corr > 0.3:
        print("   ⚠️  MODERATE LEAKAGE: Some reliance on current values")
        print("   🔧 SOLUTION: Consider adding smaller temporal gap")
    else:
        print("   ✅ MINIMAL LEAKAGE: Model appears to be learning patterns")
    
    if downward_trend_corr < -0.1:
        print("   ✅ PATTERN LEARNING: Model may be using downward trends")
    else:
        print("   ⚠️  NO TREND LEARNING: Model not capturing MAP trajectories")
    
    print(f"\n📊 Diagnostic plot saved: pattern_learning_diagnostic.png")
    print("="*80)

if __name__ == "__main__":
    diagnose_pattern_learning()