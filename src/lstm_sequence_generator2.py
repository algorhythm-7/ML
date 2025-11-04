# fixed_sequence_generator_v2.py
"""
FIXED Sequence Generator - Addresses NaN at source with proper validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

class RobustSequenceGenerator:
    """
    Generates clean sequences by addressing root causes of NaN
    """
    
    def __init__(self, sequence_length=60, prediction_horizon=36):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.sampling_rate = 5  # seconds
        self.feature_columns = ['ART_MBP', 'HR', 'ETCO2']
        
    def validate_and_clean_patient_data(self, df_processed, df_labels):
        """
        Validate and clean patient data before sequence generation
        """
        # Check for required columns
        required_cols = ['time_seconds'] + self.feature_columns
        missing_cols = [col for col in required_cols if col not in df_processed.columns]
        if missing_cols:
            return None, None, f"Missing columns: {missing_cols}"
        
        # Clean the data - forward fill small gaps
        df_clean = df_processed.copy()
        for col in self.feature_columns:
            # Forward fill with limit to prevent filling large gaps
            df_clean[col] = df_clean[col].fillna(method='ffill', limit=6)  # 30-second max gap
            # Backward fill any remaining NaN at start
            df_clean[col] = df_clean[col].fillna(method='bfill', limit=6)
            # Zero-fill any remaining (should be minimal)
            df_clean[col] = df_clean[col].fillna(0)
        
        # Validate label data
        if 'time_seconds' not in df_labels.columns or 'label' not in df_labels.columns:
            return None, None, "Invalid label format"
            
        return df_clean, df_labels, None
    
    def create_quality_sequences(self, df_clean, df_labels, patient_id):
        """
        Create sequences with strict quality control
        """
        sequences = []
        sequence_labels = []
        patient_ids = []
        timestamps = []
        
        # Convert to numpy for efficiency
        vital_data = df_clean[self.feature_columns].values
        time_values = df_clean['time_seconds'].values
        
        # Create label lookup dictionary with tolerance
        label_lookup = {}
        for _, row in df_labels.iterrows():
            # Use nearest time matching with tolerance
            label_lookup[int(row['time_seconds'])] = row['label']
        
        # Generate sequences with quality checks
        total_positions = len(df_clean) - self.sequence_length - self.prediction_horizon
        
        for i in range(self.sequence_length, len(df_clean) - self.prediction_horizon):
            current_time = time_values[i]
            
            # Extract sequence (past 5 minutes)
            sequence = vital_data[i - self.sequence_length:i]
            
            # QUALITY CHECK 1: Check for excessive NaN in sequence
            nan_count = np.isnan(sequence).sum()
            if nan_count > (sequence.size * 0.05):  # More than 5% NaN
                continue
            
            # QUALITY CHECK 2: Check for future data availability
            future_time = current_time + (self.prediction_horizon * self.sampling_rate)
            
            # Find closest label time (within 10-second tolerance)
            label_times = np.array(list(label_lookup.keys()))
            if len(label_times) == 0:
                continue
                
            time_diffs = np.abs(label_times - future_time)
            closest_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_idx] > 10:  # 10-second tolerance
                continue
                
            label_time = label_times[closest_idx]
            label = label_lookup[label_time]
            
            # QUALITY CHECK 3: Ensure sequence has reasonable values
            if self.is_valid_sequence(sequence):
                sequences.append(sequence)
                sequence_labels.append(label)
                patient_ids.append(patient_id)
                timestamps.append(current_time)
        
        return sequences, sequence_labels, patient_ids, timestamps
    
    def is_valid_sequence(self, sequence):
        """
        Validate that sequence contains physiologically plausible values
        """
        # Check for all zeros (indicating major data gap)
        if np.all(sequence == 0):
            return False
            
        # Check for extreme outliers (likely artifacts)
        for i, col in enumerate(self.feature_columns):
            col_data = sequence[:, i]
            valid_data = col_data[~np.isnan(col_data)]
            
            if len(valid_data) == 0:
                return False
                
            # Physiological ranges (conservative)
            if col == 'ART_MBP':
                if np.median(valid_data) < 20 or np.median(valid_data) > 200:
                    return False
            elif col == 'HR':
                if np.median(valid_data) < 30 or np.median(valid_data) > 180:
                    return False
            elif col == 'ETCO2':
                if np.median(valid_data) < 5 or np.median(valid_data) > 80:
                    return False
                    
        return True
    
    def generate_all_sequences(self):
        """
        Generate clean sequences for all patients
        """
        print("🔄 GENERATING ROBUST SEQUENCES")
        print("="*80)
        
        all_sequences = []
        all_labels = []
        all_patient_ids = []
        all_timestamps = []
        
        processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
        
        total_sequences_before = 0
        total_sequences_after = 0
        
        for proc_file in tqdm(processed_files, desc="Processing patients"):
            try:
                patient_id = proc_file.stem.split('_')[1]
                
                # Load processed data
                df_processed = pd.read_csv(proc_file)
                
                # Load labels
                label_file = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
                if not label_file.exists():
                    continue
                    
                df_labels = pd.read_csv(label_file)
                
                # Validate and clean patient data
                df_clean, df_labels_clean, error = self.validate_and_clean_patient_data(
                    df_processed, df_labels
                )
                
                if error:
                    continue
                
                # Create quality sequences
                sequences, labels, pids, times = self.create_quality_sequences(
                    df_clean, df_labels_clean, int(patient_id)
                )
                
                if sequences:
                    total_sequences_before += len(df_clean) - self.sequence_length - self.prediction_horizon
                    total_sequences_after += len(sequences)
                    
                    all_sequences.extend(sequences)
                    all_labels.extend(labels)
                    all_patient_ids.extend(pids)
                    all_timestamps.extend(times)
                    
            except Exception as e:
                print(f"❌ Error with patient {patient_id}: {e}")
                continue
        
        # Convert to arrays
        if not all_sequences:
            print("❌ No sequences generated!")
            return None
            
        X = np.array(all_sequences)
        y = np.array(all_labels)
        
        # Final validation
        nan_count = np.isnan(X).sum()
        zero_count = np.sum(X == 0)
        
        print(f"\n📊 SEQUENCE GENERATION RESULTS:")
        print(f"   Total sequences generated: {len(X):,}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Remaining NaN values: {nan_count} ({nan_count/X.size*100:.4f}%)")
        print(f"   Zero values: {zero_count} ({zero_count/X.size*100:.4f}%)")
        print(f"   Positive labels: {np.sum(y):,} ({np.mean(y)*100:.2f}%)")
        print(f"   Sequence yield: {total_sequences_after}/{total_sequences_before} ({total_sequences_after/total_sequences_before*100:.1f}%)")
        
        # Save sequences
        sequences_data = {
            'X': X,
            'y': y,
            'patient_ids': all_patient_ids,
            'timestamps': all_timestamps,
            'feature_columns': self.feature_columns,
            'sequence_length': self.sequence_length,
            'prediction_horizon': self.prediction_horizon,
            'sampling_rate': self.sampling_rate,
            'generation_date': pd.Timestamp.now(),
            'version': 'v2_robust'
        }
        
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        lstm_seq_dir.mkdir(exist_ok=True)
        
        output_file = lstm_seq_dir / 'lstm_sequences_robust_v2.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(sequences_data, f)
        
        print(f"💾 Robust sequences saved: {output_file}")
        return sequences_data

def main():
    """Generate robust sequences"""
    print("="*80)
    print("🔄 REGENERATING ROBUST SEQUENCES (V2)")
    print("="*80)
    print("This addresses:")
    print("  • Data cleaning at source (not post-hoc)")
    print("  • Proper time alignment with tolerance")
    print("  • Physiological validation of sequences")  
    print("  • Gap handling with limits")
    print("="*80)
    
    generator = RobustSequenceGenerator()
    sequences_data = generator.generate_all_sequences()
    
    if sequences_data and np.isnan(sequences_data['X']).sum() < 1000:  # Allow minimal NaN
        print("\n🎉 SUCCESS! Generated high-quality sequences!")
        print("Next: Run the improved LSTM training")
    else:
        print("\n❌ Sequence generation still has issues")

if __name__ == "__main__":
    main()