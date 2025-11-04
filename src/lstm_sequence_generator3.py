# gap_aware_sequence_generator.py
"""
GAP-AWARE SEQUENCE GENERATOR - Only creates sequences from continuous data segments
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

class GapAwareSequenceGenerator:
    """
    Generates sequences only from continuous data segments without large gaps
    """
    
    def __init__(self, sequence_length=60, prediction_horizon=36, max_gap_size=10):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.max_gap_size = max_gap_size  # Maximum allowed gap in seconds
        self.sampling_rate = 1  # Processed data is 1-second intervals
        self.feature_columns = ['ART_MBP', 'HR', 'ETCO2']
        
    def find_continuous_segments(self, df_processed):
        """
        Find continuous segments in the data without large gaps
        Returns list of (start_index, end_index) for continuous segments
        """
        segments = []
        current_start = 0
        current_end = 0
        
        time_diffs = np.diff(df_processed['time_seconds'])
        large_gaps = np.where(time_diffs > self.max_gap_size)[0]
        
        if len(large_gaps) == 0:
            # No large gaps - entire dataset is continuous
            return [(0, len(df_processed) - 1)]
        
        # Add segments between large gaps
        for gap_idx in large_gaps:
            current_end = gap_idx
            if current_end - current_start >= self.sequence_length + self.prediction_horizon:
                segments.append((current_start, current_end))
            current_start = gap_idx + 1
        
        # Add final segment
        if len(df_processed) - current_start >= self.sequence_length + self.prediction_horizon:
            segments.append((current_start, len(df_processed) - 1))
        
        return segments
    
    def create_sequences_from_segment(self, df_processed, df_labels, segment, patient_id):
        """
        Create sequences from a continuous segment
        """
        start_idx, end_idx = segment
        sequences = []
        sequence_labels = []
        patient_ids = []
        timestamps = []
        
        # Extract the continuous segment
        segment_data = df_processed.iloc[start_idx:end_idx + 1]
        segment_times = segment_data['time_seconds'].values
        
        # Create label lookup for this segment
        label_dict = {}
        for _, row in df_labels.iterrows():
            label_time = row['time_seconds']
            # Only consider labels within this segment's time range
            if segment_times[0] <= label_time <= segment_times[-1]:
                label_dict[label_time] = row['label']
        
        if not label_dict:
            return [], [], [], []
        
        # Convert to numpy for efficiency
        vital_data = segment_data[self.feature_columns].values
        
        # Create sequences within this continuous segment
        for i in range(self.sequence_length, len(segment_data) - self.prediction_horizon):
            # Extract sequence (past data)
            sequence = vital_data[i - self.sequence_length:i]
            
            # Check sequence quality - reject if too many NaN
            nan_count = np.isnan(sequence).sum()
            if nan_count > (sequence.size * 0.1):  # 10% NaN tolerance
                continue
            
            # Impute remaining NaN with forward/backward fill
            sequence = self.impute_sequence(sequence)
            
            # Get current time and future time for label
            current_time = segment_times[i]
            future_time = current_time + (self.prediction_horizon * self.sampling_rate)
            
            # Find closest label
            label_times = np.array(list(label_dict.keys()))
            time_diffs = np.abs(label_times - future_time)
            
            if len(time_diffs) == 0:
                continue
                
            closest_idx = np.argmin(time_diffs)
            if time_diffs[closest_idx] <= 5:  # 5-second tolerance
                label = label_dict[label_times[closest_idx]]
                
                sequences.append(sequence)
                sequence_labels.append(label)
                patient_ids.append(patient_id)
                timestamps.append(current_time)
        
        return sequences, sequence_labels, patient_ids, timestamps
    
    def impute_sequence(self, sequence):
        """Impute NaN values in a sequence using forward/backward fill"""
        df_seq = pd.DataFrame(sequence, columns=self.feature_columns)
        df_imputed = df_seq.ffill().bfill()  # Forward then backward fill
        df_imputed = df_imputed.fillna(0)    # Fill any remaining with 0
        return df_imputed.values
    
    def generate_gap_aware_sequences(self):
        """
        Generate sequences only from continuous data segments
        """
        print("🔄 GENERATING GAP-AWARE SEQUENCES")
        print("="*80)
        print(f"Only using continuous segments without gaps > {self.max_gap_size} seconds")
        print("="*80)
        
        all_sequences = []
        all_labels = []
        all_patient_ids = []
        all_timestamps = []
        
        processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
        
        total_segments = 0
        total_sequences = 0
        
        for proc_file in tqdm(processed_files, desc="Processing patients"):
            try:
                patient_id = proc_file.stem.split('_')[1]
                
                # Load data
                df_processed = pd.read_csv(proc_file)
                label_file = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
                
                if not label_file.exists():
                    continue
                    
                df_labels = pd.read_csv(label_file)
                
                # Find continuous segments
                segments = self.find_continuous_segments(df_processed)
                total_segments += len(segments)
                
                # Create sequences from each segment
                for segment in segments:
                    sequences, labels, pids, times = self.create_sequences_from_segment(
                        df_processed, df_labels, segment, int(patient_id)
                    )
                    
                    if sequences:
                        all_sequences.extend(sequences)
                        all_labels.extend(labels)
                        all_patient_ids.extend(pids)
                        all_timestamps.extend(times)
                        total_sequences += len(sequences)
                        
            except Exception as e:
                print(f"❌ Error with patient {patient_id}: {e}")
                continue
        
        if not all_sequences:
            print("❌ No sequences generated!")
            return None
            
        # Convert to arrays
        X = np.array(all_sequences)
        y = np.array(all_labels)
        
        # Final validation and cleaning
        X = np.nan_to_num(X, nan=0.0)
        
        print(f"\n📊 GAP-AWARE GENERATION RESULTS:")
        print(f"   Total continuous segments: {total_segments}")
        print(f"   Total sequences generated: {len(X):,}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Positive labels: {np.sum(y):,} ({np.mean(y)*100:.2f}%)")
        print(f"   Remaining NaN: {np.isnan(X).sum()}")
        print(f"   Patients with sequences: {len(np.unique(all_patient_ids))}")
        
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
            'max_gap_size': self.max_gap_size,
            'generation_date': pd.Timestamp.now(),
            'version': 'gap_aware_v1'
        }
        
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        lstm_seq_dir.mkdir(exist_ok=True)
        
        output_file = lstm_seq_dir / 'lstm_sequences_gap_aware.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(sequences_data, f)
        
        print(f"💾 Gap-aware sequences saved: {output_file}")
        return sequences_data

def main():
    """Generate gap-aware sequences"""
    print("="*80)
    print("🔄 GAP-AWARE SEQUENCE GENERATION")
    print("="*80)
    print("This addresses the 66.7% NaN problem by:")
    print("  1. Identifying continuous data segments")
    print("  2. Only creating sequences within these segments")  
    print("  3. Avoiding sequences that span across data gaps")
    print("="*80)
    
    generator = GapAwareSequenceGenerator(max_gap_size=10)  # 10-second max gap
    sequences_data = generator.generate_gap_aware_sequences()
    
    if sequences_data and np.isnan(sequences_data['X']).sum() == 0:
        print("\n🎉 SUCCESS! Generated gap-aware, NaN-free sequences!")
        print("Next: Run LSTM training with these sequences")
    else:
        print("\n❌ Gap-aware generation failed")

if __name__ == "__main__":
    main()