# lstm_sequence_generator.py
"""
LSTM Sequence Generator for Hypotension Prediction
Converts time-series data into sequences for LSTM training
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
import pickle
from tqdm import tqdm

class LSTMSequenceGenerator:
    """
    Generates sequences for LSTM training from patient time-series data
    """
    
    def __init__(self, sequence_length=60, prediction_horizon=36, target_sampling_rate=5):
        """
        Args:
            sequence_length: Number of time steps in input sequence (5 minutes at 5s intervals)
            prediction_horizon: Steps ahead to predict (3 minutes at 5s intervals = 36 steps)
            target_sampling_rate: Sampling rate in seconds
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.sampling_rate = target_sampling_rate
        self.feature_columns = ['ART_MBP', 'HR', 'ETCO2']  # Core clinical signals
        
    def create_sequences_for_patient(self, patient_data, labels_data):
        """
        Create sequences for a single patient
        """
        sequences = []
        sequence_labels = []
        patient_ids = []
        timestamps = []
        
        # Convert to numpy for efficiency
        vital_data = patient_data[self.feature_columns].values
        time_values = patient_data['time_seconds'].values
        
        # Get label values aligned with patient data
        label_dict = dict(zip(labels_data['time_seconds'], labels_data['label']))
        
        # Create sliding windows
        for i in range(self.sequence_length, len(patient_data) - self.prediction_horizon):
            # Extract sequence
            sequence = vital_data[i - self.sequence_length:i]
            
            # Get corresponding label (prediction horizon ahead)
            current_time = time_values[i]
            future_time = current_time + (self.prediction_horizon * self.sampling_rate)
            
            # Find closest label to future time
            label_times = np.array(list(label_dict.keys()))
            time_diffs = np.abs(label_times - future_time)
            closest_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_idx] <= self.sampling_rate:  # Within tolerance
                label_time = label_times[closest_idx]
                label = label_dict[label_time]
                
                sequences.append(sequence)
                sequence_labels.append(label)
                patient_ids.append(patient_data.iloc[0]['patient_id'] if 'patient_id' in patient_data else 0)
                timestamps.append(current_time)
        
        return sequences, sequence_labels, patient_ids, timestamps
    
    def generate_all_sequences(self):
        """
        Generate sequences for all patients
        """
        print("="*80)
        print("🔄 GENERATING LSTM SEQUENCES")
        print("="*80)
        print(f"Sequence length: {self.sequence_length} steps ({self.sequence_length * self.sampling_rate / 60:.1f} minutes)")
        print(f"Prediction horizon: {self.prediction_horizon} steps ({self.prediction_horizon * self.sampling_rate / 60:.1f} minutes)")
        print(f"Features: {self.feature_columns}")
        print("="*80)
        
        all_sequences = []
        all_labels = []
        all_patient_ids = []
        all_timestamps = []
        
        # Get all patient files
        processed_files = list(config.PROCESSED_DIR.glob("case_*_processed.csv"))
        
        successful_patients = 0
        total_sequences = 0
        
        for proc_file in tqdm(processed_files, desc="Processing patients"):
            try:
                # Extract patient ID
                patient_id = proc_file.stem.split('_')[1]
                
                # Load processed data
                df_processed = pd.read_csv(proc_file)
                
                # Load labels
                label_file = config.PROCESSED_DIR / f"case_{patient_id}_labels.csv"
                if not label_file.exists():
                    continue
                    
                df_labels = pd.read_csv(label_file)
                
                # Add patient ID to dataframe
                df_processed['patient_id'] = int(patient_id)
                
                # Create sequences for this patient
                sequences, labels, pids, times = self.create_sequences_for_patient(df_processed, df_labels)
                
                if sequences:
                    all_sequences.extend(sequences)
                    all_labels.extend(labels)
                    all_patient_ids.extend(pids)
                    all_timestamps.extend(times)
                    
                    successful_patients += 1
                    total_sequences += len(sequences)
                    
            except Exception as e:
                print(f"❌ Error processing patient {patient_id}: {e}")
                continue
        
        # Convert to numpy arrays
        X = np.array(all_sequences)
        y = np.array(all_labels)
        
        print(f"\n📊 SEQUENCE GENERATION SUMMARY:")
        print(f"   Successful patients: {successful_patients}")
        print(f"   Total sequences: {total_sequences:,}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Positive labels: {np.sum(y):,} ({np.mean(y)*100:.2f}%)")
        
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
            'generation_date': pd.Timestamp.now()
        }
        
        # Create LSTM sequences directory
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        lstm_seq_dir.mkdir(exist_ok=True)
        
        sequence_file = lstm_seq_dir / 'lstm_sequences_all.pkl'
        with open(sequence_file, 'wb') as f:
            pickle.dump(sequences_data, f)
        
        print(f"💾 Sequences saved to: {sequence_file}")
        
        return sequences_data

def test_sequence_generator():
    """Test the sequence generator"""
    print("🧪 Testing LSTM Sequence Generator...")
    
    generator = LSTMSequenceGenerator(sequence_length=60, prediction_horizon=36)
    
    # Create test data
    test_patient_data = pd.DataFrame({
        'time_seconds': np.arange(0, 1000, 5),
        'ART_MBP': 80 + 10 * np.sin(np.arange(0, 1000, 5) / 50),
        'HR': 70 + 5 * np.cos(np.arange(0, 1000, 5) / 30),
        'ETCO2': 35 + 2 * np.sin(np.arange(0, 1000, 5) / 40)
    })
    
    test_labels = pd.DataFrame({
        'time_seconds': np.arange(0, 1000, 5),
        'label': np.random.randint(0, 2, 200)
    })
    
    sequences, labels, pids, times = generator.create_sequences_for_patient(test_patient_data, test_labels)
    
    print(f"✅ Test successful:")
    print(f"   Generated {len(sequences)} sequences")
    print(f"   Sequence shape: {sequences[0].shape if sequences else 'None'}")
    print(f"   Label distribution: {np.sum(labels)} positive out of {len(labels)}")
    
    return len(sequences) > 0

if __name__ == "__main__":
    # Test first
    if test_sequence_generator():
        print("\n" + "="*80)
        print("🚀 GENERATING FULL DATASET SEQUENCES")
        print("="*80)
        
        generator = LSTMSequenceGenerator()
        sequences_data = generator.generate_all_sequences()
        
        if sequences_data['X'].size > 0:
            print("\n🎉 LSTM SEQUENCE GENERATION COMPLETED!")
            print("Next: Run LSTM model training")
        else:
            print("\n❌ No sequences generated!")
    else:
        print("❌ Sequence generator test failed!")