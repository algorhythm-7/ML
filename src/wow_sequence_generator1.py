# sequence_generator_clinical.py
"""
CLINICAL SEQUENCE GENERATOR - CONSISTENT WITH PREPROCESSING & LABELING

Key Features:
1. Uses 5-second intervals (matches preprocessing)
2. 5-minute history (60 steps) for clinical context
3. 3-minute prediction (36 steps) for early warning
4. Uses BOTH absolute and relative features
5. Consistent time alignment with labels
6. Robust gap handling
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

class ClinicalSequenceGenerator:
    """
    Generates sequences with clinical time scales and consistent data alignment
    """
    
    def __init__(self, sequence_length=60, prediction_horizon=36):
        # Clinical time scales (5-second intervals)
        self.sequence_length = sequence_length    # 5 minutes history (60 * 5s = 300s)
        self.prediction_horizon = prediction_horizon  # 3 minutes ahead (36 * 5s = 180s)
        self.sampling_rate = 5  # seconds (matches preprocessing)
        
        # Feature columns (BOTH absolute and relative)
        self.feature_columns = [
            'ART_MBP_absolute', 'HR_absolute', 'ETCO2_absolute',
            'ART_MBP_relative', 'HR_relative', 'ETCO2_relative'
        ]
        
    def validate_data_alignment(self, df_processed, df_labels):
        """
        CRITICAL: Validate that processed data and labels are aligned
        """
        print(f"   🔍 Validating data alignment...")
        
        # Check time ranges match
        processed_times = set(df_processed['time_seconds'])
        label_times = set(df_labels['time_seconds'])
        
        # Find common time points
        common_times = processed_times.intersection(label_times)
        overlap_pct = len(common_times) / len(label_times) * 100
        
        print(f"   ✅ Time alignment: {overlap_pct:.1f}% overlap")
        
        if overlap_pct < 80:
            print(f"   ⚠️  Warning: Low time alignment ({overlap_pct:.1f}%)")
            return False
        
        return True
    
    def create_sequences_for_case(self, df_processed, df_labels, caseid):
        """
        Create sequences for a single case with clinical alignment
        """
        sequences = []
        sequence_labels = []
        patient_ids = []
        timestamps = []
        
        # Merge processed data with labels on time_seconds
        df_merged = pd.merge(df_processed, df_labels, on='time_seconds', how='inner')
        
        if len(df_merged) == 0:
            return [], [], [], []
        
        # Convert to numpy for efficiency
        feature_data = df_merged[self.feature_columns].values
        label_data = df_merged['label'].values
        time_data = df_merged['time_seconds'].values
        
        # Create sequences
        for i in range(self.sequence_length, len(df_merged)):
            # Extract sequence (past 5 minutes)
            sequence = feature_data[i - self.sequence_length:i]
            
            # Get current label (aligned in time)
            current_label = label_data[i]
            current_time = time_data[i]
            
            # Validate sequence quality
            if self.is_sequence_valid(sequence):
                sequences.append(sequence)
                sequence_labels.append(current_label)
                patient_ids.append(caseid)
                timestamps.append(current_time)
        
        return sequences, sequence_labels, patient_ids, timestamps
    
    def is_sequence_valid(self, sequence):
        """
        Validate sequence quality - reject sequences with too many gaps
        """
        # Check for NaN values
        nan_count = np.isnan(sequence).sum()
        nan_percent = nan_count / sequence.size * 100
        
        # Allow up to 10% missing data in sequence
        if nan_percent > 10:
            return False
        
        # Check for extreme values (sensor artifacts)
        if np.any(np.abs(sequence) > 1000):  # Extreme values indicate artifacts
            return False
        
        return True
    
    def impute_sequence(self, sequence):
        """
        Conservative imputation for small gaps in sequences
        """
        df_seq = pd.DataFrame(sequence, columns=self.feature_columns)
        
        # Forward fill then backward fill for small gaps
        df_imputed = df_seq.ffill().bfill()
        
        # Fill any remaining NaN with 0 (should be rare after validation)
        df_imputed = df_imputed.fillna(0)
        
        return df_imputed.values
    
    def generate_clinical_sequences(self):
        """
        Generate sequences for all cases with clinical consistency
        """
        print("="*80)
        print("🔄 CLINICAL SEQUENCE GENERATION")
        print("="*80)
        print("Key Features:")
        print("  ✅ 5-second intervals (clinical meaningfulness)")
        print("  ✅ 5-minute history + 3-minute prediction")
        print("  ✅ Both absolute + relative features")
        print("  ✅ Consistent time alignment")
        print("  ✅ Robust quality validation")
        print("="*80)
        
        all_sequences = []
        all_labels = []
        all_patient_ids = []
        all_timestamps = []
        
        # Find all processed cases and labels
        processed_files = sorted(config.PROCESSED_DIR.glob("*_processed_absolute.csv"))
        total_sequences = 0
        
        print(f"📁 Found {len(processed_files)} processed cases")
        print("="*80)
        
        pbar = tqdm(processed_files, desc="Generating sequences", unit="case")
        
        for proc_file in pbar:
            try:
                caseid = proc_file.stem.split('_')[1]
                pbar.set_description(f"Processing case {caseid}")
                
                # Load processed data
                df_processed = pd.read_csv(proc_file)
                
                # Load corresponding labels
                label_file = config.PROCESSED_DIR / f"case_{caseid}_labels_absolute.csv"
                if not label_file.exists():
                    continue
                
                df_labels = pd.read_csv(label_file)
                
                # Validate data alignment
                if not self.validate_data_alignment(df_processed, df_labels):
                    continue
                
                # Create sequences for this case
                sequences, labels, pids, times = self.create_sequences_for_case(
                    df_processed, df_labels, int(caseid)
                )
                
                if sequences:
                    all_sequences.extend(sequences)
                    all_labels.extend(labels)
                    all_patient_ids.extend(pids)
                    all_timestamps.extend(times)
                    total_sequences += len(sequences)
                    
                    pbar.set_postfix({
                        'sequences': total_sequences,
                        'current': len(sequences)
                    })
                    
            except Exception as e:
                print(f"❌ Error with case {caseid}: {e}")
                continue
        
        pbar.close()
        
        if not all_sequences:
            print("❌ No sequences generated!")
            return None
        
        # Convert to arrays and final validation
        X = np.array(all_sequences)
        y = np.array(all_labels)
        
        # Final cleanup: impute any remaining small gaps
        print("🧹 Final data cleaning...")
        X_clean = np.zeros_like(X)
        for i in range(len(X)):
            X_clean[i] = self.impute_sequence(X[i])
        
        X = X_clean
        
        # Verify no NaN remains
        nan_count = np.isnan(X).sum()
        if nan_count > 0:
            print(f"⚠️  Warning: {nan_count} NaN values remain after cleaning")
            X = np.nan_to_num(X, nan=0.0)
        
        print(f"\n📊 CLINICAL SEQUENCE GENERATION RESULTS:")
        print(f"   Total sequences: {len(X):,}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Positive labels: {np.sum(y):,} ({np.mean(y)*100:.2f}%)")
        print(f"   Patients with sequences: {len(np.unique(all_patient_ids))}")
        print(f"   Remaining NaN: {np.isnan(X).sum()}")
        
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
            'total_sequences': len(X),
            'positive_sequences': np.sum(y),
            'positive_rate': np.mean(y),
            'generation_date': pd.Timestamp.now(),
            'version': 'clinical_v1_absolute'
        }
        
        # Save to LSTM sequences directory
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        lstm_seq_dir.mkdir(exist_ok=True)
        
        output_file = lstm_seq_dir / 'lstm_sequences_clinical_absolute.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(sequences_data, f)
        
        print(f"💾 Clinical sequences saved: {output_file}")
        
        return sequences_data

def main():
    """Generate clinical sequences with consistent data alignment"""
    print("="*80)
    print("🎯 CLINICAL SEQUENCE GENERATION - CONSISTENT PIPELINE")
    print("="*80)
    print("This ensures:")
    print("  1. 5-second intervals (clinical meaningfulness)")
    print("  2. 5-minute history for context")
    print("  3. 3-minute prediction for early warning") 
    print("  4. Both absolute + relative features")
    print("  5. Perfect time alignment with labels")
    print("="*80)
    
    generator = ClinicalSequenceGenerator(
        sequence_length=60,      # 5 minutes history
        prediction_horizon=36    # 3 minutes prediction
    )
    
    sequences_data = generator.generate_clinical_sequences()
    
    if sequences_data:
        print("\n🎉 SUCCESS! Generated clinically meaningful sequences!")
        print(f"📊 Dataset: {sequences_data['total_sequences']:,} sequences")
        print(f"📈 Positive rate: {sequences_data['positive_rate']*100:.2f}%")
        print(f"🔜 Next: Train LSTM with corrected data")
        
        # Verify data consistency
        X = sequences_data['X']
        y = sequences_data['y']
        print(f"✅ Final check - X shape: {X.shape}, y distribution: {np.unique(y, return_counts=True)}")
    else:
        print("\n❌ Sequence generation failed")

if __name__ == "__main__":
    main()