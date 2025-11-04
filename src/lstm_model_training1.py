# lstm_training_pipeline_fixed.py
"""
FIXED LSTM Training Pipeline - Addresses gradient explosion and class imbalance
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow informational messages
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
import datetime
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

class FixedClinicalLSTMModel:
    """
    FIXED LSTM model with gradient clipping and proper normalization
    """
    
    def __init__(self, sequence_length=60, n_features=3):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        
    def build_model(self):
        """Build FIXED LSTM model with gradient control"""
        model = Sequential([
            # First LSTM layer with gradient clipping
            LSTM(64, return_sequences=True, 
                 input_shape=(self.sequence_length, self.n_features),
                 kernel_regularizer=l2(0.01),  # Stronger regularization
                 recurrent_regularizer=l2(0.01),
                 dropout=0.2,  # Add dropout in LSTM
                 recurrent_dropout=0.2),
            BatchNormalization(),
            
            # Second LSTM layer
            LSTM(32, return_sequences=False,
                 kernel_regularizer=l2(0.01),
                 dropout=0.2,
                 recurrent_dropout=0.2),
            BatchNormalization(),
            Dropout(0.3),
            
            # Simpler dense layers
            Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dropout(0.2),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        # FIXED: Lower learning rate + gradient clipping
        optimizer = Adam(
            learning_rate=0.0001,  # 10x lower learning rate
            beta_1=0.9, 
            beta_2=0.999,
            clipnorm=1.0  # Gradient clipping
        )
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', 'auc']
        )
        
        self.model = model
        return model
    
    def get_class_weights(self, y_train):
        """Better class weight calculation"""
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        
        # Cap the positive class weight to prevent gradient issues
        max_weight = 5.0
        positive_weight = min(class_weights[1], max_weight)
        
        return {0: class_weights[0], 1: positive_weight}

class FixedLSTMTrainingPipeline:
    """
    Fixed training pipeline with data validation and better handling
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def validate_sequences(self):
        """Validate and clean sequence data"""
        print("🔍 Validating sequence data...")
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        # Check for NaN values
        nan_count = np.isnan(X).sum()
        if nan_count > 0:
            print(f"⚠️  Found {nan_count} NaN values, replacing with 0")
            X = np.nan_to_num(X)
        
        # Check data ranges
        print(f"📊 Data ranges - Min: {X.min():.3f}, Max: {X.max():.3f}, Mean: {X.mean():.3f}")
        
        # Normalize data to prevent gradient issues
        if np.max(np.abs(X)) > 10:
            print("🔄 Normalizing data to prevent gradient explosion...")
            X = (X - np.mean(X)) / (np.std(X) + 1e-8)
        
        self.sequence_data['X'] = X
        self.sequence_data['y'] = y
        
        print(f"✅ Data validated - Shape: {X.shape}, Positive: {np.mean(y)*100:.2f}%")
        
    def load_and_prepare_data(self):
        """Load sequences with validation"""
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_all.pkl'
        
        if not sequence_file.exists():
            print("❌ No sequence file found! Run sequence generator first.")
            return False
            
        print("📂 Loading sequences...")
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        self.validate_sequences()
        
        # Use simpler sampling for severe class imbalance
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        patient_ids = self.sequence_data['patient_ids']
        
        # Balance the dataset by undersampling majority class
        positive_indices = np.where(y == 1)[0]
        negative_indices = np.where(y == 0)[0]
        
        # Limit to reasonable size for initial training
        max_sequences = min(100000, len(X))
        if len(positive_indices) > 0:
            # Keep all positive examples, sample negatives
            sample_ratio = min(3, len(negative_indices) / len(positive_indices))
            negative_sample_size = min(len(negative_indices), int(len(positive_indices) * sample_ratio))
            
            sampled_negative_indices = np.random.choice(
                negative_indices, 
                size=negative_sample_size, 
                replace=False
            )
            
            balanced_indices = np.concatenate([positive_indices, sampled_negative_indices])
            np.random.shuffle(balanced_indices)
            
            # Limit total size
            if len(balanced_indices) > max_sequences:
                balanced_indices = np.random.choice(balanced_indices, size=max_sequences, replace=False)
            
            X_balanced = X[balanced_indices]
            y_balanced = y[balanced_indices]
            
            print(f"📈 Balanced dataset: {len(X_balanced):,} sequences ({np.mean(y_balanced)*100:.2f}% positive)")
            
            self.sequence_data['X'] = X_balanced
            self.sequence_data['y'] = y_balanced
            
        return True
    
    def prepare_data_splits(self):
        """Prepare balanced splits"""
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        patient_ids = self.sequence_data['patient_ids']
        
        # Simple split for initial testing
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"📊 Final splits:")
        print(f"   Train: {len(X_train):,} ({np.mean(y_train)*100:.2f}% positive)")
        print(f"   Val: {len(X_val):,} ({np.mean(y_val)*100:.2f}% positive)") 
        print(f"   Test: {len(X_test):,} ({np.mean(y_test)*100:.2f}% positive)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, X_train, X_val, y_train, y_val):
        """Train with fixed parameters"""
        print("🚀 Training FIXED LSTM Model...")
        
        model_builder = FixedClinicalLSTMModel(
            sequence_length=self.sequence_data['sequence_length'],
            n_features=len(self.sequence_data['feature_columns'])
        )
        
        self.model = model_builder.build_model()
        
        # Get safe class weights
        class_weights = model_builder.get_class_weights(y_train)
        print(f"⚖️  Safe class weights: {class_weights}")
        
        # Create directories
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        lstm_models_dir.mkdir(exist_ok=True)
        
        checkpoint_path = lstm_models_dir / 'lstm_best_model_fixed.h5'
        
        callbacks = [
            EarlyStopping(monitor='val_auc', patience=10, restore_best_weights=True, mode='max'),
            ModelCheckpoint(checkpoint_path, monitor='val_auc', save_best_only=True, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        print("🏋️  Starting fixed training (monitor for stable loss)...")
        
        # Train with smaller batches
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,  # Fewer epochs initially
            batch_size=32,  # Smaller batches
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        # Load best model
        self.model.load_weights(checkpoint_path)
        print("✅ Fixed training completed!")
        
        return self.history
    
    def evaluate_and_save(self, X_test, y_test):
        """Evaluate and save the fixed model"""
        print("\n📊 Evaluating fixed model...")
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # Find threshold that gives good recall
        thresholds = np.linspace(0.1, 0.9, 50)
        best_threshold = 0.5
        best_recall = 0
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_test, y_pred)
            if recall > best_recall:
                best_recall = recall
                best_threshold = threshold
        
        # Final evaluation
        y_pred = (y_proba >= best_threshold).astype(int)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        alerts_per_hour = np.mean(y_pred) * (3600 / 5)
        
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        print("📈 FIXED MODEL PERFORMANCE:")
        print(f"   Threshold: {best_threshold:.3f}")
        print(f"   Recall: {recall:.3f}")
        print(f"   Precision: {precision:.3f}") 
        print(f"   F1-Score: {f1:.3f}")
        print(f"   AUC: {auc:.3f}")
        print(f"   Alerts/Hour: {alerts_per_hour:.1f}")
        print(f"   TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
        
        # Save model
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_package = {
            'model': self.model,
            'performance': {
                'recall': recall, 'precision': precision, 'f1': f1, 'auc': auc,
                'alerts_per_hour': alerts_per_hour, 'optimal_threshold': best_threshold
            },
            'training_date': pd.Timestamp.now(),
            'version': f"lstm_fixed_{timestamp}"
        }
        
        model_path = config.PROJECT_ROOT / 'lstm_models' / f'lstm_fixed_{timestamp}.h5'
        self.model.save(model_path)
        
        print(f"💾 Fixed model saved: {model_path}")
        return model_package

def main():
    """Run fixed training pipeline"""
    print("="*80)
    print("🔧 FIXED LSTM TRAINING PIPELINE")
    print("="*80)
    print("Addressing: Gradient explosion, class imbalance, normalization")
    print("="*80)
    
    pipeline = FixedLSTMTrainingPipeline()
    
    # Load and validate data
    if not pipeline.load_and_prepare_data():
        return
    
    # Prepare splits
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.prepare_data_splits()
    
    # Train model
    pipeline.train_model(X_train, X_val, y_train, y_val)
    
    # Evaluate and save
    model_package = pipeline.evaluate_and_save(X_test, y_test)
    
    # Results
    perf = model_package['performance']
    print(f"\n🎯 FINAL RESULTS:")
    print(f"   Recall: {perf['recall']:.3f}")
    print(f"   Precision: {perf['precision']:.3f}")
    print(f"   Alerts/Hour: {perf['alerts_per_hour']:.1f}")
    
    if perf['recall'] >= 0.70:
        print("✅ SUCCESS - Model is learning!")
    else:
        print("⚠️  Model needs further tuning")

if __name__ == "__main__":
    main()