# lstm_model.py
"""
LSTM Model for Hypotension Prediction
Clinical-time-series optimized architecture
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

class ClinicalLSTMModel:
    """
    Clinical-grade LSTM model for hypotension prediction
    Optimized for medical time-series data
    """
    
    def __init__(self, sequence_length=60, n_features=3, model_type='complex'):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model_type = model_type
        self.model = None
        
    def build_model(self):
        """Build LSTM model with clinical optimization"""
        
        if self.model_type == 'complex':
            # More complex model for better pattern recognition
            model = Sequential([
                # First LSTM layer with return sequences
                LSTM(128, return_sequences=True, 
                     input_shape=(self.sequence_length, self.n_features),
                     kernel_regularizer=l2(0.001),
                     recurrent_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),
                
                # Second LSTM layer
                LSTM(64, return_sequences=True,
                     kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),
                
                # Third LSTM layer
                LSTM(32, return_sequences=False,
                     kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.3),
                
                # Dense layers
                Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
                Dropout(0.2),
                Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
                Dropout(0.2),
                
                # Output layer
                Dense(1, activation='sigmoid')
            ])
            
        else:  # simpler model
            model = Sequential([
                LSTM(64, return_sequences=True, 
                     input_shape=(self.sequence_length, self.n_features)),
                Dropout(0.2),
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                Dense(16, activation='relu'),
                Dense(1, activation='sigmoid')
            ])
        
        # Custom optimizer with clinical learning rate
        optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
        
        # Compile with weighted binary crossentropy for class imbalance
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', 'auc']
        )
        
        self.model = model
        return model
    
    def get_class_weights(self, y_train):
        """Calculate class weights for imbalanced data"""
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        
        return {0: class_weights[0], 1: class_weights[1]}
    
    def get_callbacks(self, checkpoint_path):
        """Get training callbacks"""
        return [
            EarlyStopping(
                monitor='val_recall',  # Focus on recall for clinical safety
                patience=15,
                restore_best_weights=True,
                mode='max'
            ),
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_recall',
                save_best_only=True,
                mode='max'
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7
            )
        ]

def test_lstm_model():
    """Test LSTM model building and training"""
    print("🧪 Testing LSTM Model...")
    
    # Create test data
    X_test = np.random.random((100, 60, 3))  # 100 sequences, 60 timesteps, 3 features
    y_test = np.random.randint(0, 2, 100)
    
    # Build model
    lstm_builder = ClinicalLSTMModel(sequence_length=60, n_features=3, model_type='complex')
    model = lstm_builder.build_model()
    
    print("✅ LSTM Model Built Successfully:")
    print(f"   Total parameters: {model.count_params():,}")
    model.summary()
    
    # Test class weights
    class_weights = lstm_builder.get_class_weights(y_test)
    print(f"   Class weights: {class_weights}")
    
    return model is not None

if __name__ == "__main__":
    if test_lstm_model():
        print("\n🎉 LSTM Model Architecture Test Passed!")
    else:
        print("❌ LSTM Model Test Failed!")