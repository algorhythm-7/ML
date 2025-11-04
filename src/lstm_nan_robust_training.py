# lstm_training_robust.py
"""
ROBUST LSTM Training with proper data validation and gradient control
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

class RobustLSTMTrainer:
    """
    Robust LSTM training with comprehensive validation
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def load_and_validate_sequences(self):
        """Load and thoroughly validate sequences"""
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_robust_v2.pkl'
        
        if not sequence_file.exists():
            print("❌ No robust sequence file found! Run fixed_sequence_generator_v2.py first.")
            return False
            
        print("📂 Loading robust sequences...")
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        print("🔍 VALIDATING DATA QUALITY:")
        print(f"   Sequences: {X.shape[0]:,}")
        print(f"   Sequence shape: {X.shape[1:]} (time steps × features)")
        print(f"   Positive rate: {np.mean(y)*100:.2f}%")
        
        # Critical validation checks
        nan_count = np.isnan(X).sum()
        if nan_count > 1000:
            print(f"🚨 CRITICAL: {nan_count} NaN values remaining!")
            return False
            
        # Check data distribution
        data_mean = np.mean(X)
        data_std = np.std(X)
        print(f"   Data stats - Mean: {data_mean:.3f}, Std: {data_std:.3f}")
        
        if data_std < 0.001:
            print("🚨 CRITICAL: Data has near-zero variance!")
            return False
            
        # Normalize data for stable training
        print("🔄 Normalizing data for stable training...")
        X_normalized = (X - data_mean) / (data_std + 1e-8)
        self.sequence_data['X'] = X_normalized
        
        print("✅ Data validation passed!")
        return True
    
    def create_balanced_splits(self):
        """Create balanced train/val/test splits"""
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        # Balance the dataset
        positive_indices = np.where(y == 1)[0]
        negative_indices = np.where(y == 0)[0]
        
        print(f"📊 Before balancing: {len(positive_indices)} positive, {len(negative_indices)} negative")
        
        # Create balanced dataset (3:1 ratio max)
        max_positive = min(25000, len(positive_indices))
        max_negative = min(75000, len(negative_indices))
        
        if len(positive_indices) > max_positive:
            positive_indices = np.random.choice(positive_indices, size=max_positive, replace=False)
        if len(negative_indices) > max_negative:
            negative_indices = np.random.choice(negative_indices, size=max_negative, replace=False)
        
        balanced_indices = np.concatenate([positive_indices, negative_indices])
        np.random.shuffle(balanced_indices)
        
        X_balanced = X[balanced_indices]
        y_balanced = y[balanced_indices]
        
        print(f"📊 After balancing: {len(X_balanced):,} sequences ({np.mean(y_balanced)*100:.2f}% positive)")
        
        # Split the data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_balanced, y_balanced, test_size=0.3, random_state=42, stratify=y_balanced
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"📊 Final splits:")
        print(f"   Train: {X_train.shape[0]:,} sequences")
        print(f"   Val: {X_val.shape[0]:,} sequences") 
        print(f"   Test: {X_test.shape[0]:,} sequences")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_stable_model(self):
        """Build a stable LSTM model"""
        sequence_length = self.sequence_data['sequence_length']
        n_features = len(self.sequence_data['feature_columns'])
        
        model = tf.keras.Sequential([
            # First LSTM with regularization
            tf.keras.layers.LSTM(64, return_sequences=True,
                               input_shape=(sequence_length, n_features),
                               dropout=0.2,
                               recurrent_dropout=0.2,
                               kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            tf.keras.layers.BatchNormalization(),
            
            # Second LSTM
            tf.keras.layers.LSTM(32, return_sequences=False,
                               dropout=0.2,
                               recurrent_dropout=0.2,
                               kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            
            # Dense layers
            tf.keras.layers.Dense(16, activation='relu',
                                kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            tf.keras.layers.Dropout(0.2),
            
            # Output
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # Conservative optimizer with gradient clipping
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0005,
            clipnorm=1.0,
            beta_1=0.9,
            beta_2=0.999
        )
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', 'auc']
        )
        
        print("✅ Model built successfully!")
        print(f"   Total parameters: {model.count_params():,}")
        
        return model
    
    def train_with_validation(self, X_train, X_val, y_train, y_val):
        """Train model with comprehensive validation"""
        print("🚀 Starting robust training...")
        
        self.model = self.build_stable_model()
        
        # Calculate safe class weights
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        # Cap positive weight to prevent gradient explosion
        class_weights_dict = {0: class_weights[0], 1: min(class_weights[1], 5.0)}
        print(f"⚖️  Class weights: {class_weights_dict}")
        
        # Create checkpoint directory
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        lstm_models_dir.mkdir(exist_ok=True)
        
        checkpoint_path = lstm_models_dir / 'lstm_robust_best.h5'
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_auc', patience=10, restore_best_weights=True, mode='max'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path, monitor='val_auc', save_best_only=True, mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=lstm_models_dir / 'logs', histogram_freq=1
            )
        ]
        
        print("🏋️  Training model (monitor for stable loss)...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=64,
            class_weight=class_weights_dict,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Load best model
        self.model.load_weights(checkpoint_path)
        print("✅ Training completed successfully!")
        
        return self.history
    
    def evaluate_comprehensive(self, X_test, y_test):
        """Comprehensive model evaluation"""
        print("\n📊 COMPREHENSIVE EVALUATION")
        print("="*50)
        
        # Get predictions
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # Find optimal threshold for clinical use
        best_threshold = 0.5
        best_f1 = 0
        
        for threshold in np.linspace(0.1, 0.9, 50):
            y_pred = (y_proba >= threshold).astype(int)
            current_f1 = f1_score(y_test, y_pred)
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_threshold = threshold
        
        # Final evaluation
        y_pred = (y_proba >= best_threshold).astype(int)
        
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        # Clinical metrics
        alerts_per_hour = np.mean(y_pred) * (3600 / 5)  # Assuming 5-second intervals
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        sensitivity = recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = precision
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print("🎯 CLINICAL PERFORMANCE:")
        print(f"   Optimal Threshold: {best_threshold:.3f}")
        print(f"   Sensitivity (Recall): {sensitivity:.3f}")
        print(f"   Specificity: {specificity:.3f}")
        print(f"   PPV (Precision): {ppv:.3f}")
        print(f"   NPV: {npv:.3f}")
        print(f"   F1-Score: {f1:.3f}")
        print(f"   AUC: {auc:.3f}")
        print(f"   Alerts/Hour: {alerts_per_hour:.1f}")
        print(f"   Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
        
        return {
            'threshold': best_threshold,
            'sensitivity': sensitivity,
            'specificity': specificity, 
            'precision': ppv,
            'npv': npv,
            'f1': f1,
            'auc': auc,
            'alerts_per_hour': alerts_per_hour,
            'confusion_matrix': [tp, fp, fn, tn]
        }
    
    def save_model_package(self, performance):
        """Save complete model package"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_package = {
            'model': self.model,
            'performance': performance,
            'training_history': self.history.history,
            'data_info': {
                'sequence_length': self.sequence_data['sequence_length'],
                'prediction_horizon': self.sequence_data['prediction_horizon'],
                'features': self.sequence_data['feature_columns'],
                'n_sequences': len(self.sequence_data['X']),
                'positive_rate': np.mean(self.sequence_data['y'])
            },
            'training_date': pd.Timestamp.now(),
            'version': f"lstm_robust_{timestamp}",
            'model_type': 'LSTM'
        }
        
        # Save model
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        model_path = lstm_models_dir / f'lstm_robust_{timestamp}.h5'
        self.model.save(model_path)
        
        # Save package
        package_path = lstm_models_dir / f'lstm_robust_package_{timestamp}.pkl'
        with open(package_path, 'wb') as f:
            pickle.dump(model_package, f)
        
        print(f"💾 Model saved: {model_path}")
        print(f"💾 Package saved: {package_path}")
        
        return model_package

def main():
    """Run robust training pipeline"""
    print("="*80)
    print("🎯 ROBUST LSTM TRAINING PIPELINE")
    print("="*80)
    print("Features:")
    print("  • Comprehensive data validation")
    print("  • Gradient clipping and regularization")  
    print("  • Safe class weighting")
    print("  • Clinical performance metrics")
    print("="*80)
    
    trainer = RobustLSTMTrainer()
    
    # Step 1: Load and validate data
    if not trainer.load_and_validate_sequences():
        print("❌ Data validation failed! Check sequence generation.")
        return
    
    # Step 2: Create balanced splits
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.create_balanced_splits()
    
    # Step 3: Train model
    trainer.train_with_validation(X_train, X_val, y_train, y_val)
    
    # Step 4: Evaluate
    performance = trainer.evaluate_comprehensive(X_test, y_test)
    
    # Step 5: Save
    model_package = trainer.save_model_package(performance)
    
    # Final assessment
    print("\n" + "="*80)
    print("🏥 CLINICAL READINESS ASSESSMENT")
    print("="*80)
    
    sens = performance['sensitivity']
    prec = performance['precision']
    alerts = performance['alerts_per_hour']
    
    if sens >= 0.85 and alerts <= 20:
        print("🎉 EXCELLENT - Ready for clinical consideration!")
    elif sens >= 0.80 and alerts <= 25:
        print("✅ VERY GOOD - Strong clinical potential")
    elif sens >= 0.75 and alerts <= 30:
        print("✅ GOOD - Clinically useful")
    else:
        print("⚠️  MODERATE - Shows promise but needs improvement")
    
    print("="*80)

if __name__ == "__main__":
    main()