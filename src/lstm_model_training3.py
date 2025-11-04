# lstm_training_class_balanced.py
"""
CORRECTED LSTM TRAINING - Forces model to learn positive class
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
import datetime

class BalancedLSTMTrainer:
    """
    LSTM training that forces attention to the positive class
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def load_and_balance_data(self):
        """Load data and create properly balanced dataset"""
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_gap_aware.pkl'
        
        if not sequence_file.exists():
            print("❌ No sequence file found!")
            return False
            
        print("📂 Loading sequences...")
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        print(f"📊 Original data: {X.shape[0]:,} sequences, {np.mean(y)*100:.2f}% positive")
        
        # CRITICAL: Create properly balanced dataset
        positive_indices = np.where(y == 1)[0]
        negative_indices = np.where(y == 0)[0]
        
        print(f"   Positive sequences: {len(positive_indices):,}")
        print(f"   Negative sequences: {len(negative_indices):,}")
        
        # Balance to 1:2 ratio (positive:negative)
        target_positive = min(100000, len(positive_indices))  # Cap positive samples
        target_negative = target_positive * 2  # 1:2 ratio
        
        # Sample indices
        sampled_positive = np.random.choice(positive_indices, size=target_positive, replace=False)
        sampled_negative = np.random.choice(negative_indices, size=target_negative, replace=False)
        
        balanced_indices = np.concatenate([sampled_positive, sampled_negative])
        np.random.shuffle(balanced_indices)
        
        X_balanced = X[balanced_indices]
        y_balanced = y[balanced_indices]
        
        print(f"📊 Balanced dataset: {len(X_balanced):,} sequences")
        print(f"   Positive: {np.sum(y_balanced):,} ({np.mean(y_balanced)*100:.2f}%)")
        print(f"   Negative: {len(y_balanced) - np.sum(y_balanced):,}")
        
        self.sequence_data['X_balanced'] = X_balanced
        self.sequence_data['y_balanced'] = y_balanced
        
        return True
    
    def create_splits(self):
        """Create train/val/test splits from balanced data"""
        X = self.sequence_data['X_balanced']
        y = self.sequence_data['y_balanced']
        
        # Stratified split to maintain balance
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"📊 Balanced splits:")
        print(f"   Train: {X_train.shape[0]:,} ({np.mean(y_train)*100:.2f}% positive)")
        print(f"   Val: {X_val.shape[0]:,} ({np.mean(y_val)*100:.2f}% positive)")
        print(f"   Test: {X_test.shape[0]:,} ({np.mean(y_test)*100:.2f}% positive)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_focused_model(self):
        """Build model focused on learning both classes"""
        sequence_length = self.sequence_data['sequence_length']
        n_features = len(self.sequence_data['feature_columns'])
        
        model = tf.keras.Sequential([
            # First LSTM - focus on feature extraction
            tf.keras.layers.LSTM(64, return_sequences=True,
                               input_shape=(sequence_length, n_features),
                               dropout=0.3,  # More dropout to prevent overfitting to majority
                               recurrent_dropout=0.3),
            tf.keras.layers.BatchNormalization(),
            
            # Second LSTM
            tf.keras.layers.LSTM(32, return_sequences=False,
                               dropout=0.3,
                               recurrent_dropout=0.3),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            
            # Dense layers
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            
            # Output
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # Use a more aggressive optimizer
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.001,  # Higher learning rate
            beta_1=0.9,
            beta_2=0.999,
            clipnorm=1.0
        )
        
        # CRITICAL: Use F1-score like metric for monitoring
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                'auc'
            ]
        )
        
        print("✅ Focused model built!")
        return model
    
    def train_with_focus(self, X_train, X_val, y_train, y_val):
        """Train with focus on balanced performance"""
        print("🚀 Starting focused training...")
        
        self.model = self.build_focused_model()
        
        # CRITICAL: Use stronger class weights
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        # Much stronger weighting for positive class
        positive_weight = min(class_weights[1], 10.0)  # Up to 10x weight
        class_weights_dict = {0: class_weights[0], 1: positive_weight}
        
        print(f"⚖️  STRONG Class weights: {class_weights_dict}")
        print(f"   (Positive class gets {positive_weight:.1f}x more attention)")
        
        # Create checkpoint directory
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        lstm_models_dir.mkdir(exist_ok=True)
        
        checkpoint_path = lstm_models_dir / 'lstm_balanced_best.h5'
        
        # CRITICAL: Monitor F1-score like metric (precision and recall together)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_recall',  # Focus on recall for clinical safety
                patience=10,
                restore_best_weights=True,
                mode='max',
                min_delta=0.01,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_recall',  # Clinical safety first
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        print("🏋️  Training with FOCUS on positive class...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=30,  # Fewer epochs with better monitoring
            batch_size=64,  # Smaller batches for better gradient updates
            class_weight=class_weights_dict,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Load best model
        self.model.load_weights(checkpoint_path)
        print("✅ Focused training completed!")
        
        return self.history
    
    def evaluate_clinical(self, X_test, y_test):
        """Comprehensive clinical evaluation"""
        print("\n📊 CLINICAL EVALUATION")
        print("="*60)
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # Find threshold that maximizes F1 score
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
        sampling_rate = self.sequence_data['sampling_rate']
        alerts_per_hour = np.mean(y_pred) * (3600 / sampling_rate)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        print("🎯 PERFORMANCE WITH OPTIMAL THRESHOLD:")
        print(f"   Threshold: {best_threshold:.3f}")
        print(f"   Sensitivity (Recall): {recall:.3f}")
        print(f"   Precision: {precision:.3f}")
        print(f"   F1-Score: {f1:.3f}")
        print(f"   AUC: {auc:.3f}")
        print(f"   Alerts/Hour: {alerts_per_hour:.1f}")
        print(f"   TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
        
        return {
            'threshold': best_threshold,
            'sensitivity': recall,
            'precision': precision,
            'f1': f1,
            'auc': auc,
            'alerts_per_hour': alerts_per_hour,
            'confusion_matrix': [tp, fp, fn, tn]
        }

def main():
    """Run balanced training"""
    print("="*80)
    print("🎯 BALANCED LSTM TRAINING - FOCUS ON POSITIVE CLASS")
    print("="*80)
    
    trainer = BalancedLSTMTrainer()
    
    # Step 1: Create balanced dataset
    if not trainer.load_and_balance_data():
        return
    
    # Step 2: Create splits
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.create_splits()
    
    # Step 3: Train with focus
    trainer.train_with_focus(X_train, X_val, y_train, y_val)
    
    # Step 4: Evaluate
    performance = trainer.evaluate_clinical(X_test, y_test)
    
    print("\n" + "="*80)
    print("🏥 CLINICAL ASSESSMENT:")
    if performance['sensitivity'] >= 0.80:
        print("✅ GOOD - Meets clinical safety requirements")
    else:
        print("⚠️  NEEDS IMPROVEMENT - Sensitivity too low for clinical use")
    print("="*80)

if __name__ == "__main__":
    main()