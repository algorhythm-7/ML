# lstm_training_enhanced.py
"""
ENHANCED LSTM TRAINING - EXPLICIT TEMPORAL PATTERNS

Uses enhanced feature engineering to force pattern learning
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

class EnhancedLSTMTrainer:
    """
    LSTM training with enhanced temporal pattern features
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def load_and_enhance_sequences(self):
        """Load sequences and enhance with temporal patterns"""
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_clinical_absolute.pkl'
        
        if not sequence_file.exists():
            print("❌ No sequence file found!")
            return False
            
        print("📂 Loading and enhancing sequences...")
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        print(f"📊 Original dataset: {X.shape[0]:,} sequences")
        
        # Enhance sequences with temporal patterns
        X_enhanced = self.add_sequence_pattern_features(X)
        
        self.sequence_data['X_enhanced'] = X_enhanced
        self.sequence_data['y'] = y
        
        print(f"📈 Enhanced features: {X_enhanced.shape[2]} features")
        print(f"   Includes: Rate of change, trends, volatility, interactions")
        
        return True
    
    def add_sequence_pattern_features(self, X):
        """
        Add explicit temporal pattern features to sequences
        """
        # Original features: ART_MBP_absolute, HR_absolute, ETCO2_absolute, 
        #                   ART_MBP_relative, HR_relative, ETCO2_relative
        
        n_sequences, seq_length, n_original_features = X.shape
        n_enhanced_features = 15  # 6 original + 9 enhanced
        
        X_enhanced = np.zeros((n_sequences, seq_length, n_enhanced_features))
        
        # Copy original features
        X_enhanced[:, :, :6] = X
        
        # Feature indices
        MAP_ABS = 0; HR_ABS = 1; ETCO2_ABS = 2
        MAP_REL = 3; HR_REL = 4; ETCO2_REL = 5
        
        # Enhanced feature indices
        MAP_RATE = 6; HR_RATE = 7; ETCO2_RATE = 8
        MAP_TREND = 9; HR_TREND = 10; ETCO2_TREND = 11
        MAP_VOL = 12; HR_VOL = 13; INTERACTION = 14
        
        for i in range(n_sequences):
            sequence = X[i]
            
            # 1. Rate of Change (mmHg/sec, bpm/sec)
            for j in range(1, seq_length):
                # MAP rate of change
                if j > 0:
                    X_enhanced[i, j, MAP_RATE] = (sequence[j, MAP_ABS] - sequence[j-1, MAP_ABS]) / 5
                    X_enhanced[i, j, HR_RATE] = (sequence[j, HR_ABS] - sequence[j-1, HR_ABS]) / 5
                    X_enhanced[i, j, ETCO2_RATE] = (sequence[j, ETCO2_ABS] - sequence[j-1, ETCO2_ABS]) / 5
            
            # 2. Short-term trends (last 6 steps = 30 seconds)
            for j in range(6, seq_length):
                window = sequence[j-6:j, MAP_ABS]
                if not np.any(np.isnan(window)):
                    X_enhanced[i, j, MAP_TREND] = np.polyfit(range(6), window, 1)[0]
                
                window = sequence[j-6:j, HR_ABS]
                if not np.any(np.isnan(window)):
                    X_enhanced[i, j, HR_TREND] = np.polyfit(range(6), window, 1)[0]
            
            # 3. Volatility (rolling standard deviation)
            for j in range(6, seq_length):
                window = sequence[j-6:j, MAP_ABS]
                if not np.any(np.isnan(window)):
                    X_enhanced[i, j, MAP_VOL] = np.std(window)
                
                window = sequence[j-6:j, HR_ABS]
                if not np.any(np.isnan(window)):
                    X_enhanced[i, j, HR_VOL] = np.std(window)
            
            # 4. Cross-signal interactions
            for j in range(seq_length):
                if sequence[j, HR_ABS] > 0:
                    X_enhanced[i, j, INTERACTION] = sequence[j, MAP_ABS] / sequence[j, HR_ABS]
        
        # Replace NaN with 0
        X_enhanced = np.nan_to_num(X_enhanced, nan=0.0)
        
        return X_enhanced
    
    def build_enhanced_lstm(self):
        """Build LSTM optimized for temporal pattern learning"""
        sequence_length = self.sequence_data['sequence_length']
        n_features = self.sequence_data['X_enhanced'].shape[2]
        
        model = tf.keras.Sequential([
            # First LSTM - capture detailed patterns
            tf.keras.layers.LSTM(
                128, 
                return_sequences=True,
                input_shape=(sequence_length, n_features),
                dropout=0.3,
                recurrent_dropout=0.3
            ),
            tf.keras.layers.BatchNormalization(),
            
            # Attention mechanism to focus on important time steps
            tf.keras.layers.Attention(),
            
            # Second LSTM - capture higher-level trends
            tf.keras.layers.LSTM(
                64, 
                return_sequences=False,
                dropout=0.3,
                recurrent_dropout=0.3
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            
            # Dense layers for pattern combination
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            
            # Output layer
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.001,
            clipnorm=1.0
        )
        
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
        
        print("✅ Enhanced LSTM built!")
        print(f"   Features: {n_features} (including temporal patterns)")
        print(f"   Architecture: 128→64 LSTM + Attention")
        return model
    
    def train_enhanced_model(self):
        """Train with enhanced features"""
        X = self.sequence_data['X_enhanced']
        y = self.sequence_data['y']
        
        # Create splits
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"📊 Enhanced splits:")
        print(f"   Train: {X_train.shape[0]:,}")
        print(f"   Val: {X_val.shape[0]:,}")
        print(f"   Test: {X_test.shape[0]:,}")
        
        self.model = self.build_enhanced_lstm()
        
        # Class weights
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        class_weights_dict = {0: class_weights[0], 1: class_weights[1]}
        
        print(f"⚖️  Class weights: {class_weights_dict}")
        
        # Callbacks
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        checkpoint_path = lstm_models_dir / 'lstm_enhanced_best.h5'
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_recall',
                patience=12,
                restore_best_weights=True,
                mode='max',
                min_delta=0.005
            ),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_recall',
                save_best_only=True,
                mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=6,
                min_lr=1e-7
            )
        ]
        
        print("🚀 Training enhanced LSTM with temporal patterns...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=256,
            class_weight=class_weights_dict,
            callbacks=callbacks,
            verbose=1
        )
        
        # Load best model
        self.model.load_weights(checkpoint_path)
        
        # Evaluate
        performance = self.evaluate_enhanced_model(X_test, y_test)
        return performance
    
    def evaluate_enhanced_model(self, X_test, y_test):
        """Evaluate enhanced model"""
        print("\n📊 ENHANCED MODEL EVALUATION")
        print("="*60)
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # Find optimal threshold
        best_threshold = 0.5
        best_f1 = 0
        
        for threshold in np.linspace(0.1, 0.9, 50):
            y_pred = (y_proba >= threshold).astype(int)
            f1 = f1_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            
            if recall >= 0.80 and f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        # Final evaluation
        y_pred = (y_proba >= best_threshold).astype(int)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        sampling_rate = self.sequence_data['sampling_rate']
        alerts_per_hour = np.mean(y_pred) * (3600 / sampling_rate)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        print("🎯 ENHANCED MODEL PERFORMANCE:")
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
            'alerts_per_hour': alerts_per_hour
        }

def main():
    """Run enhanced LSTM training"""
    print("="*80)
    print("🎯 ENHANCED LSTM TRAINING - TEMPORAL PATTERN LEARNING")
    print("="*80)
    print("Key improvements:")
    print("  ✅ Explicit rate of change features")
    print("  ✅ Trend and volatility indicators")
    print("  ✅ Cross-signal interactions")
    print("  ✅ Attention mechanism")
    print("="*80)
    
    trainer = EnhancedLSTMTrainer()
    
    if not trainer.load_and_enhance_sequences():
        return
    
    performance = trainer.train_enhanced_model()
    
    print("\n" + "="*80)
    print("🏥 ENHANCED MODEL ASSESSMENT:")
    if performance['sensitivity'] >= 0.80 and performance['alerts_per_hour'] <= 25:
        print("   🎉 CLINICALLY VIABLE MODEL ACHIEVED!")
    else:
        print("   🔧 FURTHER OPTIMIZATION NEEDED")
    print("="*80)

if __name__ == "__main__":
    main()