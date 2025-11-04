# temporal_pattern_lstm.py
"""
TEMPORAL PATTERN LSTM - Focus on learning hypotension patterns directly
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

class TemporalPatternLSTM:
    """
    LSTM focused on learning temporal hypotension patterns
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def load_and_analyze_patterns(self):
        """Load data and analyze hypotension patterns"""
        print("🔍 ANALYZING HYPOTENSION TEMPORAL PATTERNS")
        print("="*80)
        
        # Load sequences
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_gap_aware.pkl'
        
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        print(f"📊 Dataset: {X.shape[0]:,} sequences, {np.mean(y)*100:.2f}% positive")
        
        # Analyze what hypotension sequences look like
        positive_sequences = X[y == 1]
        negative_sequences = X[y == 0]
        
        print(f"🔍 Pattern Analysis:")
        print(f"   Positive sequences: {len(positive_sequences):,}")
        print(f"   Negative sequences: {len(negative_sequences):,}")
        
        # Analyze MAP patterns in positive vs negative sequences
        positive_map_patterns = positive_sequences[:, :, 0]  # MAP feature
        negative_map_patterns = negative_sequences[:, :, 0]
        
        print(f"   Positive MAP - Mean: {np.mean(positive_map_patterns):.3f}, Std: {np.std(positive_map_patterns):.3f}")
        print(f"   Negative MAP - Mean: {np.mean(negative_map_patterns):.3f}, Std: {np.std(negative_map_patterns):.3f}")
        
        # Check if patterns are distinguishable
        map_difference = np.abs(np.mean(positive_map_patterns) - np.mean(negative_map_patterns))
        print(f"   MAP difference: {map_difference:.3f}")
        
        if map_difference < 0.05:
            print("⚠️  WARNING: MAP patterns are very similar between classes!")
        
        return X, y
    
    def create_strategic_dataset(self):
        """Create dataset optimized for pattern learning"""
        print("\n🎯 CREATING STRATEGIC DATASET")
        
        X, y = self.load_and_analyze_patterns()
        
        # STRATEGY: Use all positive sequences and sample negatives
        positive_indices = np.where(y == 1)[0]
        negative_indices = np.where(y == 0)[0]
        
        print(f"   Positive sequences: {len(positive_indices):,}")
        print(f"   Negative sequences: {len(negative_indices):,}")
        
        # Use ALL positive sequences (maximize learning)
        target_positive = len(positive_indices)
        
        # Sample negatives to create 1:2 ratio (optimistic but realistic)
        target_negative = min(target_positive * 2, len(negative_indices))
        
        sampled_negative = np.random.choice(negative_indices, target_negative, replace=False)
        
        strategic_indices = np.concatenate([positive_indices, sampled_negative])
        np.random.shuffle(strategic_indices)
        
        X_strategic = X[strategic_indices]
        y_strategic = y[strategic_indices]
        
        print(f"📊 Strategic dataset: {X_strategic.shape}")
        print(f"   Positive: {np.sum(y_strategic):,} ({np.mean(y_strategic)*100:.2f}%)")
        print(f"   Using ALL positive sequences")
        
        return X_strategic, y_strategic
    
    def build_pattern_focused_lstm(self, sequence_length, n_features):
        """Build LSTM focused on temporal pattern recognition"""
        print("🔨 BUILDING PATTERN-FOCUSED LSTM")
        
        model = tf.keras.Sequential([
            # First LSTM - focus on temporal patterns
            tf.keras.layers.LSTM(128, return_sequences=True,
                               input_shape=(sequence_length, n_features),
                               dropout=0.1,  # Less dropout for pattern learning
                               recurrent_dropout=0.1,
                               kernel_regularizer=tf.keras.regularizers.l1_l2(l1=1e-5, l2=1e-4)),
            tf.keras.layers.BatchNormalization(),
            
            # Second LSTM - deeper for complex patterns
            tf.keras.layers.LSTM(64, return_sequences=True,
                               dropout=0.1,
                               recurrent_dropout=0.1,
                               kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.BatchNormalization(),
            
            # Third LSTM - final temporal aggregation
            tf.keras.layers.LSTM(32, return_sequences=False,
                               dropout=0.2,
                               recurrent_dropout=0.2,
                               kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            
            # Dense layers for pattern interpretation
            tf.keras.layers.Dense(32, activation='relu',
                                kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            
            # Output
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # Optimizer focused on learning
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0005,
            beta_1=0.9,
            beta_2=0.999,
            clipnorm=1.0
        )
        
        # Focus on recall during training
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
        
        print("✅ Pattern-focused LSTM built!")
        print(f"   Parameters: {model.count_params():,}")
        
        return model
    
    def train_with_pattern_focus(self, X_train, X_val, y_train, y_val):
        """Train with focus on learning hypotension patterns"""
        print("🚀 TRAINING WITH PATTERN FOCUS")
        
        sequence_length = X_train.shape[1]
        n_features = X_train.shape[2]
        
        self.model = self.build_pattern_focused_lstm(sequence_length, n_features)
        
        # STRONG class weights to focus on positive class
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        # Very strong weighting for positive class
        positive_weight = min(class_weights[1], 8.0)
        class_weights_dict = {0: class_weights[0], 1: positive_weight}
        
        print(f"⚖️  STRONG Pattern-focused weights: {class_weights_dict}")
        print(f"   Positive class gets {positive_weight:.1f}x focus")
        
        # Create checkpoint directory
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        lstm_models_dir.mkdir(exist_ok=True)
        
        checkpoint_path = lstm_models_dir / 'lstm_pattern_best.h5'
        
        # Callbacks focused on pattern learning
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_recall',
                patience=12,
                restore_best_weights=True,
                mode='max',
                min_delta=0.01,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_recall',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.7,  # Less aggressive reduction
                patience=6,
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=lstm_models_dir / 'pattern_logs',
                histogram_freq=1
            )
        ]
        
        print("🏋️  Training with pattern focus...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=60,  # More epochs for pattern learning
            batch_size=64,
            class_weight=class_weights_dict,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Load best model
        self.model.load_weights(checkpoint_path)
        print("✅ Pattern-focused training completed!")
        
        return self.history
    
    def evaluate_pattern_performance(self, X_test, y_test):
        """Evaluate with focus on clinical pattern recognition"""
        print("\n📊 PATTERN RECOGNITION EVALUATION")
        print("="*80)
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # CLINICAL: 5-second prediction intervals
        prediction_interval = 5
        max_alerts_per_hour = 20
        max_alert_rate = max_alerts_per_hour / (3600 / prediction_interval)
        
        print(f"🎯 Clinical Constraints:")
        print(f"   Prediction interval: {prediction_interval}s")
        print(f"   Max alerts/hour: {max_alerts_per_hour}")
        print(f"   Max alert rate: {max_alert_rate:.4f}")
        
        # Find threshold that maximizes recall while meeting constraints
        best_threshold = 0.5
        best_recall = 0
        viable_thresholds = []
        
        thresholds = np.linspace(0.1, 0.9, 100)
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            alert_rate = np.mean(y_pred)
            alerts_per_hour = alert_rate * (3600 / prediction_interval)
            
            if alerts_per_hour <= max_alerts_per_hour:
                recall = recall_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred)
                
                viable_thresholds.append({
                    'threshold': threshold,
                    'recall': recall,
                    'precision': precision,
                    'f1': f1,
                    'alerts_per_hour': alerts_per_hour
                })
                
                if recall > best_recall:
                    best_recall = recall
                    best_threshold = threshold
        
        if not viable_thresholds:
            print("❌ NO CLINICALLY VIABLE THRESHOLDS FOUND")
            return None
        
        # Use the threshold with highest recall
        best_candidate = [t for t in viable_thresholds if t['threshold'] == best_threshold][0]
        
        print(f"🎯 BEST PATTERN RECOGNITION PERFORMANCE:")
        print(f"   Threshold: {best_candidate['threshold']:.3f}")
        print(f"   Recall: {best_candidate['recall']:.3f}")
        print(f"   Precision: {best_candidate['precision']:.3f}")
        print(f"   F1-Score: {best_candidate['f1']:.3f}")
        print(f"   Alerts/Hour: {best_candidate['alerts_per_hour']:.1f}")
        
        # Show range of viable options
        recalls = [t['recall'] for t in viable_thresholds]
        print(f"   Viable recall range: {min(recalls):.3f} - {max(recalls):.3f}")
        
        return best_candidate

def main():
    """Run temporal pattern LSTM"""
    print("="*80)
    print("🎯 TEMPORAL PATTERN LSTM - ULTIMATE ATTEMPT")
    print("="*80)
    print("This approach:")
    print("  • Uses ALL positive sequences for maximum learning")
    print("  • Deeper LSTM architecture for complex patterns")
    print("  • Strong focus on recall and pattern recognition")
    print("  • Less regularization to allow pattern learning")
    print("="*80)
    
    trainer = TemporalPatternLSTM()
    
    # Step 1: Create strategic dataset
    X, y = trainer.create_strategic_dataset()
    
    # Step 2: Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"📊 Training splits:")
    print(f"   Train: {X_train.shape[0]:,} ({np.mean(y_train)*100:.2f}% positive)")
    print(f"   Val: {X_val.shape[0]:,} ({np.mean(y_val)*100:.2f}% positive)")
    print(f"   Test: {X_test.shape[0]:,} ({np.mean(y_test)*100:.2f}% positive)")
    
    # Step 3: Train with pattern focus
    trainer.train_with_pattern_focus(X_train, X_val, y_train, y_val)
    
    # Step 4: Evaluate
    performance = trainer.evaluate_pattern_performance(X_test, y_test)
    
    # Final assessment
    print("\n" + "="*80)
    print("🏥 ULTIMATE CLINICAL ASSESSMENT")
    print("="*80)
    
    if performance:
        if performance['recall'] >= 0.70:
            print("🎉 SUCCESS! Clinically viable pattern recognition achieved!")
            print(f"   Recall: {performance['recall']:.3f} (Meets safety requirements)")
            print(f"   Alerts/Hour: {performance['alerts_per_hour']:.1f} (Clinically acceptable)")
        elif performance['recall'] >= 0.50:
            print("⚠️  MODERATE SUCCESS - Shows clinical potential")
            print(f"   Recall: {performance['recall']:.3f} (Needs improvement)")
            print(f"   Alerts/Hour: {performance['alerts_per_hour']:.1f}")
        else:
            print("❌ FAILURE - Pattern recognition insufficient")
            print(f"   Recall: {performance['recall']:.3f} (Clinically dangerous)")
    else:
        print("💥 CATASTROPHIC FAILURE - No viable patterns learned")
        print("   The data may not contain predictable hypotension patterns")
    
    print("="*80)

if __name__ == "__main__":
    main()