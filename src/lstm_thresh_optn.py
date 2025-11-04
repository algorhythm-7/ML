# clinical_threshold_optimizer.py
"""
CLINICAL THRESHOLD OPTIMIZATION - Balance safety with practicality
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def optimize_for_clinical_use():
    """Find the optimal threshold for clinical deployment"""
    print("🎯 CLINICAL THRESHOLD OPTIMIZATION")
    print("="*80)
    
    # Load the trained model and test data
    lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
    model_files = list(lstm_models_dir.glob('lstm_balanced_best.h5'))
    
    if not model_files:
        print("❌ No trained model found!")
        return
    
    # Load model
    import tensorflow as tf
    model = tf.keras.models.load_model(model_files[0])
    
    # Load test data (you might need to regenerate this)
    lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
    sequence_file = lstm_seq_dir / 'lstm_sequences_gap_aware.pkl'
    
    with open(sequence_file, 'rb') as f:
        seq_data = pickle.load(f)
    
    # For demonstration, we'll use a sample - in practice, use your test set
    X = seq_data['X']
    y = seq_data['y']
    
    # Sample for quick evaluation
    sample_size = min(100000, len(X))
    indices = np.random.choice(len(X), size=sample_size, replace=False)
    X_sample = X[indices]
    y_sample = y[indices]
    
    print(f"📊 Evaluating on {len(X_sample):,} samples...")
    
    # Get predictions
    y_proba = model.predict(X_sample, verbose=0).flatten()
    
    # Clinical constraint: Target ≤20 alerts/hour
    sampling_rate = 1  # second
    max_alerts_per_hour = 20
    max_alert_rate = max_alerts_per_hour / (3600 / sampling_rate)  # Convert to probability
    
    print(f"🎯 Clinical Target: ≤{max_alerts_per_hour} alerts/hour")
    print(f"   Maximum alert rate: {max_alert_rate:.4f}")
    
    # Find thresholds that meet clinical constraints
    thresholds = np.linspace(0.5, 0.99, 100)
    clinical_candidates = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        alert_rate = np.mean(y_pred)
        alerts_per_hour = alert_rate * (3600 / sampling_rate)
        
        if alerts_per_hour <= max_alerts_per_hour:
            recall = recall_score(y_sample, y_pred)
            precision = precision_score(y_sample, y_pred, zero_division=0)
            f1 = f1_score(y_sample, y_pred)
            
            clinical_candidates.append({
                'threshold': threshold,
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'alerts_per_hour': alerts_per_hour,
                'alert_rate': alert_rate
            })
    
    if not clinical_candidates:
        print("❌ No thresholds meet clinical alert rate constraint!")
        print("   Model is too sensitive - needs retraining")
        return
    
    # Find best clinical threshold
    best_candidate = max(clinical_candidates, key=lambda x: x['recall'])
    
    print(f"\n🎯 BEST CLINICAL THRESHOLD:")
    print(f"   Threshold: {best_candidate['threshold']:.3f}")
    print(f"   Recall: {best_candidate['recall']:.3f}")
    print(f"   Precision: {best_candidate['precision']:.3f}")
    print(f"   Alerts/Hour: {best_candidate['alerts_per_hour']:.1f}")
    print(f"   Alert Rate: {best_candidate['alert_rate']:.4f}")
    
    # Compare with current performance
    current_threshold = 0.476
    y_pred_current = (y_proba >= current_threshold).astype(int)
    current_alerts = np.mean(y_pred_current) * (3600 / sampling_rate)
    
    print(f"\n📊 COMPARISON WITH CURRENT:")
    print(f"   Current threshold: {current_threshold:.3f}")
    print(f"   Current alerts/hour: {current_alerts:.1f}")
    print(f"   Clinical threshold: {best_candidate['threshold']:.3f}")
    print(f"   Clinical alerts/hour: {best_candidate['alerts_per_hour']:.1f}")
    print(f"   Reduction: {current_alerts - best_candidate['alerts_per_hour']:.1f} alerts/hour")
    
    return best_candidate

def retrain_for_better_specificity():
    """
    Strategy to retrain model with better specificity
    """
    print("\n" + "="*80)
    print("🔄 RETRAINING STRATEGY FOR BETTER SPECIFICITY")
    print("="*80)
    
    print("1. 🎯 TARGET: Recall ≥0.80, Alerts/Hour ≤20")
    print("2. 🔧 APPROACH: More conservative class balancing")
    print("3. 📊 STRATEGY: 1:3 positive:negative ratio (instead of 1:2)")
    print("4. 🏋️  TRAINING: Stronger regularization")
    
    print("\nKey changes needed:")
    print("   • Reduce positive class weight from 10x to 5-7x")
    print("   • Increase dropout rates further")
    print("   • Use 1:3 class ratio in balanced dataset")
    print("   • Monitor specificity during training")

def create_clinical_training_script():
    """Create the next iteration training script"""
    script_content = '''
# lstm_training_clinical_v1.py
"""
CLINICAL V1 TRAINING - Optimized for realistic alert rates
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

class ClinicalLSTMTrainer:
    """
    LSTM training optimized for clinical deployment
    """
    
    def __init__(self):
        self.sequence_data = None
        self.model = None
        self.history = None
        
    def load_and_create_clinical_dataset(self):
        """Create dataset optimized for clinical practicality"""
        lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
        sequence_file = lstm_seq_dir / 'lstm_sequences_gap_aware.pkl'
        
        if not sequence_file.exists():
            print("❌ No sequence file found!")
            return False
            
        print("📂 Loading sequences for clinical training...")
        with open(sequence_file, 'rb') as f:
            self.sequence_data = pickle.load(f)
        
        X = self.sequence_data['X']
        y = self.sequence_data['y']
        
        print(f"📊 Original data: {X.shape[0]:,} sequences, {np.mean(y)*100:.2f}% positive")
        
        # CLINICAL: Use 1:3 ratio (more conservative)
        positive_indices = np.where(y == 1)[0]
        negative_indices = np.where(y == 0)[0]
        
        target_positive = min(80000, len(positive_indices))  # Slightly fewer positives
        target_negative = target_positive * 3  # 1:3 ratio
        
        sampled_positive = np.random.choice(positive_indices, size=target_positive, replace=False)
        sampled_negative = np.random.choice(negative_indices, size=target_negative, replace=False)
        
        balanced_indices = np.concatenate([sampled_positive, sampled_negative])
        np.random.shuffle(balanced_indices)
        
        X_balanced = X[balanced_indices]
        y_balanced = y[balanced_indices]
        
        print(f"📊 Clinical dataset: {len(X_balanced):,} sequences")
        print(f"   Positive: {np.sum(y_balanced):,} ({np.mean(y_balanced)*100:.2f}%)")
        print(f"   Negative: {len(y_balanced) - np.sum(y_balanced):,}")
        print(f"   Ratio: 1:{int(target_negative/target_positive)}")
        
        self.sequence_data['X_balanced'] = X_balanced
        self.sequence_data['y_balanced'] = y_balanced
        
        return True
    
    def build_clinical_model(self):
        """Build model with clinical optimization"""
        sequence_length = self.sequence_data['sequence_length']
        n_features = len(self.sequence_data['feature_columns'])
        
        model = tf.keras.Sequential([
            # More conservative architecture
            tf.keras.layers.LSTM(64, return_sequences=True,
                               input_shape=(sequence_length, n_features),
                               dropout=0.4,  # Higher dropout
                               recurrent_dropout=0.4),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.LSTM(32, return_sequences=False,
                               dropout=0.4,
                               recurrent_dropout=0.4),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),  # Higher dropout
            
            # Simpler dense layers
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.4),
            
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # Conservative optimizer
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0005,  # Lower learning rate
            clipnorm=1.0
        )
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', 'auc']
        )
        
        print("✅ Clinical model built!")
        return model
    
    def train_with_clinical_focus(self, X_train, X_val, y_train, y_val):
        """Train with clinical objectives"""
        print("🚀 Starting clinical training...")
        
        self.model = self.build_clinical_model()
        
        # CLINICAL: More conservative class weights
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        positive_weight = min(class_weights[1], 7.0)  # Reduced from 10 to 7
        class_weights_dict = {0: class_weights[0], 1: positive_weight}
        
        print(f"⚖️  CLINICAL Class weights: {class_weights_dict}")
        
        # Create checkpoint directory
        lstm_models_dir = config.PROJECT_ROOT / 'lstm_models'
        lstm_models_dir.mkdir(exist_ok=True)
        
        checkpoint_path = lstm_models_dir / 'lstm_clinical_best.h5'
        
        # CLINICAL: Monitor both recall and precision
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_recall',
                patience=15,  # More patience
                restore_best_weights=True,
                mode='max',
                min_delta=0.005,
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
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print("🏋️  Clinical training started...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=64,
            class_weight=class_weights_dict,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        self.model.load_weights(checkpoint_path)
        print("✅ Clinical training completed!")
        
        return self.history
    
    def evaluate_clinical_deployment(self, X_test, y_test):
        """Evaluate for clinical deployment readiness"""
        print("\\n📊 CLINICAL DEPLOYMENT EVALUATION")
        print("="*60)
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # CLINICAL: Find threshold that meets both safety and practicality
        thresholds = np.linspace(0.1, 0.9, 100)
        clinical_candidates = []
        
        sampling_rate = self.sequence_data['sampling_rate']
        max_alerts_per_hour = 20
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            alerts_per_hour = np.mean(y_pred) * (3600 / sampling_rate)
            
            if alerts_per_hour <= max_alerts_per_hour:
                recall = recall_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred)
                
                clinical_candidates.append({
                    'threshold': threshold,
                    'recall': recall,
                    'precision': precision,
                    'f1': f1,
                    'alerts_per_hour': alerts_per_hour
                })
        
        if not clinical_candidates:
            print("❌ No clinically viable thresholds found!")
            return None
        
        # Choose best clinical threshold (prioritize recall ≥0.80)
        best_candidate = None
        for candidate in sorted(clinical_candidates, key=lambda x: x['recall'], reverse=True):
            if candidate['recall'] >= 0.80:
                best_candidate = candidate
                break
        
        if not best_candidate:
            best_candidate = max(clinical_candidates, key=lambda x: x['recall'])
        
        print("🎯 CLINICAL DEPLOYMENT READINESS:")
        print(f"   Threshold: {best_candidate['threshold']:.3f}")
        print(f"   Recall: {best_candidate['recall']:.3f}")
        print(f"   Precision: {best_candidate['precision']:.3f}")
        print(f"   Alerts/Hour: {best_candidate['alerts_per_hour']:.1f}")
        
        # Clinical assessment
        if best_candidate['recall'] >= 0.80 and best_candidate['alerts_per_hour'] <= 20:
            print("✅ CLINICALLY VIABLE - Ready for consideration!")
        else:
            print("⚠️  CLINICALLY MARGINAL - Needs improvement")
        
        return best_candidate

def main():
    """Run clinical training"""
    print("="*80)
    print("🎯 CLINICAL LSTM TRAINING V1")
    print("="*80)
    
    trainer = ClinicalLSTMTrainer()
    
    if not trainer.load_and_create_clinical_dataset():
        return
    
    X_train, X_val, X_test, y_train, y_val, y_test = train_test_split(
        trainer.sequence_data['X_balanced'], 
        trainer.sequence_data['y_balanced'],
        test_size=0.3, 
        random_state=42, 
        stratify=trainer.sequence_data['y_balanced']
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_val, y_val, test_size=0.5, random_state=42, stratify=y_val
    )
    
    trainer.train_with_clinical_focus(X_train, X_val, y_train, y_val)
    performance = trainer.evaluate_clinical_deployment(X_test, y_test)
    
    if performance and performance['recall'] >= 0.80:
        print("\\n🎉 SUCCESS! Clinically viable model achieved!")
    else:
        print("\\n🔧 Model needs further tuning")

if __name__ == "__main__":
    main()
'''
    
    # Save the script
    script_path = config.PROJECT_ROOT / 'src' / 'lstm_training_clinical_v1.py'
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"💾 Clinical training script created: {script_path}")
    return script_path

if __name__ == "__main__":
    # Step 1: Find current clinical threshold
    best_threshold = optimize_for_clinical_use()
    
    # Step 2: Show retraining strategy
    retrain_for_better_specificity()
    
    # Step 3: Create improved training script
    script_path = create_clinical_training_script()
    
    print(f"\n🎯 NEXT STEPS:")
    print(f"1. Run: python {script_path}")
    print(f"2. Target: Recall ≥0.80, Alerts/Hour ≤20")
    print(f"3. Approach: More conservative balancing and regularization")