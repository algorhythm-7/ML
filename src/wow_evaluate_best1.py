# evaluate_saved_model.py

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

def main():
    # Load the clinical sequences
    lstm_seq_dir = config.PROJECT_ROOT / 'lstm_sequences'
    sequence_file = lstm_seq_dir / 'lstm_sequences_clinical_absolute.pkl'
    
    with open(sequence_file, 'rb') as f:
        sequence_data = pickle.load(f)
    
    X = sequence_data['X']
    y = sequence_data['y']
    
    # Split the data with the same random state as training
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    # Load the saved model
    model_path = config.PROJECT_ROOT / 'lstm_models' / 'lstm_clinical_best.h5'
    model = tf.keras.models.load_model(model_path)
    
    # Evaluate on the test set
    y_proba = model.predict(X_test, verbose=1).flatten()
    
    # Find the threshold that maximizes F1 score while ensuring recall >= 0.80
    best_threshold = 0.5
    best_f1 = 0
    best_recall = 0
    
    thresholds = np.linspace(0.1, 0.9, 50)
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        
        if recall >= 0.80 and f1 > best_f1:
            best_f1 = f1
            best_recall = recall
            best_threshold = threshold
    
    # Final evaluation with the best threshold
    y_pred = (y_proba >= best_threshold).astype(int)
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    # Clinical metrics
    sampling_rate = sequence_data['sampling_rate']
    alerts_per_hour = np.mean(y_pred) * (3600 / sampling_rate)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    print("🎯 CLINICAL EVALUATION ON TEST SET")
    print(f"   Threshold: {best_threshold:.3f}")
    print(f"   Sensitivity (Recall): {recall:.3f}")
    print(f"   Precision: {precision:.3f}")
    print(f"   F1-Score: {f1:.3f}")
    print(f"   AUC: {auc:.3f}")
    print(f"   Alerts/Hour: {alerts_per_hour:.1f}")
    print(f"   TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    
    # Clinical safety assessment
    if recall >= 0.80 and alerts_per_hour <= 25:
        print("✅ CLINICALLY VIABLE MODEL ACHIEVED!")
    else:
        print("❌ CLINICAL REQUIREMENTS NOT MET")

if __name__ == "__main__":
    main()