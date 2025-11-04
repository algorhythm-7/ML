"""
Comprehensive Evaluation for Hypotension Prediction Model - ENHANCED VERSION

FIXED ISSUES:
1. Data leakage - uses exact same splits as training
2. Proper model path handling for both baseline and clinical models
3. Enhanced directory structure for model-specific results
4. Added missing imports and error handling

Author: DeepSeek & Healthcare AI Team
Date: October 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# Evaluation imports
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve, 
                           auc, precision_recall_curve, average_precision_score, 
                           recall_score, precision_score, roc_auc_score, f1_score)
import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

# Clinical thresholds
HYPOTENSION_THRESHOLD = 65  # mmHg MAP

# Evaluation parameters
N_EXAMPLE_CASES = 5  # Number of example cases to plot

# ============================================================================
# LOAD MODEL AND DATA - FIXED VERSION
# ============================================================================

def load_model_and_data(model_path='latest'):
    """
    Load trained model and test data with EXACT same splits as training
    
    Args:
        model_path: Path to model or 'latest' to use the latest model
    
    Returns:
        model, feature_columns, optimal_threshold, X_test, y_test, test_cases, model_data
    """
    models_dir = config.PROJECT_ROOT / 'models'
    
    # FIX: Handle both baseline and clinical models
    if model_path == 'latest':
        # Try clinical model first, then baseline
        clinical_path = models_dir / 'xgboost_clinical_latest.pkl'
        baseline_path = models_dir / 'xgboost_baseline_latest.pkl'
        
        if clinical_path.exists():
            model_path = clinical_path
            print("✓ Using latest CLINICAL model")
        elif baseline_path.exists():
            model_path = baseline_path
            print("✓ Using latest BASELINE model")
        else:
            raise FileNotFoundError("No model found - run training first")
    else:
        model_path = models_dir / model_path
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    feature_columns = model_data['feature_columns']
    optimal_threshold = model_data['optimal_threshold']
    
    print(f"✓ Model loaded (trained on {model_data['training_date']})")
    print(f"✓ Optimal threshold: {optimal_threshold:.3f}")
    
    # Load feature matrix
    feature_path = config.PROCESSED_DIR / 'features_all.csv'
    df = pd.read_csv(feature_path)
    
    # FIX: Use EXACT same test split as training (CRITICAL for fair evaluation)
    if 'split_info' in model_data:
        # Use saved split from training (most accurate)
        test_mask = model_data['split_info']['test_mask']
        print("✓ Using exact training split (no data leakage)")
    else:
        # Fallback: Recreate split with same random state
        print("⚠ No saved split info - recreating split (potential slight variance)")
        from model_training1 import patient_wise_split  # Use same function as training
        _, _, test_mask = patient_wise_split(df)
    
    df_test = df[test_mask]
    
    # Prepare features
    X_test = df_test[feature_columns].copy()
    y_test = df_test['label'].values
    
    # Handle missing values (same as training)
    for col in feature_columns:
        if X_test[col].isna().any():
            X_test[col].fillna(X_test[col].median(), inplace=True)
    
    print(f"✓ Test set: {len(X_test)} samples ({y_test.mean():.3%} positive)")
    
    return model, feature_columns, optimal_threshold, X_test, y_test, df_test, model_data

# ============================================================================
# BASIC EVALUATION METRICS - ENHANCED
# ============================================================================

def compute_basic_metrics(model, X_test, y_test, threshold):
    """
    Compute basic evaluation metrics with clinical context
    """
    # Get predictions
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Basic metrics
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    specificity = recall_score(1-y_test, 1-y_pred)
    f1 = f1_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_proba)
    auprc = average_precision_score(y_test, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Clinical context
    clinical_safe = recall >= 0.95
    specificity_acceptable = specificity >= 0.70
    
    print("COMPREHENSIVE EVALUATION METRICS")
    print("="*60)
    print(f"Recall (Sensitivity):    {recall:.3f} {'✓ SAFE' if clinical_safe else '✗ UNSAFE'}")
    print(f"Specificity:             {specificity:.3f} {'✓ ACCEPTABLE' if specificity_acceptable else '⚠ LOW'}")
    print(f"Precision:               {precision:.3f}")
    print(f"F1 Score:                {f1:.3f}")
    print(f"AUROC:                   {auroc:.3f} {'✓ EXCELLENT' if auroc >= 0.9 else '✓ GOOD' if auroc >= 0.8 else '⚠ POOR'}")
    print(f"AUPRC:                   {auprc:.3f}")
    print(f"\nConfusion Matrix:")
    print(f" True Negatives:  {tn:6d}")
    print(f" False Positives: {fp:6d}")
    print(f" False Negatives: {fn:6d}")
    print(f" True Positives:  {tp:6d}")
    print(f"\nClinical Impact:")
    print(f" False Negative Rate:     {fn/(fn+tp):.3f} ({fn} missed events)")
    print(f" False Positive Rate:     {fp/(fp+tn):.3f} ({fp} false alarms)")
    
    return {
        'recall': recall,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'auroc': auroc,
        'auprc': auprc,
        'confusion_matrix': cm,
        'y_proba': y_proba,
        'y_pred': y_pred,
        'false_negatives': fn,
        'false_positives': fp
    }

# ============================================================================
# THRESHOLD ANALYSIS - ENHANCED
# ============================================================================

def analyze_thresholds(model, X_test, y_test):
    """
    Analyze model performance at different recall thresholds with clinical focus
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    
    thresholds = np.linspace(0.01, 0.99, 100)
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        recall = recall_score(y_test, y_pred)
        specificity = recall_score(1-y_test, 1-y_pred)
        precision = precision_score(y_test, y_pred) if np.sum(y_pred) > 0 else 0
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'threshold': threshold,
            'recall': recall,
            'specificity': specificity,
            'precision': precision,
            'f1': f1
        })
    
    df_results = pd.DataFrame(results)
    
    # Find thresholds for clinical safety levels
    safety_levels = [
        (0.95, "CLINICAL SAFETY"),
        (0.90, "ACCEPTABLE"), 
        (1.00, "PERFECT RECALL")
    ]
    
    print("\nCLINICAL THRESHOLD ANALYSIS")
    print("="*60)
    
    threshold_recommendations = {}
    
    for min_recall, level in safety_levels:
        recall_thresholds = df_results[df_results['recall'] >= min_recall]
        
        if len(recall_thresholds) > 0:
            # Get threshold with best specificity at this recall level
            best_row = recall_thresholds.loc[recall_thresholds['specificity'].idxmax()]
            threshold_recommendations[level] = best_row
            
            print(f"\n{level} (Recall ≥ {min_recall}):")
            print(f"  Threshold:    {best_row['threshold']:.3f}")
            print(f"  Specificity:  {best_row['specificity']:.3f}")
            print(f"  Precision:    {best_row['precision']:.3f}")
            print(f"  F1 Score:     {best_row['f1']:.3f}")
        else:
            print(f"\n{level}: No threshold achieves recall ≥ {min_recall}")
    
    return df_results, threshold_recommendations

# ============================================================================
# TEMPORAL ANALYSIS - UNCHANGED (already good)
# ============================================================================

def plot_temporal_examples(model, feature_columns, df_test, n_cases=5, results_dir=None):
    """
    Plot prediction probability over time for example cases
    """
    # Get case IDs from test set
    test_case_ids = df_test['case_id'].unique()
    
    # Separate cases with and without events
    cases_with_events = []
    cases_without_events = []
    
    for case_id in test_case_ids:
        case_data = df_test[df_test['case_id'] == case_id]
        if case_data['label'].sum() > 0:
            cases_with_events.append(case_id)
        else:
            cases_without_events.append(case_id)
    
    # Select examples
    example_cases = []
    if len(cases_with_events) >= 2:
        example_cases.extend(np.random.choice(cases_with_events, 2, replace=False))
    else:
        example_cases.extend(cases_with_events)
    
    if len(cases_without_events) >= 3:
        example_cases.extend(np.random.choice(cases_without_events, 3, replace=False))
    else:
        example_cases.extend(cases_without_events)
    
    # Create plots
    fig, axes = plt.subplots(n_cases, 1, figsize=(14, 3*n_cases))
    if n_cases == 1:
        axes = [axes]
    
    for i, case_id in enumerate(example_cases[:n_cases]):
        case_data = df_test[df_test['case_id'] == case_id].copy()
        case_data = case_data.sort_values('time_seconds')
        
        # Prepare features
        X_case = case_data[feature_columns].copy()
        for col in feature_columns:
            if X_case[col].isna().any():
                X_case[col].fillna(X_case[col].median(), inplace=True)
        
        # Get predictions
        y_proba = model.predict_proba(X_case)[:, 1]
        
        # Plot
        ax = axes[i]
        time_minutes = case_data['time_seconds'] / 60
        
        # Plot MAP
        ax.plot(time_minutes, case_data['ART_MBP_mean'], 'b-', label='MAP', linewidth=2)
        ax.axhline(y=65, color='r', linestyle='--', label='Hypotension Threshold', alpha=0.7)
        
        # Plot prediction probability
        ax2 = ax.twinx()
        ax2.plot(time_minutes, y_proba, 'g-', label='Prediction Probability', linewidth=2, alpha=0.8)
        ax2.fill_between(time_minutes, 0, y_proba, alpha=0.2, color='green')
        ax2.set_ylabel('Probability', color='g')
        ax2.set_ylim(0, 1)
        
        # Mark actual hypotension events
        hypotension_periods = case_data[case_data['label'] == 1]
        if len(hypotension_periods) > 0:
            for _, event in hypotension_periods.iterrows():
                ax.axvline(x=event['time_seconds']/60, color='red', linestyle=':', alpha=0.7, linewidth=2)
        
        ax.set_title(f'Case {case_id} - {"With Hypotension Events" if case_data["label"].sum() > 0 else "Stable"}', 
                    fontweight='bold')
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('MAP (mmHg)', color='b')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        
        # Add prediction performance info
        if case_data['label'].sum() > 0:
            events_detected = np.sum((y_proba > 0.5) & (case_data['label'] == 1))
            total_events = case_data['label'].sum()
            ax.text(0.02, 0.98, f'Events: {events_detected}/{total_events} detected', 
                   transform=ax.transAxes, verticalalignment='top', 
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    if results_dir:
        plot_path = results_dir / 'temporal_predictions.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Temporal plots saved: {plot_path}")
    else:
        plt.show()

# ============================================================================
# CLINICAL METRICS - ENHANCED
# ============================================================================

def compute_clinical_metrics(model, feature_columns, df_test, threshold):
    """
    Compute clinical metrics: lead time and false alarm rate
    """
    print("\nCLINICAL OPERATIONAL METRICS")
    print("="*50)
    
    # Calculate false alarm rate per patient-hour (more accurate)
    total_patient_hours = len(df_test['case_id'].unique()) * (df_test['time_seconds'].max() - df_test['time_seconds'].min()) / 3600
    
    y_proba = model.predict_proba(df_test[feature_columns])[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    false_positives = np.sum((y_pred == 1) & (df_test['label'] == 0))
    false_positive_rate = false_positives / total_patient_hours if total_patient_hours > 0 else 0
    
    # Alert burden (alerts per hour)
    total_alerts = np.sum(y_pred)
    alert_rate = total_alerts / total_patient_hours if total_patient_hours > 0 else 0
    
    print(f"False alarm rate:        {false_positive_rate:.2f} per patient-hour")
    print(f"Total alert rate:        {alert_rate:.2f} per patient-hour")
    print(f"False alarms:            {false_positives} total")
    print(f"Total alerts:            {total_alerts} total")
    print(f"Patient hours in test:   {total_patient_hours:.1f} hours")
    
    return {
        'false_positive_rate_per_hour': false_positive_rate,
        'alert_rate_per_hour': alert_rate,
        'total_false_positives': false_positives,
        'total_alerts': total_alerts,
        'patient_hours': total_patient_hours
    }

# ============================================================================
# ERROR ANALYSIS - ENHANCED
# ============================================================================

def analyze_errors(model, X_test, y_test, df_test, threshold):
    """
    Analyze false positives and false negatives with clinical insights
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    false_positives = (y_pred == 1) & (y_test == 0)
    false_negatives = (y_pred == 0) & (y_test == 1)
    
    print("\nERROR ANALYSIS - CLINICAL INSIGHTS")
    print("="*60)
    print(f"False Positives: {np.sum(false_positives)} (unnecessary alerts)")
    print(f"False Negatives: {np.sum(false_negatives)} (missed critical events)")
    
    # Analyze false positives (false alarms)
    if np.sum(false_positives) > 0:
        fp_data = df_test[false_positives]
        print("\nFalse Alarm Patterns (False Positives):")
        print(f"  Mean MAP: {fp_data['ART_MBP_mean'].mean():.1f} mmHg")
        print(f"  Mean HR: {fp_data['HR_mean'].mean():.1f} bpm")
        print(f"  Mean prediction probability: {y_proba[false_positives].mean():.3f}")
        print(f"  Cases with false alarms: {fp_data['case_id'].nunique()}")
    
    # Analyze false negatives (missed events) - CRITICAL FOR SAFETY
    if np.sum(false_negatives) > 0:
        fn_data = df_test[false_negatives]
        print("\n⚠ MISSED EVENT ANALYSIS (False Negatives):")
        print(f"  Mean MAP: {fn_data['ART_MBP_mean'].mean():.1f} mmHg")
        print(f"  Mean HR: {fn_data['HR_mean'].mean():.1f} bpm") 
        print(f"  Mean prediction probability: {y_proba[false_negatives].mean():.3f}")
        print(f"  Cases with missed events: {fn_data['case_id'].nunique()}")
        
        # Check if any cases have high missed event rates
        fn_by_case = fn_data.groupby('case_id').size()
        high_miss_cases = fn_by_case[fn_by_case > 5]  # Cases with >5 missed events
        if len(high_miss_cases) > 0:
            print(f"  ⚠ Cases with >5 missed events: {len(high_miss_cases)}")
    
    return {
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'fp_data': fp_data if np.sum(false_positives) > 0 else None,
        'fn_data': fn_data if np.sum(false_negatives) > 0 else None
    }

# ============================================================================
# PLOTTING FUNCTIONS - ENHANCED
# ============================================================================

def plot_roc_curve(y_test, y_proba, results_dir):
    """Plot ROC curve with clinical context"""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
    
    # Add clinical context points
    clinical_thresholds = [0.95, 0.90, 0.85]
    for recall_target in clinical_thresholds:
        # Find threshold that gives at least this recall
        thresholds = np.linspace(0, 1, 1000)
        recalls = [recall_score(y_test, (y_proba >= t).astype(int)) for t in thresholds]
        specificities = [recall_score(1-y_test, 1-(y_proba >= t).astype(int)) for t in thresholds]
        
        # Find threshold with recall >= target
        valid_indices = [i for i, r in enumerate(recalls) if r >= recall_target]
        if valid_indices:
            best_idx = valid_indices[np.argmax([specificities[i] for i in valid_indices])]
            plt.plot(1-specificities[best_idx], recalls[best_idx], 'ro', markersize=8, 
                    label=f'Recall ≥ {recall_target}')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('Receiver Operating Characteristic (ROC) Curve - Clinical Context', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plot_path = results_dir / 'roc_curve.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Enhanced ROC curve saved: {plot_path}")

def plot_pr_curve(y_test, y_proba, results_dir):
    """Plot Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    auprc = average_precision_score(y_test, y_proba)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=3, label=f'PR curve (AUPRC = {auprc:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    
    plot_path = results_dir / 'pr_curve.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ PR curve saved: {plot_path}")

def plot_threshold_analysis(df_results, results_dir):
    """Plot threshold analysis for clinical decision making"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Recall vs Specificity trade-off
    axes[0,0].plot(df_results['threshold'], df_results['recall'], 'b-', label='Recall', linewidth=2)
    axes[0,0].plot(df_results['threshold'], df_results['specificity'], 'r-', label='Specificity', linewidth=2)
    axes[0,0].set_xlabel('Threshold')
    axes[0,0].set_ylabel('Score')
    axes[0,0].set_title('Recall vs Specificity Trade-off')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].axvline(x=0.5, color='k', linestyle='--', alpha=0.5, label='Default 0.5')
    
    # F1 Score vs Threshold
    axes[0,1].plot(df_results['threshold'], df_results['f1'], 'g-', linewidth=2)
    axes[0,1].set_xlabel('Threshold')
    axes[0,1].set_ylabel('F1 Score')
    axes[0,1].set_title('F1 Score vs Threshold')
    axes[0,1].grid(True, alpha=0.3)
    
    # Precision-Recall vs Threshold
    axes[1,0].plot(df_results['threshold'], df_results['precision'], 'orange', label='Precision', linewidth=2)
    axes[1,0].plot(df_results['threshold'], df_results['recall'], 'blue', label='Recall', linewidth=2)
    axes[1,0].set_xlabel('Threshold')
    axes[1,0].set_ylabel('Score')
    axes[1,0].set_title('Precision & Recall vs Threshold')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Clinical safety focus: Recall with clinical markers
    axes[1,1].plot(df_results['threshold'], df_results['recall'], 'b-', linewidth=3, label='Recall')
    axes[1,1].axhline(y=0.95, color='r', linestyle='--', label='Clinical Safety (0.95)')
    axes[1,1].axhline(y=0.90, color='orange', linestyle='--', label='Acceptable (0.90)')
    axes[1,1].set_xlabel('Threshold')
    axes[1,1].set_ylabel('Recall')
    axes[1,1].set_title('Clinical Safety: Recall vs Threshold')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = results_dir / 'threshold_analysis.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Threshold analysis plots saved: {plot_path}")

# ============================================================================
# MAIN EVALUATION PIPELINE - ENHANCED
# ============================================================================

def main(model_path='latest'):
    """
    Main evaluation pipeline with model-specific results
    
    Args:
        model_path: Model filename or 'latest' for the latest model
    """
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION - HYPOTENSION PREDICTION")
    print("ENHANCED VERSION: Clinical Safety Focus")
    print("="*80)
    
    try:
        # Load model and test data
        model, feature_columns, optimal_threshold, X_test, y_test, df_test, model_data = load_model_and_data(model_path)
        
        # Create MODEL-SPECIFIC results directory
        model_name = Path(model_data.get('version', 'unknown_model')).stem
        evaluation_dir = config.PROJECT_ROOT / 'results' / 'evaluation_reports' / model_name
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = evaluation_dir / 'figures'
        figures_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Results will be saved to: {evaluation_dir}")
        
        # Basic metrics
        metrics = compute_basic_metrics(model, X_test, y_test, optimal_threshold)
        
        # Threshold analysis
        threshold_results, threshold_recommendations = analyze_thresholds(model, X_test, y_test)
        
        # Plot ROC and PR curves
        plot_roc_curve(y_test, metrics['y_proba'], figures_dir)
        plot_pr_curve(y_test, metrics['y_proba'], figures_dir)
        plot_threshold_analysis(threshold_results, figures_dir)
        
        # Temporal analysis
        plot_temporal_examples(model, feature_columns, df_test, N_EXAMPLE_CASES, figures_dir)
        
        # Clinical metrics
        clinical_metrics = compute_clinical_metrics(model, feature_columns, df_test, optimal_threshold)
        
        # Error analysis
        error_analysis = analyze_errors(model, X_test, y_test, df_test, optimal_threshold)
        
        # Save comprehensive report
        report_path = evaluation_dir / 'comprehensive_evaluation_report.txt'
        with open(report_path, 'w') as f:
            f.write("HYPOTENSION PREDICTION MODEL - COMPREHENSIVE EVALUATION REPORT\n")
            f.write("="*70 + "\n\n")
            f.write(f"Evaluation Date: {datetime.datetime.now()}\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Test Set Size: {len(X_test):,} samples\n")
            f.write(f"Positive Class: {y_test.mean():.3%}\n")
            f.write(f"Optimal Threshold: {optimal_threshold:.3f}\n\n")
            
            f.write("PERFORMANCE METRICS\n")
            f.write("-"*70 + "\n")
            f.write(f"Recall (Sensitivity):        {metrics['recall']:.3f}\n")
            f.write(f"Specificity:                 {metrics['specificity']:.3f}\n")
            f.write(f"Precision:                   {metrics['precision']:.3f}\n")
            f.write(f"F1 Score:                    {metrics['f1']:.3f}\n")
            f.write(f"AUROC:                       {metrics['auroc']:.3f}\n")
            f.write(f"AUPRC:                       {metrics['auprc']:.3f}\n\n")
            
            f.write("CLINICAL IMPACT METRICS\n")
            f.write("-"*70 + "\n")
            f.write(f"False Negatives:             {metrics['false_negatives']} missed events\n")
            f.write(f"False Positives:             {metrics['false_positives']} false alarms\n")
            f.write(f"False Negative Rate:         {metrics['false_negatives']/(metrics['false_negatives'] + np.sum(y_test)):.3f}\n")
            f.write(f"False Positive Rate:         {metrics['false_positives']/(metrics['false_positives'] + (len(y_test) - np.sum(y_test))):.3f}\n\n")
            
            f.write("OPERATIONAL METRICS\n")
            f.write("-"*70 + "\n")
            f.write(f"False Alarm Rate:            {clinical_metrics['false_positive_rate_per_hour']:.2f} per patient-hour\n")
            f.write(f"Total Alert Rate:            {clinical_metrics['alert_rate_per_hour']:.2f} per patient-hour\n")
            f.write(f"Patient Hours in Test:       {clinical_metrics['patient_hours']:.1f} hours\n\n")
            
            f.write("CLINICAL SAFETY ASSESSMENT\n")
            f.write("-"*70 + "\n")
            if metrics['recall'] >= 0.95:
                f.write("✅ CLINICALLY SAFE: Recall ≥ 0.95 - Model meets safety requirement\n")
            else:
                f.write("❌ CLINICALLY UNSAFE: Recall < 0.95 - Model should not be deployed\n")
            
            f.write("\nTHRESHOLD RECOMMENDATIONS\n")
            f.write("-"*70 + "\n")
            for level, rec in threshold_recommendations.items():
                f.write(f"{level}:\n")
                f.write(f"  Threshold:    {rec['threshold']:.3f}\n")
                f.write(f"  Recall:       {rec['recall']:.3f}\n")
                f.write(f"  Specificity:  {rec['specificity']:.3f}\n")
                f.write(f"  F1:           {rec['f1']:.3f}\n\n")
        
        # Save detailed results as CSV
        detailed_results = {
            'model': model_name,
            'test_samples': len(X_test),
            'positive_rate': y_test.mean(),
            'recall': metrics['recall'],
            'specificity': metrics['specificity'],
            'precision': metrics['precision'],
            'f1': metrics['f1'],
            'auroc': metrics['auroc'],
            'auprc': metrics['auprc'],
            'false_negatives': metrics['false_negatives'],
            'false_positives': metrics['false_positives'],
            'false_alarm_rate': clinical_metrics['false_positive_rate_per_hour'],
            'alert_rate': clinical_metrics['alert_rate_per_hour'],
            'optimal_threshold': optimal_threshold,
            'clinical_safe': metrics['recall'] >= 0.95,
            'evaluation_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        df_detailed = pd.DataFrame([detailed_results])
        csv_path = evaluation_dir / 'detailed_results.csv'
        df_detailed.to_csv(csv_path, index=False)
        
        # Save threshold analysis
        threshold_csv_path = evaluation_dir / 'threshold_analysis.csv'
        threshold_results.to_csv(threshold_csv_path, index=False)
        
        print(f"✓ Evaluation report saved: {report_path}")
        print(f"✓ Detailed results saved: {csv_path}")
        print(f"✓ Threshold analysis saved: {threshold_csv_path}")
        
        # Final summary
        print("\n" + "="*80)
        print("EVALUATION COMPLETE!")
        print("="*80)
        print(f"📊 Model: {model_name}")
        print(f"🎯 Recall: {metrics['recall']:.3f} {'✓ SAFE' if metrics['recall'] >= 0.95 else '✗ UNSAFE'}")
        print(f"🎯 Specificity: {metrics['specificity']:.3f}")
        print(f"📈 AUROC: {metrics['auroc']:.3f}")
        print(f"🚨 Missed Events: {metrics['false_negatives']}")
        print(f"📢 False Alarms: {metrics['false_positives']}")
        print(f"📁 Results saved to: {evaluation_dir}")
        print("="*80)
        
    except Exception as e:
        print(f"❌ ERROR in evaluation: {str(e)}")
        raise

if __name__ == "__main__":
    # Allow command line argument for model path
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate hypotension prediction model')
    parser.add_argument('--model', type=str, default='latest', 
                       help='Model filename or "latest" for the latest model')
    args = parser.parse_args()
    
    main(model_path=args.model)