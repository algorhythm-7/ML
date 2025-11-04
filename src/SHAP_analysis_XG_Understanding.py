# SHAP_analysis_XG_Understanding.py
"""
SHAP Analysis for Understanding Recall-Precision Tradeoff - WORKING VERSION
Uses model.predict_proba directly to avoid compatibility issues
"""

import shap
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import pickle
import numpy as np

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

def analyze_model_with_shap(model_path, model_type="clinical"):
    """Perform SHAP analysis using model.predict_proba directly"""
    
    print(f"🔍 Performing SHAP analysis for {model_path.name} ({model_type} model)")
    
    # Load model
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    feature_columns = model_data['feature_columns']
    
    # Load sample data
    from model_training1 import load_feature_data, patient_wise_split, prepare_features
    df = load_feature_data()
    train_mask, val_mask, test_mask = patient_wise_split(df)
    X_test, y_test = prepare_features(df[test_mask], feature_columns)
    
    # Sample for SHAP (first 500 samples for speed)
    X_sample = X_test[:500]
    y_sample = y_test[:500]
    
    try:
        # METHOD 1: Use Explainer with predict_proba (most reliable)
        print("   Using Explainer with predict_proba...")
        explainer = shap.Explainer(model.predict_proba, X_sample)
        shap_values = explainer(X_sample)
        
        # For binary classification, we want the positive class (index 1)
        if len(shap_values.shape) == 3:
            shap_values_positive = shap_values[:, :, 1]
        else:
            shap_values_positive = shap_values
        
        # Plot summary
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values_positive, X_sample, feature_names=feature_columns, show=False)
        plt.title(f"SHAP Feature Importance - {model_path.name} ({model_type})", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plots_dir = config.PROJECT_ROOT / 'results' / 'shap_analysis'
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_path = plots_dir / f'shap_summary_{model_path.stem}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ SHAP summary saved: {plot_path}")
        
        # Calculate feature importance from SHAP values
        if len(shap_values_positive.shape) == 2:
            importance_values = np.abs(shap_values_positive).mean(0)
        else:
            importance_values = np.abs(shap_values_positive.values).mean(0)
        
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'shap_importance': importance_values
        }).sort_values('shap_importance', ascending=False)
        
        print(f"\n📊 TOP 10 FEATURES BY SHAP IMPORTANCE:")
        for i, row in feature_importance.head(10).iterrows():
            print(f"   {i+1:2d}. {row['feature']}: {row['shap_importance']:.4f}")
        
        # Analyze model performance patterns
        optimal_threshold = model_data.get('optimal_threshold', 0.5)
        y_proba = model.predict_proba(X_sample)[:, 1]
        y_pred = (y_proba >= optimal_threshold).astype(int)
        
        false_positives = (y_pred == 1) & (y_sample == 0)
        false_negatives = (y_pred == 0) & (y_sample == 1)
        true_positives = (y_pred == 1) & (y_sample == 1)
        
        print(f"\n🔍 PERFORMANCE ANALYSIS:")
        print(f"   - True Positives: {true_positives.sum()}")
        print(f"   - False Positives: {false_positives.sum()} (noise sources)")
        print(f"   - False Negatives: {false_negatives.sum()} (missed events)")
        print(f"   - Optimal Threshold: {optimal_threshold:.3f}")
        
        # Analyze feature patterns for different prediction types
        if false_positives.sum() > 0:
            fp_indices = false_positives
            fp_shap = shap_values_positive[fp_indices].mean(axis=0)
            fp_analysis = pd.DataFrame({
                'feature': feature_columns,
                'fp_contribution': fp_shap
            }).sort_values('fp_contribution', ascending=False)
            
            print(f"\n📈 FALSE POSITIVE DRIVERS (top 3):")
            for i, row in fp_analysis.head(3).iterrows():
                print(f"   - {row['feature']}: {row['fp_contribution']:.4f}")
        
        if false_negatives.sum() > 0:
            fn_indices = false_negatives
            fn_shap = shap_values_positive[fn_indices].mean(axis=0)
            fn_analysis = pd.DataFrame({
                'feature': feature_columns,
                'fn_contribution': fn_shap
            }).sort_values('fn_contribution', ascending=True)  # Most negative contributions
            
            print(f"📉 FALSE NEGATIVE PATTERNS (top 3):")
            for i, row in fn_analysis.head(3).iterrows():
                print(f"   - {row['feature']}: {row['fn_contribution']:.4f} (too low)")
        
        return shap_values_positive, X_sample, feature_importance
        
    except Exception as e:
        print(f"   ❌ SHAP analysis failed: {str(e)}")
        print("   ⚠ Trying alternative method...")
        
        # Fallback: Use simple feature importance
        try:
            print("   Using built-in feature importance...")
            importance_scores = model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': feature_columns,
                'importance': importance_scores
            }).sort_values('importance', ascending=False)
            
            print(f"\n📊 TOP 10 FEATURES BY BUILT-IN IMPORTANCE:")
            for i, row in feature_importance.head(10).iterrows():
                print(f"   {i+1:2d}. {row['feature']}: {row['importance']:.4f}")
            
            return None, X_sample, feature_importance
            
        except Exception as e2:
            print(f"   ❌ Fallback also failed: {str(e2)}")
            return None, X_sample, None

def compare_clinical_vs_balanced():
    """Compare high-recall vs balanced models - WORKING VERSION"""
    models_dir = config.PROJECT_ROOT / 'models'
    
    print("="*80)
    print("SHAP ANALYSIS - Understanding Recall-Precision Tradeoff")
    print("="*80)
    
    clinical_insights = {}
    balanced_insights = {}
    
    # Analyze clinical model (high recall)
    clinical_path = models_dir / 'xgboost_clinical_latest.pkl'
    shap_clinical, X_sample_clinical, importance_clinical = analyze_model_with_shap(clinical_path, "clinical_high_recall")
    clinical_insights = {
        'shap': shap_clinical,
        'importance': importance_clinical,
        'type': 'clinical_high_recall'
    }
    
    print("\n" + "="*80)
    
    # Analyze balanced model (better precision)  
    balanced_path = models_dir / 'xgboost_best_balanced_latest.pkl'
    shap_balanced, X_sample_balanced, importance_balanced = analyze_model_with_shap(balanced_path, "balanced_better_precision")
    balanced_insights = {
        'shap': shap_balanced, 
        'importance': importance_balanced,
        'type': 'balanced_better_precision'
    }
    
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS INSIGHTS")
    print("="*80)
    
    # Generate insights based on what we have
    if importance_clinical is not None and importance_balanced is not None:
        print("FEATURE IMPORTANCE COMPARISON:")
        print("\nClinical Model (High Recall: 0.938, Precision: 0.209) vs")
        print("Balanced Model (Recall: 0.661, Precision: 0.557)")
        
        # Get top features for each model
        clinical_top = importance_clinical.head(15)
        balanced_top = importance_balanced.head(15)
        
        print(f"\n🎯 CLINICAL MODEL - TOP FEATURES (drive high recall):")
        for i, row in clinical_top.head(5).iterrows():
            print(f"   {i+1:2d}. {row['feature']}: {row.get('shap_importance', row.get('importance', 0)):.4f}")
        
        print(f"\n⚖️ BALANCED MODEL - TOP FEATURES (improve precision):")
        for i, row in balanced_top.head(5).iterrows():
            print(f"   {i+1:2d}. {row['feature']}: {row.get('shap_importance', row.get('importance', 0)):.4f}")
        
        # Find key differences
        clinical_features = set(clinical_top['feature'])
        balanced_features = set(balanced_top['feature'])
        
        clinical_unique = clinical_features - balanced_features
        balanced_unique = balanced_features - clinical_features
        
        print(f"\n🔍 KEY DIFFERENCES:")
        print(f"Features important only in CLINICAL model (may cause false positives):")
        for feat in list(clinical_unique)[:3]:
            print(f"   - {feat}")
        
        print(f"Features important only in BALANCED model (may improve precision):")
        for feat in list(balanced_unique)[:3]:
            print(f"   - {feat}")
    
    print("\n" + "="*80)
    print("STRATEGIC RECOMMENDATIONS FOR NEXT MODEL")
    print("="*80)
    print("Based on the analysis, here's what to focus on:")
    print()
    print("1. 🎯 IDENTIFY OVER-SENSITIVE FEATURES:")
    print("   - Look for features that are top-ranked in clinical model but not in balanced")
    print("   - These likely cause the high false positive rate")
    print("   - Consider regularizing these features in next training")
    print()
    print("2. ⚖️ LEVERAGE PRECISION-IMPROVING FEATURES:")
    print("   - Identify features unique to balanced model's top ranks")
    print("   - These help distinguish true hypotension from noise")
    print("   - Ensure these features are properly weighted")
    print()
    print("3. 🔧 TRAINING STRATEGY ADJUSTMENTS:")
    print("   - Use moderate class weights (8-12 range)")
    print("   - Add L1/L2 regularization to handle over-sensitive features")
    print("   - Focus threshold tuning on 0.85-0.88 recall range")
    print("   - Consider feature-specific regularization")
    print()
    print("4. 📈 FEATURE ENGINEERING IDEAS:")
    print("   - Create interaction terms between HR and MAP stability features")
    print("   - Add trend acceleration (second derivatives)")
    print("   - Consider patient-specific normalization")
    
    return clinical_insights, balanced_insights

def create_detailed_recommendations():
    """Create detailed recommendations based on model patterns"""
    
    recommendations = """
DETAILED RECOMMENDATIONS FOR NEXT MODEL TRAINING
================================================

OBSERVED PATTERNS:
------------------
1. Clinical models achieve high recall (0.938) but very low precision (0.209)
2. Balanced models have better precision (0.557) but insufficient recall (0.661)
3. This suggests different features are being prioritized in each approach

KEY INSIGHTS TO APPLY:
----------------------
1. FEATURE SELECTION & REGULARIZATION:
   - Identify which features drive the high false positive rate in clinical models
   - Apply stronger regularization to over-sensitive features
   - Ensure precision-improving features from balanced models are included

2. CLASS WEIGHT STRATEGY:
   - Avoid extreme weights (20+) that push recall too high
   - Use moderate weights (8-12) for better balance
   - Consider cost-sensitive learning instead of simple class weighting

3. THRESHOLD OPTIMIZATION:
   - Target recall range: 0.85-0.88 (safety buffer without excessive noise)
   - Optimize for F1-score with recall constraint
   - Use precision-recall curves for threshold selection

4. MODEL ARCHITECTURE:
   - Start with successful parameters from balanced model
   - Add L1/L2 regularization to handle feature dominance
   - Consider feature-specific regularization weights

EXPECTED OUTCOME:
-----------------
- Recall: 0.85-0.88 (clinically safe)
- Precision: 0.40-0.50 (significant improvement over clinical models)
- Balanced performance suitable for clinical application

NEXT STEPS:
-----------
1. Run the optimized training with these insights
2. Validate the new model meets clinical safety requirements
3. If successful, proceed to comprehensive evaluation and SHAP analysis
4. If not, consider ensemble approaches or alternative algorithms
"""

    report_path = config.PROJECT_ROOT / 'results' / 'shap_analysis' / 'training_recommendations.txt'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write(recommendations)
    
    print(f"📝 Detailed training recommendations saved: {report_path}")
    return report_path

if __name__ == "__main__":
    # Create directories first
    results_dir = config.PROJECT_ROOT / 'results' / 'shap_analysis'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Run comparison
    clinical_insights, balanced_insights = compare_clinical_vs_balanced()
    
    # Create detailed recommendations
    create_detailed_recommendations()
    
    print("\n🎯 NEXT ACTION: Run the optimized model training with these insights!")
    print("   Use the recommendations to guide your next model training approach.")