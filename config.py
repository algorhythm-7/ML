"""
Configuration file for VitalDB Hypotension Prediction Project

This file contains all project-wide settings, paths, and clinical parameters.
Centralizing configuration ensures reproducibility and makes it easy to adjust
parameters for different surgical types or clinical definitions.
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Root directory of the project
PROJECT_ROOT = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = PROJECT_ROOT / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
REAL_TIME_MODELS_DIR = PROJECT_ROOT / "real_time_models"
STREAMING_FEATURES_DIR = PROJECT_ROOT / "streaming_features"
VALIDATION_REPORTS_DIR = PROJECT_ROOT / "validation_reports"
DOCUMENTATION_DIR = PROJECT_ROOT / "documentation"
REAL_TIME_SIMULATIONS_DIR = PROJECT_ROOT / "real_time_simulations"

# Real-time model parameters
REAL_TIME_PREDICTION_HORIZON = 3  # t+3 minutes
REAL_TIME_WINDOW_SIZE = 10  # minutes for feature calculations
MIN_SAMPLES_FOR_PREDICTION = 5

# Ensure all directories exist
for directory in [DATA_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, 
                  REAL_TIME_MODELS_DIR, STREAMING_FEATURES_DIR, 
                  VALIDATION_REPORTS_DIR, DOCUMENTATION_DIR, 
                  REAL_TIME_SIMULATIONS_DIR]:
    directory.mkdir(exist_ok=True)

# ============================================================================
# CLINICAL PARAMETERS
# ============================================================================

# Hypotension Definition (standard clinical threshold)
# Based on: Walsh et al., Anesthesiology 2013
# "Relationship between intraoperative mean arterial pressure and clinical outcomes"
HYPOTENSION_MAP_THRESHOLD = 65  # mmHg (Mean Arterial Pressure)
HYPOTENSION_DURATION_THRESHOLD = 60  # seconds (sustained for at least 1 minute)

# Alternative definitions (can be toggled for sensitivity analysis)
HYPOTENSION_SEVERE_THRESHOLD = 55  # mmHg (severe hypotension)
HYPOTENSION_SBP_THRESHOLD = 90    # mmHg (Systolic BP alternative definition)

# Prediction Window
PREDICTION_LEAD_TIME_MIN = 60   # seconds (1 minute ahead)
PREDICTION_LEAD_TIME_MAX = 180  # seconds (3 minutes ahead)
PREDICTION_LEAD_TIME_DEFAULT = 120  # seconds (2 minutes - our primary target)

# ============================================================================
# DATA PROCESSING PARAMETERS
# ============================================================================

# Sampling and Resampling
ORIGINAL_SAMPLING_RATE = 2  # seconds (VitalDB typical resolution)
TARGET_SAMPLING_RATE = 5    # seconds (resample for computational efficiency)

# Feature Engineering Windows
ROLLING_WINDOW_SIZES = [30, 60, 120, 300]  # seconds (for moving averages, std dev)

# Missing Data Tolerance
MAX_MISSING_PERCENT = 30  # Exclude cases with >30% missing vital signs
MAX_INTERPOLATION_GAP = 60  # seconds (don't interpolate gaps longer than this)

# ============================================================================
# VITAL SIGN PARAMETERS
# ============================================================================

# VitalDB track names for key vital signs
VITAL_TRACKS = {
    'arterial_bp_systolic': 'Solar8000/ART_SBP',
    'arterial_bp_diastolic': 'Solar8000/ART_DBP',
    'arterial_bp_mean': 'Solar8000/ART_MBP',
    'heart_rate': 'Solar8000/HR',
    'spo2': 'Solar8000/SpO2',
    'etco2': 'Solar8000/ETCO2',  # End-tidal CO2
}

# Physiologically plausible ranges (for outlier detection)
VITAL_RANGES = {
    'arterial_bp_systolic': (50, 250),
    'arterial_bp_diastolic': (20, 150),
    'arterial_bp_mean': (30, 180),
    'heart_rate': (30, 200),
    'spo2': (50, 100),
    'etco2': (10, 60),
}

# ============================================================================
# SURGERY TYPE FILTERS
# ============================================================================

# Target surgery types (initial focus)
SURGERY_TYPES = [
    'Hepatic resection',
    'Hepatectomy',
    'Colorectal',
    'Pancreaticoduodenectomy',
    'Pancreatectomy',
]

# Minimum surgery duration (exclude very short procedures)
MIN_SURGERY_DURATION = 60  # minutes

# ============================================================================
# MACHINE LEARNING PARAMETERS
# ============================================================================

# Train/Test Split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2  # From training set
RANDOM_STATE = 42  # For reproducibility

# Cross-validation
CV_FOLDS = 5

# Class Imbalance Handling
# Hypotension events are rare (~10-30% of surgery time)
# Options: 'scale_pos_weight', 'smote', 'class_weight'
IMBALANCE_STRATEGY = 'scale_pos_weight'

# XGBoost Parameters (CPU-optimized)
XGBOOST_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': ['auc', 'logloss'],
    'tree_method': 'hist',  # Faster on CPU
    'n_jobs': -1,  # Use all available cores
    'random_state': RANDOM_STATE,
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
}

# ============================================================================
# CLINICAL SAFETY THRESHOLDS
# ============================================================================

# Model performance requirements for clinical deployment
MIN_RECALL = 0.95  # MUST detect 95%+ of hypotensive events (minimize false negatives)
MAX_FALSE_POSITIVE_RATE = 0.3  # Target <30% false positive rate
MIN_LEAD_TIME = 60  # Minimum average warning time (seconds)
MAX_ALERTS_PER_HOUR = 10  # Clinical acceptability threshold for alert fatigue

# ============================================================================
# EXPLAINABILITY SETTINGS
# ============================================================================

# SHAP parameters
SHAP_SAMPLE_SIZE = 100  # Number of background samples for SHAP explanations
SHAP_TOP_FEATURES = 10  # Show top N features in summary plots

# ============================================================================
# LOGGING AND REPRODUCIBILITY
# ============================================================================

# Random seeds for reproducibility
import random
import numpy as np

def set_seeds(seed=RANDOM_STATE):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Note: No torch/tensorflow seeds needed for CPU-only XGBoost

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ============================================================================
# DISPLAY SETTINGS
# ============================================================================

# For Jupyter notebooks and matplotlib
FIGURE_DPI = 300
FIGURE_SIZE = (10, 6)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# ============================================================================
# CLINICAL METADATA
# ============================================================================

# Patient inclusion criteria
MIN_AGE = 18  # Adult patients only
MAX_AGE = 100

# Exclusion criteria flags
EXCLUDE_CARDIAC_SURGERY = True  # This project focuses on noncardiac surgeries
EXCLUDE_EMERGENCY_CASES = False  # Include emergency cases for now

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_results_subdir(name):
    """Create and return a subdirectory in results/"""
    subdir = RESULTS_DIR / name
    subdir.mkdir(exist_ok=True)
    return subdir

def print_config():
    """Print current configuration for logging purposes"""
    print("="*80)
    print("VitalDB Hypotension Prediction - Configuration")
    print("="*80)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Hypotension Threshold: MAP < {HYPOTENSION_MAP_THRESHOLD} mmHg for {HYPOTENSION_DURATION_THRESHOLD}s")
    print(f"Prediction Lead Time: {PREDICTION_LEAD_TIME_DEFAULT}s")
    print(f"Target Sampling Rate: {TARGET_SAMPLING_RATE}s")
    print(f"Clinical Safety: Recall ≥ {MIN_RECALL}, FPR ≤ {MAX_FALSE_POSITIVE_RATE}")
    print("="*80)

if __name__ == "__main__":
    print_config()

