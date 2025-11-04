# Source Code Directory

This directory contains all Python modules for the VitalDB Hypotension Prediction pipeline.

## 📁 Modules

### ✅ Implemented

**`data_downloader.py`** - Download and validate VitalDB cases
- Filters for target surgery types (hepatic, colorectal, pancreatic)
- Downloads 4 required vital sign tracks (ART, HR, SpO2, ETCO2)
- Validates data quality (<20% missing, physiologically plausible)
- Outputs: CSV files per case + metadata file

**Usage:**
```bash
python src/data_downloader.py
```

---

### 🚧 To Be Implemented

**`preprocessing.py`** - Clean and preprocess vital signs
- Handle missing data (interpolation, forward fill)
- Remove artifacts and outliers
- Resample to consistent intervals
- Normalize/standardize values

**`labeling.py`** - Create hypotension event labels
- Detect sustained hypotension (MAP < 65 mmHg for ≥1 min)
- Create prediction windows (1-3 min ahead)
- Generate binary labels for ML

**`feature_engineering.py`** - Generate predictive features
- Rolling statistics (mean, std, slope, min, max)
- Trend features (increasing/decreasing patterns)
- Variability measures
- Cross-signal features (HR-BP relationships)

**`model_training.py`** - Train ML models
- XGBoost baseline
- LSTM for temporal patterns
- Hyperparameter optimization
- Cross-validation

**`evaluation.py`** - Clinical safety metrics
- Sensitivity/Specificity
- PPV/NPV
- Lead time analysis
- Alert rate calculation
- Confusion matrices

**`explainability.py`** - SHAP analysis
- Generate SHAP values for predictions
- Feature importance plots
- Individual prediction explanations
- Clinical interpretation

---

## 🔧 Development Workflow

1. **Download Data** (current step)
   ```bash
   python src/data_downloader.py
   ```

2. **Preprocess** (next)
   ```bash
   python src/preprocessing.py
   ```

3. **Label Events**
   ```bash
   python src/labeling.py
   ```

4. **Engineer Features**
   ```bash
   python src/feature_engineering.py
   ```

5. **Train Models**
   ```bash
   python src/model_training.py
   ```

6. **Evaluate**
   ```bash
   python src/evaluation.py
   ```

7. **Explain**
   ```bash
   python src/explainability.py
   ```

---

## 📝 Code Standards

- **Documentation:** Every function has docstrings
- **Type hints:** Use type annotations where helpful
- **Error handling:** Try-except blocks for external calls
- **Logging:** Print progress and status
- **Clinical context:** Comments explain medical reasoning
- **Reproducibility:** Set random seeds, save parameters

---

## 🏥 Clinical Safety Principles

All code in this directory must:
- ✓ Never use future data (prospective time constraints)
- ✓ Document all preprocessing steps
- ✓ Validate data integrity
- ✓ Prioritize recall over precision
- ✓ Provide explainability
- ✓ Include quality checks

---

**Building safe, explainable medical AI** 🏥🤖

