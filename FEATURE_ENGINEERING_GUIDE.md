# Feature Engineering Guide

## 🧠 What is Feature Engineering?

Feature engineering transforms raw vital sign time series into predictive variables that capture cardiovascular physiology and hemodynamic patterns that precede hypotension.

**Goal:** Create features that help the ML model recognize "pre-hypotensive states" before MAP drops below 65 mmHg.

---

## 🏥 Clinical Rationale

### Why These Features?

**1. Compensatory Response Pattern:**
- When blood pressure starts dropping, the body compensates
- Heart rate increases (baroreceptor reflex)
- But this compensation eventually fails → hypotension

**2. Hemodynamic Instability:**
- Increasing variability in MAP = unstable cardiovascular state
- Precedes sustained hypotension

**3. Cardiac Workload:**
- Rate-pressure product (HR × MAP) = myocardial oxygen demand
- Changes indicate stress on cardiovascular system

---

## 📊 Feature Categories

### 1. Statistical Features (per vital sign)

**For each vital sign (MAP, HR, SpO2, ETCO2) over past 60 seconds:**

| Feature | Formula | Clinical Meaning |
|---------|---------|------------------|
| Mean | `mean(values)` | Average level |
| Median | `median(values)` | Robust average |
| Std | `std(values)` | Variability |
| Min | `min(values)` | Lowest point |
| Max | `max(values)` | Highest point |
| Range | `max - min` | Total variation |
| CV | `std / mean` | Normalized variability |
| Slope | Linear trend | Direction & speed of change |

**Example:**
```
MAP window: [75, 74, 73, 72, 71, 70, 69, 68, 67, 66] mmHg

Features:
- MAP_mean: 70.5 mmHg
- MAP_std: 2.87 mmHg
- MAP_min: 66 mmHg
- MAP_slope: -1.0 mmHg/s (declining!)
- MAP_cv: 0.041 (4.1% variability)
```

### 2. Cardiovascular Features

| Feature | Formula | Clinical Significance |
|---------|---------|----------------------|
| Rate-Pressure Product | `HR × MAP` | Myocardial oxygen demand |
| MAP Variability | `std(MAP) / mean(MAP)` | Hemodynamic stability |
| HR Variability | `std(HR) / mean(HR)` | Autonomic regulation |

**Clinical Interpretation:**

**High RPP:**
- Indicates increased cardiac workload
- Risk of myocardial ischemia
- May precede hemodynamic compromise

**High MAP Variability:**
- Unstable hemodynamics
- Loss of autoregulation
- Warning sign before sustained drop

**Example:**
```
MAP: mean=70 mmHg, std=5 mmHg
HR: mean=85 bpm

RPP = 85 × 70 = 5,950 (normal: 6,000-12,000)
MAP_variability = 5/70 = 0.071 (7.1% - slightly high)
```

### 3. Cross-Signal Features

| Feature | Calculation | What It Detects |
|---------|-------------|-----------------|
| HR-MAP Correlation | `corr(HR, MAP)` | Compensatory response |
| HR-SpO2 Correlation | `corr(HR, SpO2)` | Hypoxia-related tachycardia |
| Delta MAP | `MAP(end) - MAP(start)` | Total change in window |
| Delta HR | `HR(end) - HR(start)` | Total change in window |
| Delta MAP Rate | `delta_MAP / 60s` | Speed of change |

**Clinical Patterns:**

**Negative HR-MAP correlation:**
- MAP decreasing → HR increasing
- **Normal compensatory response**
- Body trying to maintain cardiac output

**Positive or no correlation:**
- Compensation failing
- **High risk for hypotension**

**Example:**
```
Time:  0s   10s   20s   30s   40s   50s   60s
MAP:   75   74    72    70    68    66    65  (declining)
HR:    70   72    74    77    79    82    85  (rising)

HR-MAP correlation: -0.98 (strong negative)
→ Active compensation occurring
→ But MAP still declining → hypotension risk
```

### 4. Temporal Features

| Feature | Calculation | Purpose |
|---------|-------------|---------|
| Time since start | `(current - start) / 60` | Surgery phase |
| Moving average (10s) | `mean(last 10 samples)` | Short-term trend |
| Moving average (30s) | `mean(last 30 samples)` | Medium-term trend |

**Clinical Context:**

**Surgery phases have different hypotension risks:**
- **Induction (0-10 min):** High risk (anesthetic induction)
- **Maintenance (10-120 min):** Moderate risk
- **Emergence (final 10 min):** Variable risk

---

## 🔬 Feature Extraction Process

### Sliding Window Approach

```
Current time: t
├────────────────┤
    60s window
    (FEATURES)

        ├────────────────────┤
            60-240s ahead
            (LABEL)

For time t:
  Features = statistics from [t-60s, t]  (PAST only!)
  Label = hypotension in [t+60s, t+240s] (FUTURE only!)
```

### No Data Leakage Guarantee

✅ **Features use:** Past 60 seconds  
✅ **Labels use:** Future 60-240 seconds  
✅ **Gap:** No overlap - strictly separated  

This ensures the model learns to *predict* future events from past patterns.

---

## 🚀 How to Run

### Prerequisites

Ensure you have:
- ✅ Raw data downloaded (`/data`)
- ✅ Labels created (`/processed/*_labels.csv`)

### Run Feature Engineering

```powershell
python src/feature_engineering.py
```

### Expected Output

```
================================================================================
Feature Engineering for Hypotension Prediction
================================================================================

Feature extraction parameters:
  - Feature window: 60 seconds (past data only)
  - Moving average windows: [10, 30] seconds
  
Found 248 labeled cases
================================================================================
Extracting features: 100%|██████████| 248/248 [08:30<00:00, 2.1s/case]

================================================================================
FEATURE ENGINEERING SUMMARY
================================================================================
✓ Successfully processed: 246 cases
✗ Failed: 2 cases

Master Feature Matrix:
  Total samples: 2,387,456
  Total features: 52
  Positive class: 278,952 (11.69%)
  Negative class: 2,108,504 (88.31%)
  
Feature completeness:
  ✓ All features <20% missing
  Overall missing: 3.42%
```

**Time:** 5-10 minutes for 250 cases

---

## 📂 Output Files

### 1. Master Feature Matrix

**Location:** `/processed/features_all.csv`

**Format:**
```csv
case_id,time_index,time_seconds,ART_MBP_mean,ART_MBP_std,...,label
0001,0,0.0,78.5,2.3,...,0
0001,5,5.0,78.1,2.5,...,0
0001,10,10.0,77.3,2.8,...,1
...
```

**Columns:**
- `case_id`: Case identifier
- `time_index`: Sample index in original data
- `time_seconds`: Timestamp
- **52 feature columns** (statistics, cardiovascular, cross-signal, temporal)
- `label`: 0=stable, 1=pre-hypotensive
- `future_MAP_min`: Diagnostic (minimum future MAP)

### 2. Statistics File

**Location:** `feature_engineering_stats.csv`

Contains per-case statistics:
- Number of samples
- Number of features
- Positive/negative counts
- Success/failure status

---

## ✅ Verify Features

### Run Verification

```powershell
python src/verify_features.py
```

**This will:**
1. Load feature matrix
2. Check completeness and quality
3. Analyze feature distributions
4. Show correlations with label
5. Generate visualizations:
   - Top correlated features
   - Feature distributions by class
   - Missing data analysis
   - Feature correlation heatmap

### Manual Inspection

```python
import pandas as pd

# Load features
df = pd.read_csv('processed/features_all.csv')

# Check shape
print(f"Samples: {len(df):,}")
print(f"Features: {len(df.columns) - 5}")

# Top correlated features
feature_cols = [col for col in df.columns 
                if col not in ['case_id', 'time_index', 'time_seconds', 'label', 'future_MAP_min']]

correlations = df[feature_cols + ['label']].corr()['label'].abs().sort_values(ascending=False)
print("\nTop 10 predictive features:")
print(correlations.head(10))
```

---

## 📊 Expected Feature Importances

### Typically Most Predictive Features:

1. **`ART_MBP_mean`** - Current MAP level (most direct)
2. **`ART_MBP_slope`** - Rate of MAP decline
3. **`delta_map`** - Total MAP change in window
4. **`map_variability`** - Hemodynamic instability
5. **`rate_pressure_product`** - Cardiac workload
6. **`ART_MBP_min`** - Lowest recent MAP
7. **`hr_map_correlation`** - Compensatory response
8. **`ART_MBP_ma_30s`** - Medium-term MAP trend
9. **`delta_map_rate`** - Speed of MAP decline
10. **`HR_mean`** - Compensatory tachycardia

---

## 🧪 Feature Quality Checks

### Good Quality Features:

✅ **Low missing rate (<10%)**
```
ART_MBP_mean: 2.1% missing
HR_mean: 3.5% missing
rate_pressure_product: 4.2% missing
```

✅ **Reasonable correlations with label (0.1-0.5)**
```
ART_MBP_slope: -0.42 (strong, makes sense)
map_variability: 0.28 (moderate)
delta_map: -0.35 (strong)
```

✅ **Different distributions for positive vs. negative class**
```
ART_MBP_mean:
  Negative class: 76 ± 8 mmHg
  Positive class: 68 ± 9 mmHg  ✓ Clear separation!
```

### Warning Signs:

⚠️ **High missing rates (>20%)**
- May need imputation
- Or feature should be dropped

⚠️ **No correlation with label (<0.05)**
- Feature not informative
- Consider removing

⚠️ **Perfect correlation (1.0)**
- Possible data leakage
- Investigate immediately!

---

## 🚨 Common Issues & Solutions

### Issue 1: High Missing Rates

**Causes:**
- SpO2 not always monitored
- ETCO2 missing in some cases
- Sensor disconnections

**Solutions:**
```python
# Option 1: Imputation
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# Option 2: Drop high-missing features
missing_pct = df.isna().mean() * 100
keep_features = missing_pct[missing_pct < 20].index
X_clean = df[keep_features]
```

### Issue 2: Highly Correlated Features

**Example:**
```
ART_MBP_mean and ART_MBP_median: r=0.98
```

**Solution:**
- Drop one (keep mean, drop median)
- Reduces multicollinearity
- Improves model interpretability

### Issue 3: Outliers

**Detection:**
```python
# Check for extreme values
for col in feature_cols:
    q99 = df[col].quantile(0.99)
    q01 = df[col].quantile(0.01)
    print(f"{col}: [{q01:.2f}, {q99:.2f}]")
```

**Solution:**
- Winsorize (cap at percentiles)
- Or use robust scalers

---

## 🎯 Next Steps After Feature Engineering

### 1. Feature Selection (Optional)

```python
# Remove low-importance features
# Remove highly correlated features
# Keep 20-30 most predictive
```

### 2. Handle Missing Values

```python
# Impute or drop
# XGBoost handles missing natively
```

### 3. Split Data

```python
# Stratified split by case_id
# Ensure no case leakage between train/test
```

### 4. Train Models

```powershell
python src/model_training.py  # To be implemented
```

---

## 💡 Feature Engineering Best Practices

### 1. Clinical Interpretability

✅ **Every feature should have clinical meaning**
- Not just "works well in model"
- Must be explainable to clinicians

### 2. No Data Leakage

✅ **Strict temporal separation**
- Features = past only
- Labels = future only
- No overlap

### 3. Handle Missing Gracefully

✅ **Missing data is medical reality**
- Sensors fail
- Monitors disconnect
- Plan for imputation or robust models

### 4. Document Assumptions

✅ **Clear documentation**
- Why each feature matters
- How it's calculated
- Clinical interpretation

---

## 📈 Feature Importance Analysis

After model training, always check:

```python
# XGBoost feature importance
import xgboost as xgb

# Get importance scores
importance = model.get_booster().get_score(importance_type='weight')

# Do they make clinical sense?
# MAP features should be most important
# HR, variability features should be relevant
# Time features may be less important
```

**Red flags:**
- Unintuitive features ranked highest
- Features with no clinical basis
- Suggests overfitting or data issues

---

## 🏥 Clinical Validation Questions

Before training models:

- [ ] Do most important features make clinical sense?
- [ ] Are MAP-related features highly correlated with label?
- [ ] Does HR-MAP correlation show expected patterns?
- [ ] Are there any suspiciously perfect correlations?
- [ ] Is feature completeness acceptable (>80%)?
- [ ] Do positive/negative classes have different feature distributions?

---

**Your features are ready for machine learning!** 🚀

Next: Train XGBoost and LSTM models to predict hypotension.

---

*For questions, see README.md or consult medical team for clinical interpretation*

