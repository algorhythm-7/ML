# Preprocessing Guide

## 📊 VitalDB Vital Signs Preprocessing Pipeline

This guide explains how to preprocess raw vital signs data for hypotension prediction.

---

## 🎯 What Preprocessing Does

### Input
Raw CSV files from data downloader:
```csv
time_seconds,ART_MBP,HR,SpO2,ETCO2
0.0,78.5,72,98,35
5.0,80.2,74,98,36
10.0,79.1,73,97,35
...
```

### Output
Clean, normalized time series ready for ML:
```csv
time_seconds,ART_MBP,HR,SpO2,ETCO2
0.0,0.02,0.01,0.00,-0.03
1.0,0.05,0.03,0.00,-0.02
2.0,0.03,0.02,0.01,-0.02
...
```

---

## 🔧 Processing Steps

### 1. **Resample to Uniform 1-Second Intervals**
- Raw data may have irregular timestamps
- Forward-fill gaps <10 seconds
- Ensures consistent sampling for ML

### 2. **Remove Physiologically Impossible Values**
Conservative ranges based on clinical literature:
- MAP: 25-250 mmHg
- HR: 30-220 bpm
- SpO2: 50-100%
- ETCO2: 10-60 mmHg

**Why:** Sensor errors, line flushes, and artifacts produce impossible values that would mislead the model.

### 3. **Apply 5-Second Median Filter**
- Removes isolated spikes (electrocautery, movement)
- Preserves genuine physiological trends
- Median is robust to outliers

**Clinical rationale:** Operating rooms are electrically noisy environments. Median filtering removes artifacts while keeping real BP changes.

### 4. **Calculate Patient Baseline (First 5 Minutes)**
- Uses median of first 5 minutes
- Accounts for individual differences

**Why:** A 70-year-old may have baseline MAP of 75 mmHg, while a 25-year-old has 90 mmHg. Both are normal for that patient.

### 5. **Normalize by Baseline**
Formula: `normalized = (value - baseline) / baseline`

Result: Relative change from baseline
- `0.0` = at baseline
- `-0.15` = 15% below baseline (concerning)
- `0.10` = 10% above baseline

**Clinical benefit:** Model learns *changes* from normal, not absolute values.

### 6. **Quality Checks**
- Reject cases with >15% missing data
- Reject cases <30 minutes duration
- Log all exclusions

---

## 🚀 How to Run

### Step 1: Ensure Data is Downloaded

```powershell
# Check that raw data exists
ls data/*.csv
```

Should see: `case_0001.csv`, `case_0002.csv`, etc.

### Step 2: Run Preprocessing

```powershell
# From project root with venv activated
python src/preprocessing.py
```

### Step 3: Monitor Progress

```
================================================================================
VitalDB Preprocessing Pipeline - Hypotension Prediction Project
================================================================================

Input directory: C:\Users\...\data
Output directory: C:\Users\...\processed

Found 250 raw case files to process
================================================================================
Processing cases: 100%|██████████| 250/250 [05:12<00:00, 1.25s/case]

================================================================================
PREPROCESSING SUMMARY
================================================================================
✓ Successfully processed: 237 cases
✗ Failed: 13 cases

Quality Metrics:
  Mean duration: 142.3 minutes
  Mean missing data: 3.45%
  
  Baseline vital signs:
    - MAP: 76.2 mmHg
    - HR: 68.5 bpm
    - SpO2: 98.1 %
    - ETCO2: 33.8 mmHg
```

**Expected time:** 5-10 minutes for 250 cases

---

## 📊 Output Files

### 1. Processed Cases
Location: `/processed/case_XXXX_processed.csv`

Contains:
- `time_seconds` - Uniform 1-second intervals
- `ART_MBP` - Normalized mean arterial pressure
- `HR` - Normalized heart rate
- `SpO2` - Normalized oxygen saturation
- `ETCO2` - Normalized end-tidal CO2

### 2. Quality Report
Location: `preprocessing_quality_report.csv`

Contains for each case:
- Success/failure status
- Duration and sample count
- Baseline values for each vital
- Missing data percentages
- Error messages for failures

---

## ✅ Verify Results

### Check Quality Report

```python
import pandas as pd

# Load quality report
df = pd.read_csv('preprocessing_quality_report.csv')

# Summary
successful = df[df['status'] == 'success']
print(f"Success rate: {100*len(successful)/len(df):.1f}%")
print(f"Mean missing data: {successful['missing_overall_pct'].mean():.2f}%")
```

### Visualize Sample Case

```powershell
python src/verify_preprocessing.py
```

This will:
- ✓ Print quality metrics
- ✓ Load a sample case
- ✓ Generate visualization plot
- ✓ Save to `/results` folder

---

## 📈 Understanding Normalized Values

### Example: MAP Normalization

**Patient baseline:** 80 mmHg  
**Current MAP:** 68 mmHg

**Calculation:**
```
normalized = (68 - 80) / 80 = -0.15
```

**Interpretation:** Patient is 15% below their normal MAP

### Clinical Thresholds

After normalization:
- **Normal:** -0.10 to +0.10 (within 10% of baseline)
- **Mild concern:** -0.20 to -0.10 (10-20% below baseline)
- **Hypotension:** < -0.20 (>20% below baseline)

---

## 🚨 Common Issues & Solutions

### Issue 1: "Too much missing data"

**Cause:** Case has extended periods without valid measurements

**Solution:** This is expected. Some cases have:
- Sensor disconnections
- Line flushing artifacts
- Equipment changes

The script automatically excludes these cases.

### Issue 2: "Duration too short"

**Cause:** Surgery lasted <30 minutes

**Solution:** Short procedures excluded automatically. We need enough data to establish baseline and observe patterns.

### Issue 3: Many cases failing

**Expected failure rate:** 5-10%

**If >20% failing:**
1. Check raw data quality (`data_download_metadata.csv`)
2. Consider relaxing `MAX_MISSING_PERCENT` in `preprocessing.py`
3. Review failure reasons in quality report

---

## ⚙️ Customization

Edit `src/preprocessing.py`:

### Adjust Sampling Rate

```python
TARGET_SAMPLING_RATE = 1.0  # Change to 2.0 for lower resolution
```

### Change Baseline Duration

```python
BASELINE_DURATION = 300  # Change to 600 for 10-minute baseline
```

### Adjust Quality Thresholds

```python
MAX_MISSING_PERCENT = 15  # Increase to 20 to be more permissive
MIN_DURATION_MINUTES = 30  # Decrease to 20 for shorter cases
```

### Modify Filter Window

```python
MEDIAN_FILTER_WINDOW = 5  # Increase to 7 for more smoothing
```

---

## 🏥 Clinical Validation Checklist

Before proceeding to modeling:

- [ ] Baseline vital signs look reasonable (MAP ~75, HR ~70, SpO2 ~98)
- [ ] Missing data is <15% on average
- [ ] Normalized values show physiological patterns (not flat lines)
- [ ] Duration is sufficient (>30 min)
- [ ] At least 200+ cases successfully processed
- [ ] Visualizations show clear vital sign trends

---

## 📚 Next Steps

After preprocessing:

### 1. Create Hypotension Labels
```powershell
python src/labeling.py  # To be implemented
```

Defines:
- When hypotension occurs (MAP < 65 mmHg for ≥1 min)
- Prediction windows (1-3 min before event)
- Binary labels for ML

### 2. Engineer Features
```powershell
python src/feature_engineering.py  # To be implemented
```

Creates:
- Rolling statistics (mean, std, slope)
- Trend features
- Variability measures
- Cross-signal correlations

### 3. Train Models
```powershell
python src/model_training.py  # To be implemented
```

---

## 💡 Key Preprocessing Principles

1. **Conservative Filtering:** Better to exclude bad data than include it
2. **Per-Patient Normalization:** Accounts for individual differences
3. **Artifact Removal:** Median filtering handles OR environment noise
4. **Transparency:** Every step logged in quality report
5. **Reproducibility:** Same parameters → same results

---

## 📊 Quality Metrics Interpretation

### Good Quality Case
- Missing data: <5%
- Duration: >60 minutes
- Baseline values within normal ranges
- Smooth trends after filtering

### Marginal Quality Case
- Missing data: 10-15%
- Duration: 30-60 minutes
- Occasional gaps in data
- Still usable for ML

### Poor Quality Case (excluded)
- Missing data: >15%
- Duration: <30 minutes
- Extreme baseline values
- Too many artifacts

---

**Preprocessing is complete! Your data is now ready for labeling.** 🎉

---

*For questions, see README.md or config.py for parameter details*

