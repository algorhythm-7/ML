# Hypotension Event Labeling Guide

## 🎯 What is Labeling?

Labeling creates the **target variable** that your machine learning model will learn to predict. In this project, labels indicate whether **sustained hypotension will occur in the next 3 minutes**.

---

## 🏥 Clinical Definition

### Sustained Hypotension
**Mean Arterial Pressure (MAP) < 65 mmHg for ≥60 consecutive seconds**

**Why 65 mmHg?**
- Strong evidence from JAMA 2022 guidelines
- Associated with adverse outcomes:
  - Acute kidney injury
  - Myocardial injury  
  - Stroke
  - Increased mortality

**Why 60 seconds (sustained)?**
- Brief dips < 60s are common and often benign
- Sustained drops indicate hemodynamic instability
- Requires intervention to prevent complications

### Prediction Horizon: 3 Minutes

**Why 3 minutes ahead?**
- ✅ Gives anesthesiologist time to:
  - Assess the situation
  - Prepare vasopressor (phenylephrine, ephedrine)
  - Adjust anesthetic depth
  - Consider fluid bolus
- ⚠️ Too short (30s): No time to act
- ⚠️ Too long (10 min): Prediction becomes uncertain

---

## 🔬 How Labeling Works

### For Each Time Point `t`

1. **Define future window:** `[t+60s, t+240s]`
   - Start at +60s (ignore immediate future)
   - End at +240s (4 minutes total, checking middle 3 minutes)

2. **Check for sustained hypotension in this window:**
   - Is there ≥60 consecutive seconds with MAP < 65 mmHg?

3. **Assign label:**
   - **Label = 1** (Positive): Hypotension occurs → "Pre-Hypotensive State"
   - **Label = 0** (Negative): No hypotension → "Stable State"

4. **Slide window by 5 seconds and repeat**

---

## 📊 Example Timeline

```
Current Time (t)
│
│   ← Prediction Window (180s) →
│   
├───┼───────────────────────────┼─────────────→
    t+60s                    t+240s        time
    
If MAP < 65 mmHg for ≥60s in this window:
  → Label at time t = 1 (Pre-Hypotensive)
Else:
  → Label at time t = 0 (Stable)
```

### Concrete Example

**Time: 10:00:00 (Surgery ongoing)**
- Look ahead to window: 10:01:00 - 10:04:00
- In that window, MAP drops to 58 mmHg for 75 seconds (11:02:15 - 11:03:30)
- **Label at 10:00:00 = 1** ✅ (Hypotension is coming!)

**Time: 10:05:00**
- Look ahead to window: 10:06:00 - 10:09:00
- MAP stays above 70 mmHg throughout
- **Label at 10:05:00 = 0** ✅ (Patient is stable)

---

## 🚀 How to Run

### Prerequisites

Ensure you have:
- ✅ Downloaded raw data (`data/case_*.csv`)
- ✅ Raw data contains **absolute MAP values** (not normalized)

### Step 1: Run Labeling

```powershell
python src/labeling.py
```

### Step 2: Monitor Progress

```
================================================================================
Hypotension Event Labeling - VitalDB Dataset
================================================================================

Clinical Definition:
  - Sustained hypotension: MAP < 65 mmHg for ≥60s
  - Prediction horizon: 180s (3 minutes)
  - Prediction window: [60s, 240s] ahead

Found 250 raw case files
================================================================================
Creating labels: 100%|██████████| 250/250 [03:45<00:00, 1.1cases/s]

================================================================================
LABELING SUMMARY
================================================================================
✓ Successfully labeled: 248 cases
✗ Failed: 2 cases

Class Distribution:
  Total time points: 2,456,789
  Positive (pre-hypotensive): 287,543 (11.71%)
  Negative (stable): 2,169,246 (88.29%)
  
Per-Case Statistics:
  Mean time points per case: 9,906
  Mean positive rate: 11.34%
  Median positive rate: 9.87%
  Range: 2.3% - 34.5%
```

**Expected time:** 3-5 minutes for 250 cases

---

## 📂 Output Files

### 1. Label Files

**Location:** `/processed/case_XXXX_labels.csv`

**Format:**
```csv
time_index,time_seconds,label,future_MAP_min,future_hypotension_duration,future_samples_available
0,0.0,0,72.3,0,180
1,5.0,0,71.8,0,180
2,10.0,1,58.4,75,180
...
```

**Columns:**
- `time_index`: Index in original data
- `time_seconds`: Timestamp in seconds
- `label`: 0 = stable, 1 = pre-hypotensive
- `future_MAP_min`: Minimum MAP in future window (diagnostic)
- `future_hypotension_duration`: How long below threshold (diagnostic)
- `future_samples_available`: Data quality check

### 2. Statistics File

**Location:** `labeling_statistics.csv`

Contains:
- Case ID
- Number of time points
- Positive/negative counts
- Positive rate percentage
- Future MAP statistics
- Success/failure status

---

## 📊 Expected Class Distribution

### Typical Results

**Positive class (pre-hypotensive): 8-15%**
- Varies by surgery type:
  - Hepatic resection: 12-18% (more blood loss)
  - Colorectal: 8-12% (moderate risk)
  - Pancreatic: 10-14% (moderate-high risk)

**Why imbalanced?**
- Hypotension is relatively rare (good anesthesia care!)
- Most of surgery time is stable
- **This is clinically realistic**

### Class Imbalance Strategies

**If <5% positive:**
```python
# Severe imbalance - use SMOTE or heavy class weights
from imblearn.over_sampling import SMOTE
X_resampled, y_resampled = SMOTE().fit_resample(X, y)
```

**If 5-15% positive (typical):**
```python
# Use class weights in XGBoost
scale_pos_weight = (num_negative / num_positive)
model = XGBClassifier(scale_pos_weight=scale_pos_weight)
```

**If >15% positive:**
```python
# Relatively balanced - standard training
# Focus on threshold tuning for recall
```

---

## ✅ Verify Labels

### Run Verification Script

```powershell
python src/verify_labels.py
```

**This will:**
1. Show class distribution
2. Load a sample case
3. Visualize labels over time
4. Show correspondence between MAP and labels

### Manual Verification

```python
import pandas as pd

# Load labels
labels = pd.read_csv('processed/case_0001_labels.csv')

# Check distribution
print(f"Positive: {labels['label'].sum()}")
print(f"Negative: {(1-labels['label']).sum()}")
print(f"Positive rate: {100*labels['label'].mean():.2f}%")

# Look at positive examples
positive_cases = labels[labels['label'] == 1]
print(positive_cases[['time_seconds', 'future_MAP_min', 'future_hypotension_duration']].head(10))
```

---

## 🏥 Clinical Validation Checklist

Before training models, verify:

- [ ] Positive class rate is 5-20% (clinically realistic)
- [ ] Future_MAP_min < 65 mmHg for all positive labels
- [ ] Future_hypotension_duration ≥ 60s for all positive labels
- [ ] No positive labels in last 4 minutes of surgery (insufficient future data)
- [ ] Labels align visually with MAP drops in plots
- [ ] Class imbalance is addressed in training plan

---

## 🚨 Common Issues & Solutions

### Issue 1: "Data appears to be normalized"

**Cause:** Trying to label preprocessed (normalized) data

**Solution:** Labeling script automatically uses raw data from `/data` folder. Ensure raw files exist.

### Issue 2: Very low positive rate (<2%)

**Causes:**
- High-quality anesthesia care (good!)
- Short surgeries (less time for events)
- Specific surgery types (e.g., minor procedures)

**Solutions:**
- Expected for some case types
- Consider lowering threshold to 60 mmHg for sensitivity analysis
- Focus on cases with more hypotension events

### Issue 3: Very high positive rate (>30%)

**Causes:**
- Poor-quality cases
- Emergency surgeries
- Patients with severe comorbidities

**Solutions:**
- Check case metadata for emergency cases
- May want to exclude very unstable cases
- Or create separate model for high-risk patients

---

## 🎯 Label Quality Metrics

### Good Quality Labels

```
✓ Positive rate: 8-15%
✓ Mean future MAP (positives): 55-62 mmHg
✓ Mean hypotension duration: 80-150 seconds
✓ Few edge cases (<5% of labels near end of surgery)
```

### Marginal Quality

```
⚠ Positive rate: 5-8% or 15-20%
⚠ Mean future MAP: 62-65 mmHg (borderline cases)
⚠ Some very short hypotension durations (~60s)
⚠ Still usable with careful model training
```

### Poor Quality (investigate)

```
✗ Positive rate: <3% or >30%
✗ Many NaN values in future windows
✗ Labels don't align with visual MAP patterns
✗ Suspicious patterns (all positives at beginning/end)
```

---

## 📈 Next Steps

After labeling:

### 1. Feature Engineering

```powershell
python src/feature_engineering.py  # To be implemented
```

Create predictive features:
- Rolling statistics (mean, std, slope)
- Trend indicators
- Variability measures
- Cross-signal features

### 2. Address Class Imbalance

Plan for training:
- Use `scale_pos_weight` in XGBoost
- Or SMOTE for oversampling
- Or stratified sampling

### 3. Train Models

```powershell
python src/model_training.py  # To be implemented
```

---

## 💡 Understanding Your Labels

### What Label = 1 Means

**"In the next 3 minutes, this patient will experience sustained hypotension"**

- **Clinical significance:** Time to intervene NOW
- **What anesthesiologist should do:**
  - Check anesthetic depth (too deep?)
  - Prepare vasopressor
  - Consider fluid bolus
  - Reduce volatile anesthetic
  - Communicate with surgeon (excessive bleeding?)

### What Label = 0 Means

**"Patient is hemodynamically stable for next 3 minutes"**

- **Clinical significance:** Continue current management
- **Not a guarantee:** Unexpected events can occur
- **Still monitor:** Vital signs can change rapidly

---

## 📚 References

**Clinical Guidelines:**
- Bijker JB, et al. JAMA. 2022. "Intraoperative Hypotension and Perioperative Complications"
- Walsh M, et al. Anesthesiology. 2013. "Relationship Between Intraoperative MAP and Clinical Outcomes"

**Machine Learning:**
- Class imbalance: He & Garcia, IEEE Trans. 2009
- Temporal prediction: Lipton et al., NeurIPS 2016

---

**Your labels are ready! Time to build predictive features.** 🚀

---

*For questions, see README.md or consult with medical team*

