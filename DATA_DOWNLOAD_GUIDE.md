# Data Download Guide

## 📥 Downloading VitalDB Cases for Hypotension Prediction

This guide explains how to use the data downloader to acquire high-quality surgical cases for your hypotension prediction model.

---

## 🎯 What Gets Downloaded

### Target Surgeries
- **Hepatic resections** (liver surgery)
- **Colorectal procedures** (colon, rectal surgeries)
- **Pancreatic operations** (pancreaticoduodenectomy, etc.)

These major abdominal surgeries have high rates of intraoperative hypotension.

### Required Vital Signs
For each case, we download 4 critical vital sign tracks:

1. **ART_MBP** - Mean Arterial Pressure (primary signal for hypotension)
2. **HR** - Heart Rate
3. **SpO2** - Oxygen Saturation
4. **ETCO2** - End-Tidal CO2

### Quality Criteria
✓ Minimum 30 minutes of continuous data  
✓ <20% missing values  
✓ Physiologically plausible ranges:
- MAP: 25-250 mmHg
- HR: 20-220 bpm
- SpO2: 50-100%
- ETCO2: 10-60 mmHg

---

## 🚀 How to Run

### Step 1: Ensure Prerequisites

```powershell
# Activate virtual environment
.\venv\Scripts\activate

# Verify setup
python setup_check.py
```

All checks should pass ✅

### Step 2: Run the Downloader

```powershell
# From project root directory
python src/data_downloader.py
```

### Step 3: Monitor Progress

You'll see:
```
================================================================================
VitalDB Data Downloader - Hypotension Prediction Project
================================================================================

Target: 250 cases with high-quality vital signs
Surgery types: Hepatic, Colorectal, Pancreatic resections
Required tracks: ART, HR, SpO2, ETCO2
Minimum duration: 30 minutes
Max missing data: 20%
================================================================================

Loading case metadata from: Other Stuff/.../cases.csv
✓ Loaded 6388 total cases

Filtering for target surgery types...
✓ Found 823 cases matching target surgeries

Surgery type breakdown:
  - Colorectal: 312
  - Hepatic: 198
  - Biliary/Pancreas: 156
  ...

Starting download of up to 250 cases...
Output directory: C:\Users\vincy\...\data
================================================================================
Downloading cases: 45%|████████     | 112/250 [02:15<02:45, 1.2s/case]
```

---

## 📊 Output Files

### 1. Individual Case Files

Location: `/data/case_XXXX.csv`

Format:
```csv
time_seconds,ART_MBP,HR,SpO2,ETCO2
0.0,78.5,72,98,35
5.0,80.2,74,98,36
10.0,79.1,73,97,35
...
```

Each row = one time point (5-second intervals)

### 2. Metadata File

Location: `data_download_metadata.csv`

Contains:
- `caseid` - VitalDB case ID
- `optype` - Surgery type (Hepatic, Colorectal, etc.)
- `opname` - Specific operation name
- `duration_minutes` - Surgery duration
- `num_samples` - Number of data points
- `overall_quality` - Quality score (0-100%)
- `ART_MBP_quality`, `HR_quality`, etc. - Per-track quality scores
- `status` - 'success' or 'failed'
- `file_path` - Path to CSV file

---

## 📈 Expected Results

### Typical Download Session

**Time:** 10-30 minutes (depends on internet speed and VitalDB server load)

**Success Rate:** ~30-50%
- Many cases missing required tracks
- Some cases too short (<30 min)
- Some have poor data quality

**Final Dataset:** 250 high-quality cases ready for ML

### Download Statistics

After completion, you'll see:
```
================================================================================
DOWNLOAD SUMMARY
================================================================================
✓ Successfully downloaded: 250 cases
✗ Failed: 573 cases

Quality Metrics (successful cases):
  Mean overall quality: 87.3%
  Mean duration: 158.4 minutes
  Surgery type distribution:
    - Colorectal: 98
    - Hepatic: 87
    - Biliary/Pancreas: 65

Common failure reasons:
  - Missing ETCO2: 187
  - Duration too short: 94
  - Missing ART_MBP: 76
  ...
```

---

## 🛠️ Customization

Edit `src/data_downloader.py` to adjust:

### Target Number of Cases
```python
TARGET_CASES = 250  # Change to desired number
```

### Minimum Duration
```python
MIN_DURATION_MINUTES = 30  # Change to 60 for longer surgeries
```

### Surgery Keywords
```python
TARGET_SURGERY_KEYWORDS = {
    'hepatic': ['hepatic', 'liver', 'hepatectomy'],
    'colorectal': ['colorectal', 'colon', 'rectal'],
    'pancreatic': ['pancreatic', 'pancreas'],
    # Add more types:
    'vascular': ['aortic', 'aneurysm', 'vascular']
}
```

### Sampling Interval
```python
SAMPLING_INTERVAL = 5.0  # seconds (1.0 for higher resolution)
```

### Quality Thresholds
```python
MAX_MISSING_PERCENT = 20   # Allow up to 20% missing
PHYSIOLOGICAL_RANGES = {
    'ART_MBP': (25, 250),   # Adjust ranges as needed
    'HR': (20, 220),
    ...
}
```

---

## 🚨 Troubleshooting

### Error: "Could not find cases.csv"

**Solution:** The script looks for the cases.csv metadata file. Make sure it exists at:
- `Other Stuff/Hypotension Hypertension/.../datasets/cases.csv`
- OR download from VitalDB and place in `data/cases.csv`

### Error: "VitalDB connection failed"

**Solution:**
- Check internet connection
- VitalDB server may be busy - try again later
- Run `python test_vitaldb_connection.py` to diagnose

### Download Very Slow

**Normal!** Each case takes 1-5 seconds to download and validate.
- VitalDB uses on-demand streaming
- Server bandwidth varies
- 250 cases = 10-30 minutes total

**To speed up:**
- Reduce `TARGET_CASES`
- Increase `SAMPLING_INTERVAL` (e.g., 10 seconds)
- Download in batches (run script multiple times)

### Too Many Failed Cases

**Common reasons:**
1. **Missing ETCO2** - Many cases don't have ETCO2 monitoring
   - Solution: Make ETCO2 optional in `REQUIRED_TRACKS`
2. **Short surgeries** - Many procedures < 30 minutes
   - Solution: Reduce `MIN_DURATION_MINUTES` to 20
3. **Poor arterial line quality** - Some cases have noisy ABP
   - Solution: Increase `MAX_MISSING_PERCENT` to 30

---

## ✅ Verification

### Check Downloaded Data

```python
import pandas as pd

# Load metadata
metadata = pd.read_csv('data_download_metadata.csv')

# View successful cases
successful = metadata[metadata['status'] == 'success']
print(f"Downloaded {len(successful)} cases")
print(f"Mean quality: {successful['overall_quality'].mean():.1f}%")

# Load a sample case
case_1 = pd.read_csv('data/case_0001.csv')
print(case_1.head())
print(f"Duration: {case_1['time_seconds'].max() / 60:.1f} minutes")
```

### Visualize a Case

```python
import matplotlib.pyplot as plt

case = pd.read_csv('data/case_0001.csv')

plt.figure(figsize=(12, 6))
plt.plot(case['time_seconds'] / 60, case['ART_MBP'], label='MAP')
plt.axhline(y=65, color='r', linestyle='--', label='Hypotension Threshold')
plt.xlabel('Time (minutes)')
plt.ylabel('MAP (mmHg)')
plt.title('Mean Arterial Pressure - Case 1')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

---

## 📝 Next Steps

After downloading data:

1. ✅ **Verify data quality**
   ```python
   python src/verify_downloaded_data.py  # To be created
   ```

2. ✅ **Label hypotensive events**
   ```python
   python src/labeling.py  # To be created
   ```

3. ✅ **Engineer features**
   ```python
   python src/feature_engineering.py  # To be created
   ```

4. ✅ **Train models**
   ```python
   python src/model_training.py  # To be created
   ```

---

## 💡 Tips

- **Start small:** Test with 10-20 cases first
- **Check quality:** Review `data_download_metadata.csv` for low-quality cases
- **Save work:** Downloaded files can be reused - no need to re-download
- **Document:** Keep notes on any data issues you find

---

**Ready to build your dataset!** 🏥📊

*For questions or issues, check README.md or QUICKSTART.md*

