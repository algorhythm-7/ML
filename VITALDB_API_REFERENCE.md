# VitalDB API Quick Reference

## 🔄 API Update Notice

The VitalDB Python library has been updated. Here's what changed and how to use it correctly.

---

## ❌ OLD API (Deprecated)

```python
# This NO LONGER works:
cases = vitaldb.find_cases()  # ❌ Requires track_names parameter now
vf = vitaldb.VitalFile(caseid)  # ❌ Requires track_names parameter
tracks = vf.get_tracks()  # ❌ Not available anymore
data = vf.get_track('track_name')  # ❌ Not available anymore
```

---

## ✅ NEW API (Current)

### 1. Loading a Case

**You MUST specify track names** when loading a case:

```python
import vitaldb

# Load a case with specific tracks
caseid = 1
track_names = ['Solar8000/ART_MBP', 'Solar8000/HR']

vf = vitaldb.VitalFile(caseid, track_names=track_names)
```

### 2. Converting to Pandas DataFrame

```python
# Convert to DataFrame with specified interval (in seconds)
df = vf.to_pandas(track_names, interval=1.0)  # 1 second intervals

# Access the data
abp_data = df['Solar8000/ART_MBP'].values
hr_data = df['Solar8000/HR'].values

print(f"Data shape: {df.shape}")
print(f"Duration: {len(df) / 60:.1f} minutes")
```

### 3. Working with Multiple Cases

```python
# VitalDB has 6,388+ cases (case IDs range from 1 to ~6388)
# Not all IDs exist, so use try-except

results = []
for caseid in range(1, 101):  # Process cases 1-100
    try:
        vf = vitaldb.VitalFile(caseid, track_names=['Solar8000/ART_MBP'])
        df = vf.to_pandas(['Solar8000/ART_MBP'], interval=1.0)
        
        if df is not None and len(df) > 0:
            results.append({
                'caseid': caseid,
                'duration': len(df) / 60,
                'mean_map': df['Solar8000/ART_MBP'].mean()
            })
    except Exception as e:
        print(f"Case {caseid} not available: {e}")
        continue

print(f"Successfully loaded {len(results)} cases")
```

---

## 🏥 Common Track Names

### Arterial Blood Pressure
- `'Solar8000/ART_MBP'` - Mean Arterial Pressure (most important for hypotension)
- `'Solar8000/ART_SBP'` - Systolic Blood Pressure
- `'Solar8000/ART_DBP'` - Diastolic Blood Pressure
- `'SNUADC/ART'` - Alternative arterial pressure (raw waveform)

### Other Vital Signs
- `'Solar8000/HR'` - Heart Rate
- `'Solar8000/SpO2'` - Oxygen Saturation
- `'Solar8000/ETCO2'` - End-Tidal CO2
- `'Solar8000/RR'` - Respiratory Rate

### ECG
- `'SNUADC/ECG_II'` - ECG Lead II
- `'SNUADC/ECG_V5'` - ECG Lead V5

**Note:** Not all cases have all tracks. Always use try-except when loading.

---

## 📊 Complete Example: Load and Plot Arterial BP

```python
import vitaldb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Parameters
caseid = 1
track_name = 'Solar8000/ART_MBP'

# Load data
print(f"Loading case {caseid}...")
vf = vitaldb.VitalFile(caseid, track_names=[track_name])
df = vf.to_pandas([track_name], interval=1.0)

# Check if data loaded
if df is not None and len(df) > 0 and track_name in df.columns:
    # Extract data
    abp_data = df[track_name].values
    time_minutes = np.arange(len(abp_data)) / 60
    
    # Calculate hypotension
    hypotension_threshold = 65  # mmHg
    hypotensive_time = np.sum(abp_data < hypotension_threshold) / 60
    hypotensive_percent = 100 * np.mean(abp_data < hypotension_threshold)
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(time_minutes, abp_data, label='MAP', linewidth=0.5)
    plt.axhline(y=65, color='r', linestyle='--', label='Hypotension Threshold')
    plt.fill_between(time_minutes, 0, 65, alpha=0.2, color='red')
    
    plt.xlabel('Time (minutes)')
    plt.ylabel('MAP (mmHg)')
    plt.title(f'Arterial Blood Pressure - Case {caseid}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"✓ Case {caseid} loaded successfully")
    print(f"  Duration: {len(abp_data)/60:.1f} minutes")
    print(f"  Mean MAP: {np.nanmean(abp_data):.1f} mmHg")
    print(f"  Min MAP: {np.nanmin(abp_data):.1f} mmHg")
    print(f"  Time hypotensive (<65 mmHg): {hypotensive_time:.1f} min ({hypotensive_percent:.1f}%)")
else:
    print(f"✗ No data available for case {caseid}")
```

---

## 🔍 Finding Which Tracks Are Available

Since we can't list tracks anymore, here's how to check if a track exists:

```python
def check_tracks_for_case(caseid, tracks_to_check):
    """Check which tracks are available for a given case"""
    available_tracks = []
    
    for track in tracks_to_check:
        try:
            vf = vitaldb.VitalFile(caseid, track_names=[track])
            df = vf.to_pandas([track], interval=1.0)
            
            if df is not None and len(df) > 0 and track in df.columns:
                available_tracks.append(track)
        except:
            continue
    
    return available_tracks

# Example usage
caseid = 1
common_tracks = [
    'Solar8000/ART_MBP',
    'Solar8000/ART_SBP', 
    'Solar8000/HR',
    'Solar8000/SpO2',
    'Solar8000/ETCO2'
]

available = check_tracks_for_case(caseid, common_tracks)
print(f"Case {caseid} has {len(available)} tracks: {available}")
```

---

## ⚡ Performance Tips

### 1. Request Only What You Need

```python
# ✓ GOOD: Load only required tracks
vf = vitaldb.VitalFile(1, track_names=['Solar8000/ART_MBP'])

# ✗ BAD: Loading empty list still downloads metadata
vf = vitaldb.VitalFile(1, track_names=[])
```

### 2. Cache Processed Data

```python
import joblib

# Save processed data
df = vf.to_pandas(['Solar8000/ART_MBP'], interval=1.0)
joblib.dump(df, 'processed/case_001_abp.pkl')

# Load from cache
df = joblib.load('processed/case_001_abp.pkl')
```

### 3. Adjust Sampling Interval

```python
# High resolution (more data, slower)
df_1s = vf.to_pandas(tracks, interval=1.0)  # Every 1 second

# Lower resolution (less data, faster)
df_5s = vf.to_pandas(tracks, interval=5.0)  # Every 5 seconds
```

---

## 🚨 Error Handling

Always use try-except when working with VitalDB:

```python
def load_case_safely(caseid, track_names):
    """Safely load a VitalDB case with error handling"""
    try:
        vf = vitaldb.VitalFile(caseid, track_names=track_names)
        df = vf.to_pandas(track_names, interval=1.0)
        
        if df is None or len(df) == 0:
            return None, "No data returned"
        
        # Check if all requested tracks are present
        missing_tracks = [t for t in track_names if t not in df.columns]
        if missing_tracks:
            return df, f"Missing tracks: {missing_tracks}"
        
        return df, "Success"
        
    except Exception as e:
        return None, f"Error: {str(e)}"

# Usage
df, status = load_case_safely(1, ['Solar8000/ART_MBP'])
if df is not None:
    print(f"✓ Loaded successfully: {status}")
else:
    print(f"✗ Failed: {status}")
```

---

## 📝 Summary of Changes

| Old API | New API |
|---------|---------|
| `find_cases()` | Not available - use case ID ranges (1-6388) |
| `VitalFile(caseid)` | `VitalFile(caseid, track_names=[...])` |
| `get_tracks()` | Not available - must know track names |
| `get_track(name)` | `to_pandas([name], interval=1.0)` |

---

## ✅ Updated Files in This Project

All files have been updated to work with the new API:

- ✓ `test_vitaldb_connection.py` - Uses new API
- ✓ `setup_check.py` - Uses new API
- ✓ `notebooks/01_data_exploration.ipynb` - Uses new API
- ✓ `config.py` - Still valid (no API calls)

---

**Ready to use VitalDB with the new API!** 🎉

*Last updated: October 2025*

