# VitalDB Access Setup Guide

## 🌐 Overview

**Good news:** VitalDB is **openly accessible** for research purposes without requiring API keys, registration, or special permissions!

- **No API keys needed** ✓
- **No registration required** ✓
- **No authentication** ✓
- **Just internet connection** ✓

## 📥 Setup Instructions

### Step 1: Install VitalDB Package

Make sure your virtual environment is activated, then:

```powershell
pip install vitaldb
```

This will install:
- `vitaldb` - Main library
- Dependencies: `numpy`, `pandas`, `requests`, `wfdb`

### Step 2: Test Connection

Run the test script:

```powershell
python test_vitaldb_connection.py
```

This will verify:
1. ✓ Package import works
2. ✓ Can retrieve case list from server
3. ✓ Can download case metadata
4. ✓ Can load vital sign data

**Expected output:**
```
================================================================================
VitalDB Connection Test
================================================================================
[1/4] Testing import...
✓ vitaldb package imported successfully

[2/4] Testing case list retrieval...
✓ Successfully retrieved case list
  Total cases available: 6388

[3/4] Testing case download...
✓ Successfully loaded case 1

[4/4] Testing vital sign data retrieval...
✓ Successfully loaded vital sign data

✓ ALL TESTS PASSED!
```

### Step 3: Verify Full Setup

```powershell
python setup_check.py
```

All checks should now pass! ✅

---

## 🔍 How VitalDB Works

### Data Access Model

VitalDB uses a **streaming download** approach:

```python
import vitaldb

# 1. Get list of all available cases (6,388+ cases)
cases = vitaldb.find_cases()

# 2. Load a specific case by ID
vf = vitaldb.VitalFile(caseid=1)

# 3. See what vital signs are available
tracks = vf.get_tracks()
# Examples: 'Solar8000/ART_MBP', 'Solar8000/HR', 'Solar8000/SpO2'

# 4. Load specific vital sign data
abp_data = vf.get_track('Solar8000/ART_MBP')  # Arterial blood pressure
hr_data = vf.get_track('Solar8000/HR')        # Heart rate
```

### Track Naming Convention

VitalDB uses device-specific naming:
- `Solar8000/ART_MBP` - Mean arterial pressure
- `Solar8000/ART_SBP` - Systolic blood pressure
- `Solar8000/ART_DBP` - Diastolic blood pressure
- `Solar8000/HR` - Heart rate
- `Solar8000/SpO2` - Oxygen saturation
- `Solar8000/ETCO2` - End-tidal CO2

---

## 🚨 Troubleshooting

### Issue 1: "No module named 'vitaldb'"

**Solution:**
```powershell
pip install vitaldb
```

### Issue 2: "Connection timeout" or "Failed to retrieve case list"

**Possible causes:**
- No internet connection
- Firewall blocking access to vitaldb.net
- VitalDB server temporarily down

**Solutions:**
1. Check internet: `ping google.com`
2. Try again later (server may be busy)
3. Check firewall settings
4. Try from a different network

### Issue 3: "Failed to download case"

**Possible causes:**
- Case ID doesn't exist
- Network interruption during download

**Solutions:**
1. Verify case ID exists: `cases = vitaldb.find_cases()`
2. Try a different case ID
3. Check internet stability

### Issue 4: Slow download speeds

**This is normal!**
- First access: Downloads case metadata (~10-30 seconds)
- Vital sign tracks: Large files, may take 1-5 minutes per case
- VitalDB uses on-demand streaming to save bandwidth

**Optimization tips:**
- Download only needed tracks: `VitalFile(caseid, ['Solar8000/ART_MBP'])`
- Cache processed data in `/processed` folder
- Work with subsets first (10-20 cases), then scale up

---

## 📊 Data Availability

### What's Available

**6,388+ surgical cases** including:
- Noncardiac surgeries from Seoul National University Hospital
- High-resolution vital signs (2-5 second sampling)
- Patient demographics and lab values
- Anesthetic drug administration records

### Relevant Cases for Hypotension Project

**Target surgeries:**
- Hepatic resections (liver surgery)
- Colorectal procedures
- Pancreatic surgeries

Use `vitaldb.find_cases()` with filters to find relevant cases.

---

## 🔐 Data Privacy & Ethics

**Important notes:**
- All data is **de-identified** (no patient names, IDs, or PHI)
- Open access for **research purposes only**
- Not for clinical use without proper validation
- Cite VitalDB in publications: https://vitaldb.net/

**Citation:**
```
Lee HC, Jung CW. Vital Recorder—a free research tool for automatic recording of 
high-resolution time-synchronised physiological data from multiple anaesthesia devices. 
Sci Rep. 2018;8(1):1527.
```

---

## ✅ Success Checklist

Before proceeding with your project:

- [ ] `vitaldb` package installed
- [ ] `test_vitaldb_connection.py` passed all tests
- [ ] `setup_check.py` shows all ✓ PASS
- [ ] Can load and visualize at least one case
- [ ] Understand track naming conventions

Once all checked, you're ready to start data exploration! 🎉

---

## 📚 Additional Resources

- **Official Documentation**: https://vitaldb.net/
- **Python Library Docs**: https://vitaldb.net/dataset/
- **Research Papers**: https://vitaldb.net/research/
- **Example Code**: See `notebooks/01_data_exploration.ipynb`

---

**Ready to build your hypotension prediction system!** 🏥🤖

