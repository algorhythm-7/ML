# Quick Start Guide - VitalDB Hypotension Prediction

## 🚀 Getting Started in 5 Minutes

### Step 1: Setup Environment

```powershell
# Navigate to project directory
cd "C:\Users\vincy\OneDrive\Desktop\ML Project"

# Create virtual environment (Python 3.9+)
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Installation

```powershell
# Run setup verification script
python setup_check.py
```

This will check:
- ✓ Python version (3.9+)
- ✓ All required packages
- ✓ VitalDB connectivity
- ✓ Directory structure
- ✓ ML pipeline functionality

### Step 3: Explore Data

```powershell
# Launch Jupyter notebook
jupyter notebook

# Open: notebooks/01_data_exploration.ipynb
```

The notebook will guide you through:
1. Loading VitalDB case metadata
2. Examining vital sign data
3. Identifying hypotensive events
4. Visualizing blood pressure trends

---

## 📁 Project Structure Overview

```
ML Project/
├── data/              # Raw VitalDB files (download here)
├── processed/         # Cleaned datasets ready for ML
├── models/            # Saved trained models
├── results/           # Evaluation outputs and plots
├── notebooks/         # Jupyter notebooks for exploration
│   └── 01_data_exploration.ipynb
├── config.py          # Centralized configuration
├── setup_check.py     # Environment verification
├── requirements.txt   # Python dependencies
├── README.md          # Full documentation
├── QUICKSTART.md      # This file
└── .gitignore         # Git exclusions
```

---

## 🔑 Key Configuration Parameters

All settings are in `config.py`:

### Clinical Parameters
- **Hypotension threshold:** MAP < 65 mmHg for ≥1 minute
- **Prediction window:** 1-3 minutes before event
- **Target surgeries:** Hepatic, colorectal, pancreatic

### Safety Requirements
- **Minimum recall:** 0.95 (detect 95%+ of events)
- **Maximum FPR:** 0.30 (control false alarms)
- **Alert rate limit:** <10 alerts/hour

### ML Settings
- **Model:** XGBoost (CPU-optimized)
- **Explainability:** SHAP values for every prediction
- **Cross-validation:** 5-fold CV

---

## 🧪 Testing Your Setup

### Quick Test (30 seconds)

```python
# Run in Python console or notebook
import vitaldb
import config

# Check configuration
config.print_config()

# Test VitalDB access
cases = vitaldb.find_cases()
print(f"Available cases: {len(cases)}")
```

### Full Pipeline Test (2-3 minutes)

```python
# Load one case and examine vitals
vf = vitaldb.VitalFile(1)  # Case ID 1
tracks = vf.get_tracks()
print(f"Available tracks: {len(tracks)}")

# Load arterial blood pressure
abp = vf.get_track('Solar8000/ART_MBP')
print(f"ABP samples: {len(abp)}")
print(f"Mean MAP: {np.nanmean(abp):.1f} mmHg")
```

---

## 📊 Expected Workflow

### Phase 1: Data Exploration (Current)
✅ Setup environment  
✅ Verify VitalDB access  
→ Explore case metadata  
→ Assess data quality

### Phase 2: Preprocessing
→ Define hypotension labels  
→ Clean vital signs (outliers, missing data)  
→ Resample to consistent intervals

### Phase 3: Feature Engineering
→ Rolling statistics (mean, std, slope)  
→ Temporal trends  
→ Anesthetic drug effects

### Phase 4: Model Training
→ XGBoost baseline  
→ Temporal models (LSTM)  
→ Ensemble methods

### Phase 5: Clinical Evaluation
→ Safety metrics (recall, precision, lead time)  
→ SHAP explanations  
→ Alert rate analysis

---

## 🆘 Troubleshooting

### "VitalDB connection failed"
- Check internet connection
- VitalDB server may be temporarily down
- Try: `pip install --upgrade vitaldb`

### "Package not found"
- Ensure virtual environment is activated
- Run: `pip install -r requirements.txt`
- Check Python version: `python --version` (need 3.9+)

### "Config module not found"
- Make sure you're in the project root directory
- For notebooks: `sys.path.append('..')` is included

### "Plotting style not found"
- Matplotlib versions vary - default style will be used
- Update config.py if needed: `PLOT_STYLE = 'default'`

---

## 💡 Pro Tips

1. **Start Small:** Test with 10-20 cases before processing full dataset
2. **Save Processed Data:** Cache cleaned CSVs in `/processed` to avoid re-downloading
3. **Document Everything:** Add comments explaining clinical decisions
4. **Check Data Integrity:** Always verify no future data leakage
5. **Prioritize Safety:** Recall > Precision for medical applications

---

## 🤝 Getting Help

**For Clinical Questions:**
- Consult with medical team members
- Reference: Walsh et al., Anesthesiology 2013 (hypotension definition)
- VitalDB documentation: https://vitaldb.net/

**For Technical Issues:**
- Check README.md for detailed documentation
- Review config.py for all parameters
- Examine setup_check.py output for diagnostics

---

## 🎯 Your First Task

**Goal:** Load and visualize one case

1. Activate virtual environment
2. Run `python setup_check.py`
3. Open `notebooks/01_data_exploration.ipynb`
4. Execute all cells
5. Examine the blood pressure plot

**Success criteria:**
- ✓ Case loaded successfully
- ✓ Blood pressure data plotted
- ✓ Hypotensive periods identified
- ✓ No errors or warnings

---

## 📚 Next Reading

- **README.md** - Full project documentation
- **config.py** - All configurable parameters
- **VitalDB website** - Dataset details and papers

---

**Ready to build a life-saving AI system? Let's start!** 🏥🤖

*Last updated: October 2025*

