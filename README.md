# Intraoperative Hypotension Prediction Using VitalDB

## 🏥 Clinical Context

This project develops a **clinically safe, explainable machine learning system** to forecast intraoperative hypotension (sustained low blood pressure) during major resection surgeries, with initial focus on:

- Hepatic resections
- Colorectal surgeries
- Pancreatic procedures

### Why This Matters

**Clinical Problem:**

- Intraoperative hypotension is associated with increased risk of postoperative complications (myocardial injury, acute kidney injury, stroke)
- Current threshold-based alarms have high false-positive rates → alert fatigue
- Human clinicians cannot track complex, nonlinear interactions between multiple vital signs in real-time

**Our Solution:**

- Predict hypotensive events **1-3 minutes in advance**
- Enable timely intervention before tissue damage occurs
- Minimize false alarms through machine learning pattern recognition
- Provide explainable predictions for clinical trust and adoption

---

## 📊 Dataset: VitalDB

**Source:** Seoul National University Hospital  
**Size:** 6,390+ noncardiac surgery cases  
**Resolution:** High-frequency physiological signals (every 2-5 seconds)  
**Modalities:** Arterial blood pressure, heart rate, SpO2, ECG, anesthetic agents, lab values

**Key Features:**

- Real-world surgical data with synchronized multi-modal recordings
- Includes patient demographics, surgical details, and lab results
- Publicly available for research purposes

---

## 🏗️ Project Structure

```
ML Project/
│
├── data/                    # Raw VitalDB files (not committed to git)
│   └── [Downloaded VitalDB CSVs and case files]
│
├── processed/               # Cleaned, labeled datasets ready for ML
│   └── [Feature-engineered CSVs with hypotension labels]
│
├── models/                  # Saved trained models
│   └── [XGBoost, LSTM, or ensemble models]
│
├── results/                 # Evaluation outputs, plots, reports
│   ├── confusion_matrices/
│   ├── shap_explanations/
│   └── clinical_metrics/
│
├── src/                     # Source code (to be created)
│   ├── data_loading.py      # VitalDB data ingestion
│   ├── preprocessing.py     # Signal cleaning, resampling
│   ├── feature_engineering.py
│   ├── labeling.py          # Hypotension event labeling
│   ├── model_training.py
│   ├── evaluation.py        # Clinical safety metrics
│   └── explainability.py    # SHAP values, feature importance
│
├── notebooks/               # Jupyter notebooks for exploration
│
├── requirements.txt         # Python dependencies
├── .gitignore              # Exclude large data files
└── README.md               # This file
```

---

## 🚀 Setup Instructions

### 1. Environment Setup

**Requires Python 3.9 or higher**

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Acquisition

Download VitalDB data using the `vitaldb` Python package or from the official website:

- https://vitaldb.net/dataset/

Place raw files in the `/data` directory.

### 3. Run Pipeline

(To be implemented in subsequent development phases)

---

## 🎯 Clinical Safety Requirements

This is a **medical AI system**, not a typical ML project. We enforce:

1. **Zero False Negatives Priority**

   - Recall ≥ 1.0 for hypotensive events
   - Better to have false positives than miss critical events

2. **Explainability is Mandatory**

   - Every prediction must be interpretable using SHAP values
   - Clinicians need to see which vitals drove the alert

3. **Prospective Time Constraints**

   - Features must use ONLY past data (no data leakage)
   - Predictions 1-3 minutes before hypotension onset

4. **CPU-Optimized**
   - All code runs locally without GPU requirements
   - Real-time inference feasibility (less than 1 second per prediction)

---

## 📈 Evaluation Metrics

Standard ML metrics are **insufficient** for medical applications. We report:

- **Sensitivity (Recall):** Primary metric—must be maximized
- **Specificity:** Balance false alarms
- **PPV (Precision):** Proportion of alerts that are true positives
- **NPV:** Confidence when predicting "safe"
- **Lead Time:** Average warning time before event
- **Alert Rate:** Alarms per hour (clinical acceptability)

---

## 🤝 Collaboration Model

- **Cursor (AI):** Technical implementation, code optimization, ML pipeline
- **Human Team:** Medical interpretation, clinical validation, decision-making

**Cursor Guidelines:**

- Never hallucinate medical knowledge—cite sources or ask humans
- Maintain full data traceability (raw → processed → predictions)
- Write clean, commented code that medical professionals can review
- Prioritize safety and reproducibility over performance

---

## 📝 Development Roadmap

**Phase 1:** Data exploration & preprocessing ✅ (Setup complete)  
**Phase 2:** Hypotension event labeling (clinical definition)  
**Phase 3:** Feature engineering (rolling stats, trends, anesthetic effects)  
**Phase 4:** Model training (XGBoost baseline, LSTM for temporal patterns)  
**Phase 5:** Clinical evaluation (safety metrics, SHAP explanations)  
**Phase 6:** Real-time deployment considerations

---

## 📚 References

- VitalDB: https://vitaldb.net/
- Hypotension definition: MAP less than 65 mmHg for ≥1 minute (Walsh et al., Anesthesiology 2013)
- Clinical context: Preventing postoperative complications through predictive monitoring

---

## ⚠️ Disclaimer

This is a research project. **Not approved for clinical use.** All predictions must be validated by licensed healthcare professionals.

---

**Last Updated:** October 2025
