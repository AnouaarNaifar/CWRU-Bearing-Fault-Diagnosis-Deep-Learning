# 🔧 CWRU Bearing Fault Diagnosis System

**Authors:** Anouaar NAIFAR & Majd AYADI  
**Institution:** ENETCOM 2IDSD - Semester S2  
**Course:** Deep Learning (DL)

A **professional-grade Streamlit dashboard** for bearing fault diagnosis using a 1D CNN deep learning model trained on CWRU bearing vibration signals.

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Model & Data Files
After training the notebook, add this code at the end:

```python
from save_artifacts import save_artifacts
save_artifacts(scaler, results)
```

This creates:
- ✅ `outputs/bearing_cnn_best.pt` - Trained model
- ✅ `outputs/scaler.pkl` - Fitted scaler
- ✅ `outputs/results.pkl` - Test metrics and predictions

### Step 3: Launch Dashboard
```bash
streamlit run app.py
```

Dashboard opens at: **`http://localhost:8501`**

---

## ✨ Key Features

### 🏠 **Home Tab**
- Project overview and system specifications
- Bearing fault classification overview
- Quick statistics and model information

### 📊 **Dashboard Tab**
- **Performance Metrics**: Accuracy, F1-Scores (Macro & Weighted), ROC-AUC
- **Confusion Matrix**: Heatmap visualization with misclassification analysis
- **Per-Class Performance**: Precision, recall, F1-score by bearing condition
- **ROC Curves**: One-vs-Rest curves for all 4 bearing types

### 🎯 **Prediction Tab** 
**Three input methods:**
1. 📤 **Upload File** - Upload .mat or .csv files
2. 📂 **Sample Data** - Browse CWRU sample data directory
3. 🔧 **Synthetic Signals** - Generate test signals (sine wave, noise, combined)

**Real-time Analysis:**
- 📈 Signal waveform plot (time-domain)
- 🎵 FFT spectrum visualization (frequency-domain)
- 📊 Statistical analysis (mean, std, RMS, peak-to-peak)
- 🎯 CNN prediction with confidence scores
- 📉 Per-class probability distribution chart

### 📈 **Model Performance Tab**
- Complete CNN architecture documentation
- Training configuration details
- Data preprocessing methodology
- Performance metrics explanation

### ℹ️ **About Tab**
- Project motivation and problem statement
- Solution approach and methodology
- Technical stack details
- Dataset references and citations

---

## ⚙️ Configuration & Troubleshooting

### Streamlit Configuration
```bash
# Run with specific port
streamlit run app.py --server.port 8502

# Run in server mode (no browser)
streamlit run app.py --server.headless true

# Enable detailed error messages
streamlit run app.py --client.showErrorDetails true
```

### Common Issues

| Issue | Solution |
|-------|----------|
| **"Model file not found"** | Train notebook first, then run `save_artifacts()` |
| **"ModuleNotFoundError"** | Run `pip install -r requirements.txt` |
| **"Port 8501 already in use"** | Use different port: `streamlit run app.py --server.port 8502` |
| **"Application running slowly"** | Check GPU: `python -c "import torch; print(torch.cuda.is_available())"` |

### System Requirements

**Minimum:**
- Python 3.8+
- 4 GB RAM
- 500 MB disk space

**Recommended:**
- Python 3.10+
- 8+ GB RAM
- GPU (NVIDIA with CUDA support for faster inference)

---

## 🔴 Bearing Fault Classes

The model classifies bearing conditions into 4 categories:

| Class | Type | Description | Color |
|-------|------|-------------|-------|
| 0 | Normal | Healthy bearing | 🟢 |
| 1 | Inner Race Fault | Inner ring degradation (0.007") | 🔴 |
| 2 | Outer Race Fault | Outer ring degradation (0.007") | 🟠 |
| 3 | Ball Fault | Rolling element degradation (0.007") | 🟣 |

**Expected Performance:**
- Accuracy: 95-98%
- Macro F1-Score: 0.95-0.98
- Weighted F1-Score: 0.95-0.98
- ROC-AUC: 0.99+

---

## 📚 Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Detailed model architecture, training configuration, and data preprocessing
- **[STRUCTURE.md](STRUCTURE.md)** - Project folder organization and file structure

---

## 📦 Dependencies

See `requirements.txt` for complete list:
- PyTorch 2.0+
- Streamlit 1.28+
- Scikit-learn 1.3+
- NumPy, Pandas, SciPy, Matplotlib, Seaborn

---

## 📖 References

1. **CWRU Bearing Data Center**: https://engineering.case.edu/bearingdatacenter/
2. **LeCun et al. (1998)**: Gradient-based learning applied to document recognition
3. **He et al. (2015)**: Deep Residual Learning for Image Recognition

---

**Status**: Production Ready ✓  
**License**: Educational and research use  
**Last Updated**: 2026
