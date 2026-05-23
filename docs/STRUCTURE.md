# 📁 Project Structure & Organization

## Current Project Layout

```
PROJECT_V03/                                   ← Root directory
│
├─ 🔧 ROOT LEVEL (Application & Configuration)
│  ├── app.py                                 Main Streamlit dashboard application
│  ├── requirements.txt                       Python dependencies
│  ├── save_artifacts.py                      Script to save model & metrics
│  └── .streamlit/
│     └── config.toml                         Streamlit configuration
│
├─ ⚙️ config/                                 Configuration (centralized parameters)
│  ├── __init__.py
│  └── config.py                              All constants and settings
│
├─ 💻 src/                                    Source code (modular)
│  ├── __init__.py
│  ├── app/                                   Streamlit utilities
│  ├── models/
│  │  ├── __init__.py
│  │  └── architecture.py                     CNN model definition
│  └── utils/
│     ├── __init__.py
│     ├── data_loader.py                      Signal loading and preprocessing
│     └── helpers.py                          Utility functions
│
├─ 📊 CWRU_dataset/                           Bearing data (current location)
│  ├── cwru_csv/                              CSV signal files
│  │  ├── normal/
│  │  ├── inner_race/
│  │  ├── outer_race/
│  │  └── ball/
│  └── cwru_data/                             MATLAB signal files
│     ├── normal.mat
│     ├── inner_race.mat
│     ├── outer_race.mat
│     └── ball.mat
│
├─ 📓 notebooks/                              Jupyter Notebooks
│  └── DL_CWRU_bearing_fault_diagnosis.ipynb Model training & evaluation
│
├─ 📖 docs/                                   Documentation (this folder)
│  ├── README.md                              📋 Quick start & overview
│  ├── ARCHITECTURE.md                        🏗️ Technical details (you are here)
│  ├── STRUCTURE.md                           📁 Project structure
│  ├── ORGANIZATION.md                        (DEPRECATED - see STRUCTURE.md)
│  └── PROJECT_STRUCTURE.md                   (DEPRECATED - see STRUCTURE.md)
│
├─ 📈 outputs/                                Results, models & artifacts
│  ├── bearing_cnn_best.pt                    ⭐ Trained model weights
│  ├── scaler.pkl                             Fitted StandardScaler
│  ├── results.pkl                            Test metrics & predictions
│  ├── config.pkl                             Training configuration
│  ├── history.pkl                            Training history
│  ├── confusion_matrix.png                   Confusion matrix visualization
│  ├── roc_curves.png                         ROC curve plots
│  ├── training_curves.png                    Loss/accuracy curves
│  ├── learning_rate_schedule.png             LR schedule visualization
│  ├── per_class_metrics.png                  Per-class performance
│  └── confidence_distribution.png            Confidence score distribution
│
└─ ✅ tests/                                  Unit tests (optional)
   ├── __init__.py
   ├── test_model.py
   ├── test_data_loader.py
   └── test_preprocessing.py
```

---

## File Organization Recommendations

### ✅ Current Structure (Working Setup)

Your project is currently **working well** with this structure. Files are easily accessible and the app runs smoothly.

**Advantages:**
- `app.py` at root → Easy to launch
- Data in `CWRU_dataset/` → Clear data organization
- Models in `outputs/` → Easy to access trained weights

### 📋 Proposed Structure (For Future Scaling)

If your project grows, consider this improved organization:

```
PROJECT_V03/
├── app.py                                    ← Keep here
├── requirements.txt                          ← Keep here
├── config/
│  └── config.py
├── src/
│  ├── models/
│  │  └── architecture.py
│  └── utils/
│     ├── data_loader.py
│     └── helpers.py
├── data/                                     ← NEW: Rename from CWRU_dataset
│  ├── raw/
│  │  ├── cwru_csv/
│  │  └── cwru_data/
│  └── processed/
├── notebooks/
│  └── DL_CWRU_bearing_fault_diagnosis.ipynb
├── outputs/                                  ← Keep here
│  ├── models/
│  │  └── bearing_cnn_best.pt
│  ├── results/
│  │  ├── scaler.pkl
│  │  └── results.pkl
│  └── logs/
├── docs/
│  ├── README.md
│  ├── ARCHITECTURE.md
│  └── STRUCTURE.md
└── tests/
   ├── test_model.py
   └── test_data_loader.py
```

---

## Key Directories Explained

### 🔧 Root Level
- **app.py** - Main Streamlit dashboard application
- **requirements.txt** - Python package dependencies
- **save_artifacts.py** - Utility to save model and metrics after training

### ⚙️ config/
Centralized configuration for all parameters:
- Model hyperparameters (batch size, learning rate, etc.)
- Window size and preprocessing parameters
- File paths and constants
- Color maps and class definitions

### 💻 src/
Modular source code organized by function:
- **models/architecture.py** - CNN model definition
- **utils/data_loader.py** - Signal loading and preprocessing
- **utils/helpers.py** - Shared utility functions

### 📊 CWRU_dataset/ (or data/)
Raw bearing vibration data:
- **cwru_csv/** - CSV format signal files organized by bearing condition
- **cwru_data/** - MATLAB format signal files

### 📓 notebooks/
Jupyter Notebooks for development:
- Training loop implementation
- Model evaluation
- Data exploration
- Metric visualization

### 📖 docs/
Project documentation:
- **README.md** - Quick start, features, troubleshooting
- **ARCHITECTURE.md** - Model details, training config, data preprocessing
- **STRUCTURE.md** - Project organization (this file)

### 📈 outputs/
Trained models and results:
- **Models/** - Saved model weights (.pt)
- **Results/** - Metrics, scalers, predictions
- **Logs/** - Training history and metadata

---

## File Size Overview

```
Large Files (model weights):
├── bearing_cnn_best.pt          ~500 KB
├── CWRU_dataset/cwru_csv/       ~200 MB
├── CWRU_dataset/cwru_data/      ~150 MB

Medium Files (pickled objects):
├── scaler.pkl                   ~1 KB
├── results.pkl                  ~50 KB
├── history.pkl                  ~100 KB

Small Files (metadata & code):
├── app.py                       ~20 KB
├── config.py                    ~5 KB
├── architecture.py              ~5 KB

Visualization files:
├── *.png images                 ~500 KB-1 MB each
```

---

## Important File Paths (for reference in code)

```python
# Configuration
config.py                      ← All constants and parameters

# Model & Data Loading
MODEL_PATH = "outputs/bearing_cnn_best.pt"
SCALER_PATH = "outputs/scaler.pkl"
RESULTS_PATH = "outputs/results.pkl"

# Data Directories
CWRU_CSV_DIR = "CWRU_dataset/cwru_csv"
CWRU_DATA_DIR = "CWRU_dataset/cwru_data"

# Outputs
OUTPUTS_DIR = "outputs"
```

---

## Git Ignore Recommendations

If version controlling this project, add to `.gitignore`:

```
# Jupyter
.ipynb_checkpoints/
*.ipynb_checkpoints

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python

# Virtual Environment
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Large data files (optional, can track data separately)
CWRU_dataset/
*.mat

# Model outputs (optional, track separately)
outputs/*.pt
outputs/*.pkl
outputs/*.png
```

---

## Migration Path (If Reorganizing)

### Option 1: Keep Current Structure (Recommended)

Your current structure is clean and working. No changes needed unless:
- Project becomes much larger
- Multiple team members contributing
- Need for strict modularity

**Pros:**
- ✅ Works as-is
- ✅ Easy to navigate
- ✅ All files accessible

**Cons:**
- ❌ Less organized as project grows
- ❌ Mixed data and code at root level

### Option 2: Gradual Refactoring

If you want to reorganize:

**Step 1:** Create new folder structure
```bash
mkdir -p data/raw
mkdir -p data/processed
mkdir -p outputs/models
mkdir -p outputs/results
mkdir -p outputs/logs
```

**Step 2:** Move data
```bash
mv CWRU_dataset/cwru_csv data/raw/
mv CWRU_dataset/cwru_data data/raw/
```

**Step 3:** Move notebooks
```bash
mkdir -p notebooks
mv *.ipynb notebooks/
```

**Step 4:** Update imports in app.py
```python
# Change from: CWRU_CSV_DIR = "CWRU_dataset/cwru_csv"
# To: CWRU_CSV_DIR = "data/raw/cwru_csv"
```

**Step 5:** Test everything still works
```bash
streamlit run app.py
```

---

## Best Practices

### ✅ DO:
- Keep `app.py` at project root for easy access
- Use relative paths (for portability)
- Store config in `config.py` (not hardcoded)
- Document file changes in version control
- Keep data separate from code

### ❌ DON'T:
- Hardcode absolute paths
- Mix large data files with source code
- Put temporary files in root
- Create deeply nested folders
- Leave IDE/cache files in version control

---

## Quick Reference: File Locations

| What | Where |
|------|-------|
| Run the app | `streamlit run app.py` |
| Modify settings | `config/config.py` |
| Train the model | `notebooks/DL_CWRU_bearing_fault_diagnosis.ipynb` |
| View model code | `src/models/architecture.py` |
| Load data | `src/utils/data_loader.py` |
| Saved model | `outputs/bearing_cnn_best.pt` |
| Test data | `CWRU_dataset/cwru_csv/` |
| Help & docs | `docs/README.md` |

---

**Last Updated**: 2026  
**Status**: Organized ✓  
**Recommended**: Keep current structure (works well)
