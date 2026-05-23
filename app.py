"""
CWRU Bearing Fault Diagnosis - Streamlit Dashboard
Interactive web application for bearing fault diagnosis using CNN model

Authors: Anouaar NAIFAR & Majd AYADI
Institution: ENETCOM (2IDSD)
Semester: S2 - 2026
"""

import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import loadmat
from scipy.fft import fft
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score, accuracy_score, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

# ============================================================================
# PROJECT PATHS - Using absolute paths for robustness
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CWRU_CSV_DIR = PROJECT_ROOT / "cwru_csv"
CWRU_DATA_DIR = PROJECT_ROOT / "cwru_data"

# Model and data files
MODEL_PATH = OUTPUTS_DIR / "bearing_cnn_best.pt"
SCALER_PATH = OUTPUTS_DIR / "scaler.pkl"
RESULTS_PATH = OUTPUTS_DIR / "results.pkl" 

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Bearing Fault Diagnosis - CNN",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

WINDOW = 1024
STRIDE = 512
N_FFT_HALF = WINDOW // 2
BATCH_SIZE = 64
DROPOUT_RATE = 0.5

CLASSES = ["Normal", "Inner Race Fault", "Outer Race Fault", "Ball Fault"]
NUM_CLASSES = len(CLASSES)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_MAP = {
    "Normal": "#2ecc71",
    "Inner Race Fault": "#e74c3c",
    "Outer Race Fault": "#f39c12",
    "Ball Fault": "#9b59b6"
}

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class ConvBlock(nn.Module):
    """Convolutional block with batch norm, activation, and pooling"""
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class BearingCNN(nn.Module):
    """1D CNN for bearing fault diagnosis"""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(1, 32, kernel_size=7),
            ConvBlock(32, 64, kernel_size=5),
            ConvBlock(64, 128, kernel_size=3),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        features = self.features(x)
        logits = self.classifier(features)
        return logits


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_resource
def load_model():
    """Load trained model"""
    model = BearingCNN(num_classes=NUM_CLASSES).to(DEVICE)
    
    if MODEL_PATH.exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        return model
    else:
        st.warning("⚠️ Model file not found at: " + str(MODEL_PATH))
        return None


@st.cache_resource
def load_scaler():
    """Load fitted scaler"""
    from joblib import load
    
    if SCALER_PATH.exists():
        return load(SCALER_PATH)
    else:
        # Create dummy scaler if not available
        st.warning("⚠️ Scaler not found at: " + str(SCALER_PATH))
        return StandardScaler()


def load_signal_from_mat(mat_file):
    """Load DE_time signal from MATLAB file"""
    try:
        data = loadmat(mat_file)
        key = [k for k in data.keys() if "DE_time" in k][0]
        signal = data[key].flatten().astype(np.float64)
        return signal
    except Exception as e:
        st.error(f"Error loading MAT file: {e}")
        return None


def make_windows(signal, window_size=WINDOW, stride=STRIDE):
    """Extract overlapping windows and compute FFT spectra"""
    X = []
    n_half = window_size // 2

    for start in range(0, len(signal) - window_size, stride):
        seg = signal[start : start + window_size]
        spectrum = np.abs(fft(seg))[:n_half]
        X.append(spectrum)

    return np.array(X, dtype=np.float32)


def preprocess_signal(signal, scaler):
    """Preprocess signal: windowing, FFT, normalization"""
    # Extract windows
    X = make_windows(signal)
    
    if len(X) == 0:
        return None
    
    # Normalize
    X = scaler.transform(X).astype(np.float32)
    
    # Reshape for Conv1D
    X = X[:, np.newaxis, :]
    
    return X


@st.cache_data
def load_test_results():
    """Load precomputed test results"""
    
    if RESULTS_PATH.exists():
        import pickle
        with open(RESULTS_PATH, 'rb') as f:
            return pickle.load(f)
    return None


def predict_signal(model, signal_array, scaler):
    """Make prediction on preprocessed signal"""
    if model is None:
        return None, None
    
    # Preprocess
    X = preprocess_signal(signal_array, scaler)
    
    if X is None:
        return None, None
    
    # Convert to tensor
    X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    
    # Predict
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    
    # Average probabilities across windows
    avg_probs = probs.mean(axis=0)
    pred_class = np.argmax(avg_probs)
    
    return pred_class, avg_probs


def get_signal_statistics(signal):
    """Compute signal statistics"""
    return {
        "Mean": np.mean(signal),
        "Std Dev": np.std(signal),
        "Min": np.min(signal),
        "Max": np.max(signal),
        "RMS": np.sqrt(np.mean(signal**2)),
        "Peak-to-Peak": np.max(signal) - np.min(signal)
    }


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

st.sidebar.title("🔧 Bearing Fault Diagnosis")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Dashboard", "🎯 Prediction", "📈 Model Performance", "ℹ️ About"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**CWRU Bearing Fault Diagnosis**\n\n"
    "A deep learning system for classifying bearing conditions using "
    "1D CNN on FFT-extracted features from vibration signals."
)

# ============================================================================
# PAGE: HOME
# ============================================================================

if page == "🏠 Home":
    st.title("🔧 Bearing Fault Diagnosis System")
    st.markdown("### CNN-Based Fault Classification")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        #### System Overview
        
        This application provides an interactive interface for diagnosing bearing faults using 
        a **1D Convolutional Neural Network (CNN)** trained on the **CWRU Bearing Dataset**.
        
        **Features:**
        - 🎯 Real-time signal prediction and classification
        - 📊 Comprehensive model performance metrics
        - 📈 Visualization of training history and ROC curves
        - 🔍 Signal analysis and statistics
        - 💾 Support for MATLAB (.mat) and CSV files
        
        #### Bearing Fault Classes
        """)
        
        col_normal, col_inner, col_outer, col_ball = st.columns(4)
        
        with col_normal:
            st.metric("Normal", "🟢", help="Healthy bearing")
        with col_inner:
            st.metric("Inner Race Fault", "🔴", help="Inner ring degradation")
        with col_outer:
            st.metric("Outer Race Fault", "🟠", help="Outer ring degradation")
        with col_ball:
            st.metric("Ball Fault", "🟣", help="Ball degradation")
    
    with col2:
        st.markdown("""
        #### Quick Stats
        - **Model Type**: 1D CNN
        - **Input Features**: 512 FFT bins
        - **Training Epochs**: 50
        - **Batch Size**: 64
        - **Device**: """ + ("GPU ✓" if torch.cuda.is_available() else "CPU"))
    
    st.markdown("---")
    
    st.markdown("""
    #### How It Works
    
    1. **Signal Acquisition**: Load vibration signals from bearing sensors
    2. **Feature Extraction**: Convert time-domain signals to frequency-domain using FFT
    3. **Normalization**: Standardize features using pre-fitted scaler
    4. **Model Inference**: Pass features through trained CNN
    5. **Classification**: Predict bearing fault type with confidence scores
    """)


# ============================================================================
# PAGE: DASHBOARD
# ============================================================================

elif page == "📊 Dashboard":
    st.title("📊 Model Performance Dashboard")
    
    results = load_test_results()
    
    if results is None:
        st.warning("⚠️ Test results not found. Please run model evaluation first.")
    else:
        # Key Metrics
        st.markdown("### Key Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Accuracy",
                f"{results['accuracy']:.2%}",
                delta=f"{results['accuracy']*100:.1f}%"
            )
        
        with col2:
            st.metric(
                "Macro F1-Score",
                f"{results['f1_macro']:.4f}",
                delta=f"+{results['f1_macro']:.3f}"
            )
        
        with col3:
            st.metric(
                "Weighted F1",
                f"{results['f1_weighted']:.4f}",
                delta=f"+{results['f1_weighted']:.3f}"
            )
        
        with col4:
            st.metric(
                "ROC-AUC (Macro)",
                f"{results['roc_auc_macro']:.4f}",
                delta=f"+{results['roc_auc_macro']:.3f}"
            )
        
        st.markdown("---")
        
        # Confusion Matrix
        st.markdown("### Confusion Matrix")
        
        cm = results['confusion_matrix']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            cbar_kws={'label': 'Count'},
            ax=ax,
            annot_kws={'size': 12, 'weight': 'bold'}
        )
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix - Test Set', fontsize=14, fontweight='bold')
        
        st.pyplot(fig)
        
        # Per-class Metrics
        st.markdown("---")
        st.markdown("### Per-Class Performance")
        
        y_true = results['y_true']
        y_pred = results['y_pred']
        
        report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
        
        report_df = pd.DataFrame({
            'Class': CLASSES,
            'Precision': [report[cls]['precision'] for cls in CLASSES],
            'Recall': [report[cls]['recall'] for cls in CLASSES],
            'F1-Score': [report[cls]['f1-score'] for cls in CLASSES],
            'Support': [int(report[cls]['support']) for cls in CLASSES]
        })
        
        st.dataframe(report_df, use_container_width=True)
        
        # ROC Curves
        st.markdown("---")
        st.markdown("### ROC Curves (One-vs-Rest)")
        
        y_proba = results['y_proba']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for i, class_name in enumerate(CLASSES):
            # Create binary labels for this class
            y_binary = (y_true == i).astype(int)
            fpr, tpr, _ = roc_curve(y_binary, y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, lw=2.5, label=f'{class_name} (AUC={roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title('ROC Curves - Multi-Class Classification', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)


# ============================================================================
# PAGE: PREDICTION
# ============================================================================

elif page == "🎯 Prediction":
    st.title("🎯 Signal Prediction & Analysis")
    
    model = load_model()
    scaler = load_scaler()
    
    if model is None:
        st.error("❌ Model not loaded. Cannot proceed with predictions.")
    else:
        st.markdown("### Upload or Select a Signal")
        
        # Tabs for different input methods
        tab1, tab2, tab3 = st.tabs(["📤 Upload File", "📂 Sample Data", "🔧 Manual Input"])
        
        # ===== TAB 1: Upload File =====
        with tab1:
            st.markdown("#### Upload MAT or CSV File")
            
            uploaded_file = st.file_uploader(
                "Choose a signal file",
                type=['mat', 'csv'],
                key='signal_upload'
            )
            
            signal_data = None
            
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith('.mat'):
                        # Save temporarily
                        import tempfile
                        with tempfile.NamedTemporaryFile(suffix='.mat', delete=False) as tmp:
                            tmp.write(uploaded_file.read())
                            signal_data = load_signal_from_mat(tmp.name)
                            os.unlink(tmp.name)
                    
                    elif uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file)
                        signal_data = df.iloc[:, 0].values
                    
                    if signal_data is not None:
                        st.success("✓ Signal loaded successfully")
                
                except Exception as e:
                    st.error(f"Error loading file: {e}")
        
        # ===== TAB 2: Sample Data =====
        with tab2:
            st.markdown("#### Load Sample Bearing Data")
            
            if CWRU_CSV_DIR.exists():
                bearing_types = [d.name for d in CWRU_CSV_DIR.iterdir() if d.is_dir()]
                selected_type = st.selectbox(
                    "Select bearing type",
                    bearing_types,
                    key='bearing_type_select'
                )
                
                if selected_type:
                    type_dir = CWRU_CSV_DIR / selected_type
                    csv_files = [f.name for f in type_dir.glob('*.csv') if 'RPM' not in f.name]
                    
                    if csv_files:
                        selected_file = st.selectbox(
                            "Select signal file",
                            csv_files,
                            key='csv_file_select'
                        )
                        
                        if selected_file:
                            file_path = type_dir / selected_file
                            df = pd.read_csv(file_path)
                            signal_data = df.iloc[:, 0].values
                            st.success("✓ Sample signal loaded")
            else:
                st.info("Sample data directory not found at: " + str(CWRU_CSV_DIR))
        
        # ===== TAB 3: Manual Input =====
        with tab3:
            st.markdown("#### Generate Synthetic Signal")
            
            signal_type = st.selectbox(
                "Signal type",
                ["Sine Wave", "Noise", "Combined"],
                key='signal_type_select'
            )
            
            if st.button("Generate Signal", key='generate_btn'):
                if signal_type == "Sine Wave":
                    t = np.linspace(0, 1, 12000)
                    signal_data = np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.randn(12000)
                
                elif signal_type == "Noise":
                    signal_data = np.random.randn(12000)
                
                else:  # Combined
                    t = np.linspace(0, 1, 12000)
                    signal_data = np.sin(2 * np.pi * 10 * t) + 0.3 * np.random.randn(12000)
                
                st.success("✓ Synthetic signal generated")
        
        # ===== PREDICTION & ANALYSIS =====
        if signal_data is not None:
            st.markdown("---")
            st.markdown("### Signal Analysis & Prediction")
            
            # Signal visualization
            fig, ax = plt.subplots(figsize=(14, 4))
            
            # Plot only first 5000 samples for clarity
            plot_samples = min(5000, len(signal_data))
            time_axis = np.linspace(0, plot_samples/12000, plot_samples)
            
            ax.plot(time_axis, signal_data[:plot_samples], linewidth=1.5, color='steelblue')
            ax.fill_between(time_axis, signal_data[:plot_samples], alpha=0.3, color='steelblue')
            ax.set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Acceleration (g)', fontsize=11, fontweight='bold')
            ax.set_title('Input Signal Waveform', fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            
            # Signal statistics
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### Signal Statistics")
                
                stats = get_signal_statistics(signal_data)
                
                stats_df = pd.DataFrame({
                    'Metric': list(stats.keys()),
                    'Value': [f"{v:.6f}" for v in stats.values()]
                })
                
                st.dataframe(stats_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("#### FFT Spectrum")
                
                # Compute FFT
                spectrum = np.abs(fft(signal_data))[:N_FFT_HALF]
                frequencies = np.linspace(0, 6000, N_FFT_HALF)  # 12kHz sampling, one-sided
                
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(frequencies, spectrum, linewidth=1, color='darkgreen')
                ax.fill_between(frequencies, spectrum, alpha=0.3, color='darkgreen')
                ax.set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
                ax.set_ylabel('Magnitude', fontsize=11, fontweight='bold')
                ax.set_title('FFT Spectrum', fontsize=13, fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
            
            # Make prediction
            st.markdown("---")
            
            with st.spinner('Making prediction...'):
                pred_class, probs = predict_signal(model, signal_data, scaler)
            
            if pred_class is not None:
                st.markdown("### Prediction Results")
                
                # Prediction summary
                pred_class_name = CLASSES[pred_class]
                confidence = probs[pred_class]
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown(f"""
                    #### Predicted Class
                    
                    **{pred_class_name}**
                    
                    **Confidence: {confidence:.2%}**
                    """)
                    
                    # Color-coded prediction
                    if confidence >= 0.8:
                        st.success(f"✓ High confidence ({confidence:.2%})")
                    elif confidence >= 0.6:
                        st.info(f"⚠ Medium confidence ({confidence:.2%})")
                    else:
                        st.warning(f"⚠ Low confidence ({confidence:.2%})")
                
                with col2:
                    st.markdown("#### Confidence Scores")
                    
                    # Probability bar chart
                    probs_df = pd.DataFrame({
                        'Bearing Type': CLASSES,
                        'Probability': probs
                    }).sort_values('Probability', ascending=True)
                    
                    fig, ax = plt.subplots(figsize=(10, 4))
                    
                    colors = [COLOR_MAP.get(cls, '#3498db') for cls in probs_df['Bearing Type']]
                    bars = ax.barh(probs_df['Bearing Type'], probs_df['Probability'], color=colors)
                    
                    # Add percentage labels
                    for i, (bar, prob) in enumerate(zip(bars, probs_df['Probability'])):
                        ax.text(prob + 0.01, i, f'{prob:.1%}', va='center', fontweight='bold')
                    
                    ax.set_xlabel('Probability', fontsize=11, fontweight='bold')
                    ax.set_xlim(0, 1.1)
                    ax.set_title('Class Probabilities', fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3, axis='x')
                    
                    st.pyplot(fig)


# ============================================================================
# PAGE: MODEL PERFORMANCE
# ============================================================================

elif page == "📈 Model Performance":
    st.title("📈 Model Performance Analysis")
    
    st.markdown("""
    ### Model Architecture
    
    **BearingCNN - 1D Convolutional Neural Network**
    
    - **Input Layer**: 1 channel × 512 FFT bins
    - **Block 1**: Conv1d(1→32, k=7) + BatchNorm + ReLU + MaxPool → (32, 256)
    - **Block 2**: Conv1d(32→64, k=5) + BatchNorm + ReLU + MaxPool → (64, 128)
    - **Block 3**: Conv1d(64→128, k=3) + BatchNorm + ReLU + MaxPool → (128, 64)
    - **Global Pooling**: AdaptiveAvgPool1d(1) → (128,)
    - **Classifier**: Linear(128→64) + ReLU + Dropout(0.5) + Linear(64→4)
    - **Output**: 4-class logits (softmax for probabilities)
    
    **Training Configuration:**
    - Optimizer: Adam (lr=5e-4, weight_decay=1e-4)
    - Loss Function: CrossEntropyLoss
    - Batch Size: 64
    - Epochs: 50 (with early stopping)
    - Learning Rate Schedule: StepLR (gamma=0.5, step_size=10)
    - Gradient Clipping: max_norm=1.0
    - Data Augmentation: Gaussian noise on training set
    """)
    
    st.markdown("---")
    
    st.markdown("""
    ### Data Preprocessing
    
    1. **Signal Windowing**: Extract 1024-sample windows with 512-sample stride
    2. **FFT Transformation**: Convert to frequency domain (one-sided spectrum)
    3. **Normalization**: StandardScaler fitted on training set
    4. **Train/Val/Test Split**: 68% / 12% / 20% (stratified)
    
    ### Dataset Information
    
    - **Source**: Case Western Reserve University Bearing Data Center
    - **Sampling Rate**: 12 kHz
    - **Bearing Conditions**: 4 classes (Normal, Inner Race, Outer Race, Ball)
    - **Signal Duration**: ~10 seconds per file
    - **Total Windows**: ~10,000+ samples
    """)
    
    st.markdown("---")
    
    st.markdown("""
    ### Performance Metrics Explanation
    
    **Accuracy**: Percentage of correct predictions among all predictions
    
    **Precision**: For each predicted class, what fraction was actually correct
    
    **Recall**: For each true class, what fraction did the model identify
    
    **F1-Score**: Harmonic mean of precision and recall (0-1 scale)
    
    **ROC-AUC**: Area under the receiver operating characteristic curve (0-1 scale)
    """)


# ============================================================================
# PAGE: ABOUT
# ============================================================================

elif page == "ℹ️ About":
    st.title("ℹ️ About This Application")
    
    st.markdown("""
    ## CWRU Bearing Fault Diagnosis System
    
    ### Project Overview
    
    This application implements a **deep learning system** for automated bearing fault 
    diagnosis using vibration signals from the **Case Western Reserve University (CWRU)** 
    Bearing Data Center.
    
    ### Problem Statement
    
    Bearing failures are a leading cause of equipment downtime in industrial applications. 
    Early detection of bearing faults enables:
    - Preventive maintenance scheduling
    - Reduced unplanned downtime
    - Extended equipment lifespan
    - Improved operational safety
    
    ### Solution Approach
    
    **1D Convolutional Neural Network (CNN)** architecture trained to classify bearing 
    conditions into four categories:
    
    - 🟢 **Normal**: Healthy bearing operation
    - 🔴 **Inner Race Fault**: Degradation of inner ring
    - 🟠 **Outer Race Fault**: Degradation of outer ring
    - 🟣 **Ball Fault**: Degradation of rolling elements
    
    ### Methodology
    
    1. **Data Acquisition**: Load acceleration signals from bearing vibration sensors
    2. **Feature Extraction**: Convert time-domain signals to frequency-domain using FFT
    3. **Data Preprocessing**: Normalize features and create stratified train/val/test splits
    4. **Model Training**: Optimize CNN with Adam optimizer and early stopping
    5. **Model Evaluation**: Compute comprehensive performance metrics
    6. **Deployment**: Interactive Streamlit dashboard for real-time predictions
    
    ### Technical Stack
    
    - **Deep Learning**: PyTorch
    - **Data Processing**: NumPy, Pandas, SciPy
    - **ML/Metrics**: Scikit-learn
    - **Visualization**: Matplotlib, Seaborn
    - **Web Framework**: Streamlit
    
    ### Dataset
    
    **CWRU Bearing Data Center**
    - Source: Case Western Reserve University
    - URL: https://engineering.case.edu/bearingdatacenter/
    - Signals: Drive-end accelerometer at 12 kHz sampling rate
    - Classes: 4 bearing conditions (Normal, Inner Race, Outer Race, Ball)
    
    ### Features
    
    ✅ Real-time signal prediction and classification
    ✅ Comprehensive model performance metrics
    ✅ Interactive signal visualization
    ✅ Statistical analysis of signals
    ✅ ROC curves and confusion matrices
    ✅ Support for multiple input formats (.mat, .csv)
    ✅ GPU acceleration support
    
    ### Author & References
    
    This project implements techniques from the machine learning and fault diagnosis literature:
    
    - He et al. (2015) - Deep Residual Learning for Image Recognition
    - LeCun et al. (1998) - Gradient-based learning applied to document recognition
    - Case Western Reserve University Bearing Data Center
    
    ### License
    
    This project is developed for educational and research purposes.
    """)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("💻 **Framework**: Streamlit")
    
    with col2:
        st.info("🔬 **Model**: PyTorch CNN")
    
    with col3:
        st.info("📊 **Data**: CWRU Dataset")


# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; font-size: 0.9em;'>
    <p><strong>Authors:</strong> Anouaar NAIFAR & Majd AYADI</p>
    <p>CWRU Bearing Fault Diagnosis © 2026 | Powered by Streamlit & PyTorch</p>
    <p>Device: """ + ("🚀 GPU" if torch.cuda.is_available() else "💻 CPU") + """</p>
    <p>ENETCOM - 2IDSD - Semester S2</p>
</div>
""", unsafe_allow_html=True)
