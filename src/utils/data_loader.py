"""
Data Loading and Preprocessing Module
"""

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.fft import fft
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from config.config import (
    WINDOW_SIZE, STRIDE, N_FFT_HALF, 
    TEST_SIZE, VAL_SIZE, RANDOM_STATE
)


def load_signal_from_mat(mat_file):
    """
    Load drive-end accelerometer signal from MATLAB file
    
    Args:
        mat_file: Path to .mat file
        
    Returns:
        1D numpy array of signal
    """
    try:
        data = loadmat(mat_file)
        key = [k for k in data.keys() if "DE_time" in k][0]
        signal = data[key].flatten().astype(np.float64)
        return signal
    except Exception as e:
        print(f"Error loading MAT file: {e}")
        return None


def make_windows(signal, label, window_size=WINDOW_SIZE, stride=STRIDE):
    """
    Extract overlapping windows and compute FFT spectra
    
    Args:
        signal: Input time-domain signal
        label: Class label
        window_size: Size of each window
        stride: Step between windows
        
    Returns:
        Tuple of (spectra list, labels list)
    """
    X, y = [], []
    n_half = window_size // 2

    for start in range(0, len(signal) - window_size, stride):
        seg = signal[start : start + window_size]
        spectrum = np.abs(fft(seg))[:n_half]
        X.append(spectrum)
        y.append(label)

    return X, y


def preprocess_signal(signal, scaler):
    """
    Preprocess signal: windowing, FFT, normalization
    
    Args:
        signal: Input signal
        scaler: Fitted StandardScaler
        
    Returns:
        Preprocessed array (N, 1, 512)
    """
    X = make_windows(signal, label=0)  # Label doesn't matter here
    
    if len(X[0]) == 0:
        return None
    
    # Convert to array
    X = np.array(X[0], dtype=np.float32)
    
    # Normalize
    X = scaler.transform(X).astype(np.float32)
    
    # Reshape for Conv1D
    X = X[:, np.newaxis, :]
    
    return X


def get_signal_statistics(signal):
    """
    Compute signal statistics
    
    Args:
        signal: Input signal array
        
    Returns:
        Dictionary of statistics
    """
    return {
        "Mean": np.mean(signal),
        "Std Dev": np.std(signal),
        "Min": np.min(signal),
        "Max": np.max(signal),
        "RMS": np.sqrt(np.mean(signal**2)),
        "Peak-to-Peak": np.max(signal) - np.min(signal)
    }
