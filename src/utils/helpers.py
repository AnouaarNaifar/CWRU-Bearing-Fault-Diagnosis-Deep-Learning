"""
Utility Functions Module
Various helper functions for the application
"""

import os
import pickle
import torch
import numpy as np
from joblib import load
from config.config import CLASSES


def load_model_weights(model, model_path, device):
    """
    Load pre-trained model weights
    
    Args:
        model: Model instance
        model_path: Path to model weights
        device: torch device
        
    Returns:
        Loaded model or None
    """
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    return None


def load_scaler(scaler_path):
    """
    Load fitted StandardScaler
    
    Args:
        scaler_path: Path to scaler file
        
    Returns:
        Scaler object
    """
    if os.path.exists(scaler_path):
        try:
            return load(scaler_path)
        except Exception as e:
            print(f"Error loading scaler: {e}")
            return None
    return None


def load_test_results(results_path):
    """
    Load precomputed test results
    
    Args:
        results_path: Path to results pickle file
        
    Returns:
        Results dictionary or None
    """
    if os.path.exists(results_path):
        try:
            with open(results_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading results: {e}")
            return None
    return None


def save_results(results, output_path):
    """
    Save results to pickle file
    
    Args:
        results: Results dictionary
        output_path: Path to save results
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(results, f)


def get_class_color(class_name):
    """
    Get color for bearing fault class
    
    Args:
        class_name: Name of bearing class
        
    Returns:
        Hex color code
    """
    color_map = {
        "Normal": "#2ecc71",
        "Inner Race Fault": "#e74c3c",
        "Outer Race Fault": "#f39c12",
        "Ball Fault": "#9b59b6"
    }
    return color_map.get(class_name, "#3498db")
