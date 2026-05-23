"""
Helper script to save model artifacts for Streamlit dashboard
Run this after training the model in the notebook
"""

import pickle
import joblib
import os
from pathlib import Path

def save_artifacts(scaler, results):
    """
    Save scaler and test results for use in Streamlit app
    
    Args:
        scaler: Fitted StandardScaler object
        results: Dictionary containing test results from evaluate_model()
    """
    
    # Create outputs directory if it doesn't exist
    os.makedirs("outputs", exist_ok=True)
    
    # Save scaler
    scaler_path = "outputs/scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Save test results
    results_path = "outputs/test_results.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"✓ Test results saved to {results_path}")
    
    # Print summary
    print("\nArtifacts saved successfully!")
    print(f"- Scaler: {scaler_path}")
    print(f"- Results: {results_path}")
    print(f"- Model: outputs/bearing_cnn_best.pt")
    
    return True


# Instructions for notebook integration:
# =====================================
# After the evaluation cell in your notebook, add:
#
# # Save artifacts for Streamlit app
# save_artifacts(scaler, results)
#
# =====================================

if __name__ == "__main__":
    print("This is a helper module. Import and use save_artifacts() in your notebook.")
