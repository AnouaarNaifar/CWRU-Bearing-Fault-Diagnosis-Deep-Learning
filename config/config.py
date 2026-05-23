# Configuration centralisée du projet

# Signal Processing Parameters
WINDOW_SIZE = 1024
STRIDE = 512
N_FFT_HALF = WINDOW_SIZE // 2
SAMPLING_RATE = 12000  # Hz

# Model Parameters
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.5

# Early Stopping Parameters
EARLY_STOP_PATIENCE = 10
EARLY_STOP_THRESHOLD = 1e-4

# Data Split Ratios
TEST_SIZE = 0.2
VAL_SIZE = 0.15
RANDOM_STATE = 42

# Classes
CLASSES = ["Normal", "Inner Race Fault", "Outer Race Fault", "Ball Fault"]
NUM_CLASSES = len(CLASSES)

# Paths
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"
MODELS_DIR = "outputs/models"
RESULTS_DIR = "outputs/results"
LOGS_DIR = "outputs/logs"

# Color mapping for visualization
COLOR_MAP = {
    "Normal": "#2ecc71",
    "Inner Race Fault": "#e74c3c",
    "Outer Race Fault": "#f39c12",
    "Ball Fault": "#9b59b6"
}

# Device configuration
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
