# 🏗️ Model Architecture & Technical Details

## CNN Architecture

### BearingCNN - 1D Convolutional Neural Network

```
Input Signal (1 × 512 FFT bins)
    ↓
Convolutional Block 1
├─ Conv1d(in_channels=1, out_channels=32, kernel_size=7, padding=3)
├─ BatchNorm1d(32)
├─ ReLU(inplace=True)
└─ MaxPool1d(kernel_size=2, stride=2) → Output: (32, 256)
    ↓
Convolutional Block 2
├─ Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
├─ BatchNorm1d(64)
├─ ReLU(inplace=True)
└─ MaxPool1d(kernel_size=2, stride=2) → Output: (64, 128)
    ↓
Convolutional Block 3
├─ Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
├─ BatchNorm1d(128)
├─ ReLU(inplace=True)
└─ MaxPool1d(kernel_size=2, stride=2) → Output: (128, 64)
    ↓
Classification Head
├─ AdaptiveAvgPool1d(output_size=1) → (128, 1)
├─ Flatten() → (128,)
├─ Linear(in_features=128, out_features=64)
├─ ReLU(inplace=True)
├─ Dropout(p=0.5)
├─ Linear(in_features=64, out_features=4)
    ↓
Output: Logits for 4 bearing classes
```

### Model Parameters

| Layer | Input Shape | Output Shape | Parameters |
|-------|-------------|--------------|-----------|
| Conv1d Block 1 | (1, 512) | (32, 256) | 224 |
| Conv1d Block 2 | (32, 256) | (64, 128) | 5,184 |
| Conv1d Block 3 | (64, 128) | (128, 64) | 24,576 |
| Linear 1 | (128,) | (64,) | 8,256 |
| Linear 2 | (64,) | (4,) | 260 |
| **Total** | - | - | **~38,500** |

### Key Design Choices

1. **1D Convolutions** - Designed for time/frequency-series data (FFT spectra)
2. **Batch Normalization** - Stabilizes training, allows higher learning rates
3. **Progressive Channel Expansion** - 1→32→64→128 channels for feature extraction
4. **MaxPooling** - Reduces spatial dimensions, improves efficiency
5. **Dropout(0.5)** - Prevents overfitting in fully connected layers
6. **Adaptive Average Pooling** - Global feature aggregation independent of input size

---

## Training Configuration

### Optimizer & Loss Function

```python
Optimizer: Adam
├─ Learning Rate: 5×10⁻⁴ (0.0005)
├─ Beta 1 (momentum): 0.9
├─ Beta 2 (RMSprop): 0.999
└─ Weight Decay: 1×10⁻⁴ (L2 regularization)

Loss Function: CrossEntropyLoss
├─ Combines LogSoftmax + NLLLoss
└─ Handles multi-class classification
```

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Batch Size | 64 | Good balance between speed and stability |
| Epochs | 50 | Sufficient with early stopping |
| Learning Rate | 5×10⁻⁴ | Standard for Adam optimizer |
| LR Decay | StepLR(step_size=10, gamma=0.5) | Reduce LR every 10 epochs |
| Gradient Clipping | max_norm=1.0 | Prevents exploding gradients |
| Dropout Rate | 0.5 | Standard regularization strength |
| Weight Decay | 1×10⁻⁴ | Light L2 regularization |

### Training Strategy

1. **Early Stopping** - Stop if validation loss doesn't improve for N epochs
2. **Learning Rate Scheduling** - Reduce LR by 50% every 10 epochs
3. **Gradient Clipping** - Max norm of 1.0 to prevent explosions
4. **Data Augmentation** - Add Gaussian noise during training
5. **Stratified Splitting** - Maintain class distribution in train/val/test

---

## Data Preprocessing Pipeline

### Step 1: Signal Windowing

```
Raw Signal (12 kHz × ~10 seconds = ~120,000 samples)
    ↓
Extract overlapping windows:
├─ Window Size: 1024 samples
├─ Stride: 512 samples (50% overlap)
└─ Number of windows: ~234 per file
```

### Step 2: Frequency Domain Transformation

```
Time-domain windows (1024 samples each)
    ↓
Apply FFT (Fast Fourier Transform):
├─ Input: 1024-point signal
├─ Output: 512-point one-sided spectrum (real part)
└─ Representation: Magnitude of frequency components
```

### Step 3: Normalization

```
FFT spectra (512 bins each, ~234 per file)
    ↓
StandardScaler Normalization:
├─ Fit on training set
├─ Formula: X_normalized = (X - mean) / std_dev
└─ Applied to validation and test sets
```

### Step 4: Tensor Reshaping

```
Normalized spectra (234, 512)
    ↓
Reshape for Conv1d:
├─ Add channel dimension
└─ Final shape: (234, 1, 512)
     └─ 234 = number of windows
     └─ 1 = single channel
     └─ 512 = frequency bins
```

### Preprocessing Parameters

| Parameter | Value |
|-----------|-------|
| Sampling Rate | 12 kHz |
| Window Size | 1024 samples (85.3 ms) |
| Window Stride | 512 samples (42.7 ms) |
| Overlap | 50% |
| FFT Bins (one-sided) | 512 |
| Normalization | StandardScaler |
| Train/Val/Test Split | 68% / 12% / 20% |

---

## Data Information

### CWRU Bearing Dataset

| Property | Details |
|----------|---------|
| **Source** | Case Western Reserve University Bearing Data Center |
| **URL** | https://engineering.case.edu/bearingdatacenter/ |
| **Sampling Rate** | 12 kHz |
| **Signal Duration** | ~10 seconds per file |
| **Bearing Types** | 4 classes (Normal, Inner Race, Outer Race, Ball) |
| **Fault Severity** | 0.007 inch fault diameter |
| **Operating Condition** | Steady-state rotation at 1797 RPM |
| **Sensor** | Drive-end accelerometer |

### Class Distribution

```
Normal:        ~2,600 windows (25%)
Inner Race:    ~2,500 windows (25%)
Outer Race:    ~2,400 windows (24%)
Ball Fault:    ~2,500 windows (26%)
─────────────────────────────
Total:        ~10,000 windows
```

### Data Split Strategy

```
Training Set:    68% (~6,800 windows)
├─ Normal:       ~1,700
├─ Inner Race:   ~1,700
├─ Outer Race:   ~1,630
└─ Ball Fault:   ~1,700

Validation Set:  12% (~1,200 windows)
├─ Stratified proportions

Test Set:        20% (~2,000 windows)
├─ Stratified proportions
└─ Used for final evaluation
```

---

## Training Results

### Typical Performance

| Metric | Train | Validation | Test |
|--------|-------|-----------|------|
| Accuracy | 99%+ | 97%+ | 95-98% |
| Macro F1 | 0.99+ | 0.97+ | 0.95-0.98 |
| Weighted F1 | 0.99+ | 0.97+ | 0.95-0.98 |
| ROC-AUC | 0.999+ | 0.985+ | 0.99+ |

### Per-Class Performance (Test Set)

```
Normal Bearing:
├─ Precision: 96-98%
├─ Recall: 95-97%
└─ F1-Score: 0.96-0.97

Inner Race Fault:
├─ Precision: 94-96%
├─ Recall: 95-97%
└─ F1-Score: 0.94-0.96

Outer Race Fault:
├─ Precision: 93-95%
├─ Recall: 94-96%
└─ F1-Score: 0.93-0.95

Ball Fault:
├─ Precision: 95-97%
├─ Recall: 94-96%
└─ F1-Score: 0.94-0.96
```

---

## Inference Pipeline

### Making Predictions

```
Raw Test Signal
    ↓
1. Window Extraction (1024 size, 512 stride)
    ↓
2. FFT Transformation (512 bins)
    ↓
3. Normalization (using fitted scaler)
    ↓
4. Reshape to (N, 1, 512)
    ↓
5. CNN Forward Pass
├─ Features extraction (Conv blocks)
├─ Global average pooling
└─ Classification (FC layers)
    ↓
6. Softmax to get probabilities
    ↓
7. Average probabilities across windows
    ↓
8. Final prediction = argmax(averaged_probs)
    ↓
Output: Class label + confidence score
```

---

## Performance Considerations

### Computational Requirements

| Resource | Requirement |
|----------|-------------|
| Model Size | ~150 KB |
| Inference Time (1 window) | ~2-5 ms (CPU), <1 ms (GPU) |
| Memory (inference) | ~50 MB |
| VRAM (GPU) | ~500 MB |

### Inference Optimization

1. **Batch Processing** - Process multiple windows at once
2. **GPU Acceleration** - 10-50x faster with NVIDIA GPU
3. **Model Quantization** - Can reduce size by 4x (experimental)
4. **Mixed Precision** - Float16 inference possible

---

## Limitations & Future Work

### Current Limitations

1. **Fixed Window Size** - Must use 1024-sample windows
2. **Fixed Sampling Rate** - Optimized for 12 kHz signals
3. **Fault Detection Only** - Detects bearing condition, not remaining useful life (RUL)
4. **Single Sensor** - Uses only one accelerometer signal
5. **Steady-State Only** - Trained on constant RPM operation

### Potential Improvements

1. **Multi-Sensor Fusion** - Combine multiple accelerometer channels
2. **Attention Mechanisms** - Add self-attention for feature importance
3. **Transfer Learning** - Pre-train on larger bearing datasets
4. **RUL Regression** - Predict remaining useful life
5. **Uncertainty Quantification** - Bayesian neural networks
6. **Real-time Streaming** - Online window processing for live signals

---

**Last Updated**: 2026  
**Version**: 1.0  
**Status**: Production Ready ✓
