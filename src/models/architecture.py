"""
Model Architecture Module
Contains 1D CNN model for bearing fault diagnosis
"""

import torch
import torch.nn as nn
from config.config import NUM_CLASSES, DROPOUT_RATE


class ConvBlock(nn.Module):
    """
    Convolutional block with batch norm, activation, and pooling
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolutional kernel
    """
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
    """
    1D Convolutional Neural Network for bearing fault diagnosis
    
    Architecture:
    - 3 convolutional blocks with progressive channel expansion
    - Global average pooling
    - Fully connected classifier
    - Output: 4 fault classes
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # Feature extraction: 3-block convolutional pipeline
        self.features = nn.Sequential(
            ConvBlock(1, 32, kernel_size=7),      # (B, 1, 512) → (B, 32, 256)
            ConvBlock(32, 64, kernel_size=5),     # (B, 32, 256) → (B, 64, 128)
            ConvBlock(64, 128, kernel_size=3),    # (B, 64, 128) → (B, 128, 64)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),              # (B, 128, 64) → (B, 128, 1)
            nn.Flatten(),                          # (B, 128, 1) → (B, 128)
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, 1, 512)
            
        Returns:
            Output logits (B, 4)
        """
        features = self.features(x)
        logits = self.classifier(features)
        return logits
