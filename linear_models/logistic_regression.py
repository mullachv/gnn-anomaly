"""
Multi-class logistic regression model.
"""
import torch
from torch import nn


class MultiClassLogisticRegression(nn.Module):
    """
    Multi-class logistic regression for tabular flow data.
    """
    def __init__(self, num_features, num_classes=5):
        super().__init__()
        self.linear = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.linear(x)
