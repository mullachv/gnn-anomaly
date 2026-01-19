"""
Training utilities for linear models.
"""
import time
import torch
from torch import nn


def train_logistic_regression(model, train_loader, num_epochs=10,
                              lr=0.001, device=None, verbose=True):
    """
    Train a multi-class logistic regression model.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            y_indices = batch_y.argmax(dim=1)
            loss = criterion(logits, y_indices)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

    if verbose:
        print(
            f"Training complete. Total epochs: {num_epochs}, "
            f"Total loss: {total_loss:.4f}, "
            f"Time taken: {time.time() - start_time:.2f} seconds"
        )

    return model, criterion
