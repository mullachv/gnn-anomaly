"""
Training and evaluation functions for HeteroGNN model.
"""
import torch
from torch.nn import functional as F
from torch.optim import Adam
from sklearn.metrics import f1_score, classification_report


def evaluate_model(model, loader, device, labels=None, verbose=True):
    """
    Evaluate model on a dataloader.
    
    Args:
        model: Trained model
        loader: DataLoader for evaluation
        device: torch device (cpu or cuda)
        labels: List of label names for classification report
        verbose: Whether to print results
        
    Returns:
        avg_loss: Average loss
        f1score: Macro F1 score
        y_pred: Predicted labels
        y_true: True labels
    """
    model.eval()
    y_pred = []
    y_true = []
    n_samples = 0
    total_loss = 0
    
    with torch.no_grad():
        for batch in loader:
            batch.to(device)
            out = model(batch.x_dict, batch.edge_index_dict)
            loss = F.cross_entropy(out, batch['flow'].y.argmax(dim=1))
            
            y_pred.append(out.argmax(dim=1))
            y_true.append(batch['flow'].y.argmax(dim=1))
            
            n_samples += len(batch['flow'].y)
            total_loss += float(loss) * len(batch['flow'].y)
    
    y_pred = torch.cat(y_pred).cpu()
    y_true = torch.cat(y_true).cpu()
    f1score = f1_score(y_true, y_pred, average='macro')
    avg_loss = total_loss / n_samples
    
    if verbose:
        print(f"Loss: {avg_loss:.4f} | F1-Score: {f1score:.4f}")
        if labels:
            print("\nClassification Report:")
            print(classification_report(y_true, y_pred, target_names=labels, digits=4))
    
    return avg_loss, f1score, y_pred, y_true


def train_model(model, train_loader, val_loader, device=None, 
                num_epochs=101, lr=0.001, print_every=10, 
                labels=None):
    """
    Train the HeteroGNN model.
    
    Args:
        model: Model to train
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        device: torch device (if None, auto-detect)
        num_epochs: Number of training epochs
        lr: Learning rate
        print_every: Print metrics every N epochs
        labels: List of label names for evaluation
        
    Returns:
        model: Trained model
        training_history: Dictionary with training metrics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    
    training_history = {
        'train_loss': [],
        'val_loss': [],
        'val_f1': []
    }
    
    model.train()
    for epoch in range(num_epochs):
        n_samples = 0
        total_loss = 0
        
        # Training loop
        for batch in train_loader:
            optimizer.zero_grad()
            batch.to(device)
            out = model(batch.x_dict, batch.edge_index_dict)
            loss = F.cross_entropy(out, batch['flow'].y.argmax(dim=1))
            loss.backward()
            optimizer.step()
            
            n_samples += len(batch['flow'].y)
            total_loss += float(loss) * len(batch['flow'].y)
        
        avg_train_loss = total_loss / n_samples
        training_history['train_loss'].append(avg_train_loss)
        
        # Validation
        if epoch % print_every == 0:
            val_loss, val_f1, _, _ = evaluate_model(
                model, val_loader, device, labels=labels, verbose=False
            )
            training_history['val_loss'].append(val_loss)
            training_history['val_f1'].append(val_f1)
            
            print(f'Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | '
                  f'Val Loss: {val_loss:.4f} | Val F1-score: {val_f1:.4f}')
    
    return model, training_history
