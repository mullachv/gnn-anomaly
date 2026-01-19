"""
Evaluation utilities for linear models.
"""
import numpy as np
import matplotlib.pyplot as plt
import itertools
import torch
from sklearn.metrics import f1_score, classification_report, confusion_matrix


def evaluate_logistic_regression(model, test_loader, labels, criterion, device=None):
    """
    Evaluate a trained model and print standard metrics.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    model.eval()

    all_predictions = []
    all_true_labels = []
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_X)
            y_indices = batch_y.argmax(dim=1)
            loss = criterion(logits, y_indices)
            total_loss += loss.item()
            num_batches += 1

            predicted_classes = logits.argmax(dim=1)
            all_predictions.extend(predicted_classes.cpu().numpy())
            all_true_labels.extend(y_indices.cpu().numpy())

    all_predictions = np.array(all_predictions)
    all_true_labels = np.array(all_true_labels)

    test_loss = total_loss / max(1, num_batches)
    accuracy = (all_predictions == all_true_labels).mean()
    f1_macro = f1_score(all_true_labels, all_predictions, average='macro')
    f1_weighted = f1_score(all_true_labels, all_predictions, average='weighted')

    print("=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"F1-Score (Macro): {f1_macro:.4f}")
    print(f"F1-Score (Weighted): {f1_weighted:.4f}")
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(all_true_labels, all_predictions,
                                target_names=labels, digits=4))

    print("\n" + "=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    cm = confusion_matrix(all_true_labels, all_predictions)
    print(cm)

    plt.figure(figsize=(10, 8))
    norm_cm = cm / cm.sum(axis=1, keepdims=True) * 100
    plt.imshow(norm_cm, cmap='Blues', aspect='auto')
    plt.colorbar(label='Percentage')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    plt.title('Confusion Matrix (Normalized to %)')

    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        text = f"{cm[i,j]:,}\n{norm_cm[i,j]:.2f}%"
        plt.text(j, i, text,
                 horizontalalignment='center',
                 verticalalignment='center',
                 color='white' if norm_cm[i,j] >= norm_cm[i, :].mean() else 'black',
                 fontsize=9)

    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("PER-CLASS ACCURACY")
    print("=" * 60)
    for i, label in enumerate(labels):
        class_mask = all_true_labels == i
        if class_mask.sum() > 0:
            class_accuracy = (all_predictions[class_mask] == all_true_labels[class_mask]).mean()
            print(
                f"{label:15s}: {class_accuracy:.4f} ({class_accuracy*100:.2f}%) - "
                f"Count: {class_mask.sum():,}"
            )

    return {
        "test_loss": test_loss,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "predictions": all_predictions,
        "true_labels": all_true_labels,
    }
