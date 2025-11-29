# upgraded_buoy_utils.py
"""Utility functions for the buoy detection notebook with performance upgrades.

- Mixed‑precision training (already present) – kept.
- Learning‑rate scheduler (CosineAnnealingLR) to converge faster.
- Early‑stopping with patience and checkpoint saving.
- Optional use of multiple DataLoader workers when a GPU is available.
- Helper to plot loss / RMSE curves.
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import confusion_matrix, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=20,
    lr=1e-3,
    patience=5,
    scheduler_type="cosine",
    scheduler_T_max=10,
    scheduler_eta_min=1e-5,
    checkpoint_path="best_model.pt",
):
    """Train a model with mixed‑precision, LR scheduler and early‑stopping.

    Returns
    -------
    train_losses: list[float]
        Average training loss per epoch.
    val_rmses: list[float]
        Validation RMSE per epoch.
    """
    model = model.to(device)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_reg = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    # Scheduler
    if scheduler_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=scheduler_T_max, eta_min=scheduler_eta_min
        )
    else:
        scheduler = None

    train_losses = []
    val_rmses = []
    best_rmse = float("inf")
    epochs_no_improve = 0

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels, centers in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            centers = centers.to(device)

            optimizer.zero_grad()
            with autocast():
                pred_cls, pred_reg = model(images)
                loss_cls = criterion_cls(pred_cls, labels)
                loss_reg = criterion_reg(pred_reg, centers)
                loss = loss_cls + 10.0 * loss_reg
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        rmse, _, _, _ = evaluate_model(model, val_loader, device)
        val_rmses.append(rmse)

        # Scheduler step (after epoch)
        if scheduler is not None:
            scheduler.step()

        print(
            f"Epoch {epoch+1}/{epochs} – Loss: {avg_train_loss:.4f} – Val RMSE: {rmse:.4f}"
        )

        # Early stopping
        if rmse < best_rmse:
            best_rmse = rmse
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    total_time = time.time() - start_time
    print(f"Training finished in {total_time:.2f} seconds")
    # Load best checkpoint
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return train_losses, val_rmses


def evaluate_model(model, loader, device):
    model.eval()
    all_preds_cls = []
    all_labels_cls = []
    all_preds_reg = []
    all_labels_reg = []
    with torch.no_grad():
        for images, labels, centers in loader:
            images = images.to(device)
            pred_cls, pred_reg = model(images)
            _, cls_idx = torch.max(pred_cls, 1)
            all_preds_cls.extend(cls_idx.cpu().numpy())
            all_labels_cls.extend(labels.numpy())
            all_preds_reg.extend(pred_reg.cpu().numpy())
            all_labels_reg.extend(centers.numpy())
    mse = mean_squared_error(all_labels_reg, all_preds_reg)
    rmse = np.sqrt(mse)
    return rmse, np.array(all_labels_cls), np.array(all_preds_cls), (np.array(all_labels_reg), np.array(all_preds_reg))


def plot_training_curves(train_losses, val_rmses, title_suffix=""):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss {title_suffix}")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(val_rmses, label="RMSE", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.title(f"Validation RMSE {title_suffix}")
    plt.legend()
    plt.tight_layout()
    plt.show()


def show_confusion_matrix(y_true, y_pred, class_names=None, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.show()
