# -*- coding: utf-8 -*-
"""
MMD-based domain adaptation for diesel engine lubrication system fault diagnosis.

Environment:
- Python 3.8
- PyTorch
- NumPy, Pandas, Matplotlib
- SciPy (for low-pass filtering)

Default assumptions:
- The last column in each CSV is the class label.
- All other columns are sensor features.
- Source/target data are both time-series samples arranged row-wise.
- Sliding window is applied after filtering and normalization.

Authoring notes:
- The classifier returns logits for stable training.
- Softmax probabilities are exposed for evaluation/inference.
- MMD uses a multi-kernel RBF estimator with an unbiased form for X-X and Y-Y terms.
"""

import os
import math
import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# 1) Reproducibility
# =========================
def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# 2) Configuration
# =========================
@dataclass
class Config:
    # Data paths
    src_csv: str = "source/data1.csv"  # 25% load, labeled
    tgt_csv: str = "source/data2.csv"  # 50% load, labeled

    # CSV convention
    label_col: int = -1  # last column is label by default

    # Signal processing
    fs: float = 250000.0          # sampling frequency (Hz), replace with X Hz
    cutoff_hz: float = 100.0    # low-pass cutoff frequency
    filter_order: int = 4

    # Sliding window
    window_size: int = 256
    stride: int = 128

    # Model
    num_classes: int = 6
    cnn_out_dim: int = 128

    # Training
    batch_size: int = 32
    epochs: int = 50
    lr: float = 1e-3
    beta_mmd: float = 0.2

    # Target split for evaluation if labels exist
    target_test_ratio: float = 0.2
    split_seed: int = 42

    # MMD kernel settings
    mmd_kernel_multipliers: tuple = (0.5, 1.0, 2.0, 4.0)

    # Output
    output_dir: str = "outputs"


# =========================
# 3) Utilities: data loading, filtering, normalization, windowing
# =========================
def load_csv_data(csv_path: str, label_col: int = -1):
    """
    Load CSV data.
    Returns:
        X: np.ndarray, shape [N, D]
        y: np.ndarray, shape [N,] or None
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError(f"CSV must contain at least 2 columns: {csv_path}")

    data = df.values
    if label_col < 0:
        label_col = data.shape[1] + label_col

    if label_col < 0 or label_col >= data.shape[1]:
        raise IndexError(f"Invalid label_col={label_col} for file: {csv_path}")

    y = data[:, label_col]
    X = np.delete(data, label_col, axis=1)

    X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    y = pd.Series(y).apply(pd.to_numeric, errors="coerce").values

    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if np.isnan(y).any():
        raise ValueError(f"Label column contains NaN values: {csv_path}")

    y = y.astype(np.int64)
    return X, y


def lowpass_filter(
    X: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """
    Apply the same low-pass filter to all feature channels.
    X shape: [N, D]
    """
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if cutoff_hz <= 0 or cutoff_hz >= fs / 2:
        raise ValueError("cutoff_hz must be in (0, fs/2).")

    try:
        nyq = 0.5 * fs
        normal_cutoff = cutoff_hz / nyq
        b, a = butter(order, normal_cutoff, btype="low", analog=False)
        # Apply along each feature column
        X_filt = filtfilt(b, a, X, axis=0)
        return X_filt.astype(np.float32)
    except Exception as exc:
        raise RuntimeError(f"Low-pass filtering failed: {exc}") from exc


def fit_standardizer(X_src: np.ndarray, eps: float = 1e-8):
    """Fit normalization statistics on source domain only."""
    mean = X_src.mean(axis=0, keepdims=True)
    std = X_src.std(axis=0, keepdims=True)
    std = np.maximum(std, eps)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Transform data using source-domain statistics."""
    return ((X - mean) / std).astype(np.float32)


def majority_vote(labels: np.ndarray) -> int:
    """Return the most frequent label in a window."""
    labels = labels.astype(np.int64)
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def create_windows(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int,
    stride: int,
):
    """
    Create sliding windows.
    Returns:
        X_win: [M, C, L]
        y_win: [M,]
    """
    if window_size <= 1:
        raise ValueError("window_size must be > 1")
    if stride <= 0:
        raise ValueError("stride must be > 0")
    if X.shape[0] < window_size:
        raise ValueError("Not enough rows for one window.")

    windows = []
    labels = []
    n_samples = X.shape[0]

    for start in range(0, n_samples - window_size + 1, stride):
        end = start + window_size
        xw = X[start:end]  # [L, D]
        yw = y[start:end]
        label = majority_vote(yw)

        # Convert to [C, L] for Conv1d: channels = feature dimension
        xw = np.transpose(xw, (1, 0))
        windows.append(xw)
        labels.append(label)

    X_win = np.stack(windows, axis=0).astype(np.float32)
    y_win = np.array(labels, dtype=np.int64)
    return X_win, y_win


def stratified_split_indices(
    y: np.ndarray,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Simple stratified split without sklearn.
    Returns train_idx, test_idx.
    """
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    classes = np.unique(y)
    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


# =========================
# 4) Dataset
# =========================
class WindowDataset(Dataset):
    """Torch dataset for windowed time series."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =========================
# 5) Model: 1D-CNN feature extractor + classifier
# =========================
class FeatureExtractor1DCNN(nn.Module):
    """
    1D-CNN feature extractor.

    Input:  [B, C, L]
    Output: [B, cnn_out_dim]
    """

    def __init__(self, in_channels: int, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.net(x)
        x = self.fc(x)
        return x


class Classifier(nn.Module):
    """
    Classifier head.
    Returns logits by default for stable CrossEntropyLoss.
    Softmax probabilities can be returned for evaluation.
    """

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, return_probs: bool = False):
        logits = self.fc(x)
        if return_probs:
            return self.softmax(logits)
        return logits


class MMDDomainAdaptationNet(nn.Module):
    """Feature extractor + classifier."""

    def __init__(self, in_channels: int, feature_dim: int, num_classes: int):
        super().__init__()
        self.feature_extractor = FeatureExtractor1DCNN(
            in_channels=in_channels,
            out_dim=feature_dim,
        )
        self.classifier = Classifier(
            in_dim=feature_dim,
            num_classes=num_classes,
        )

    def forward(self, x, return_probs: bool = False):
        feat = self.feature_extractor(x)
        out = self.classifier(feat, return_probs=return_probs)
        return feat, out


# =========================
# 6) MMD loss: multi-kernel RBF with unbiased estimate
# =========================
def _pairwise_squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Efficient squared Euclidean distances.
    x: [N, D], y: [M, D]
    returns: [N, M]
    """
    x_norm = (x ** 2).sum(dim=1, keepdim=True)  # [N, 1]
    y_norm = (y ** 2).sum(dim=1, keepdim=True).transpose(0, 1)  # [1, M]
    dist = x_norm + y_norm - 2.0 * torch.matmul(x, y.transpose(0, 1))
    return torch.clamp(dist, min=0.0)


def _rbf_kernel_matrix(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: list,
) -> torch.Tensor:
    """
    Multi-kernel RBF matrix between x and y.
    """
    dist2 = _pairwise_squared_distances(x, y)
    kernels = []
    for sigma in sigmas:
        sigma = float(max(sigma, 1e-6))
        gamma = 1.0 / (2.0 * sigma * sigma)
        kernels.append(torch.exp(-gamma * dist2))
    return sum(kernels)


def _median_heuristic_sigma(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    Estimate a reasonable sigma from the median of pairwise distances.
    """
    with torch.no_grad():
        z = torch.cat([x, y], dim=0)
        dist2 = _pairwise_squared_distances(z, z)
        dist = torch.sqrt(torch.clamp(dist2, min=1e-12))
        # Remove zeros on diagonal
        valid = dist[dist > 0]
        if valid.numel() == 0:
            return 1.0
        median = torch.median(valid).item()
        return float(max(median, 1e-6))


def compute_mmd(
    x_src: torch.Tensor,
    x_tgt: torch.Tensor,
    kernel: str = "rbf",
    sigmas: list = None,
) -> torch.Tensor:
    """
    Compute MMD between source and target feature matrices.

    Args:
        x_src: [B, F]
        x_tgt: [B, F]
        kernel: only 'rbf' supported here
        sigmas: list of bandwidths for multi-kernel RBF

    Returns:
        Scalar tensor MMD loss.
    """
    if kernel.lower() != "rbf":
        raise ValueError("Only kernel='rbf' is supported in this implementation.")

    if x_src.dim() != 2 or x_tgt.dim() != 2:
        raise ValueError("x_src and x_tgt must be 2D tensors [B, F].")

    n = x_src.size(0)
    m = x_tgt.size(0)
    if n < 2 or m < 2:
        raise ValueError("MMD requires at least 2 samples in both source and target.")

    if sigmas is None or len(sigmas) == 0:
        base_sigma = _median_heuristic_sigma(x_src.detach(), x_tgt.detach())
        sigmas = [base_sigma * s for s in [0.5, 1.0, 2.0, 4.0]]

    # Kernel matrices
    k_xx = _rbf_kernel_matrix(x_src, x_src, sigmas)
    k_yy = _rbf_kernel_matrix(x_tgt, x_tgt, sigmas)
    k_xy = _rbf_kernel_matrix(x_src, x_tgt, sigmas)

    # Unbiased estimate for XX and YY terms: remove diagonals
    eye_x = torch.eye(n, device=x_src.device, dtype=torch.bool)
    eye_y = torch.eye(m, device=x_tgt.device, dtype=torch.bool)

    sum_xx = k_xx.masked_select(~eye_x).sum()
    sum_yy = k_yy.masked_select(~eye_y).sum()
    sum_xy = k_xy.sum()

    denom_xx = n * (n - 1)
    denom_yy = m * (m - 1)
    denom_xy = n * m

    if denom_xx <= 0 or denom_yy <= 0 or denom_xy <= 0:
        raise ValueError("Invalid batch size for MMD computation.")

    mmd = sum_xx / denom_xx + sum_yy / denom_yy - 2.0 * sum_xy / denom_xy
    return torch.clamp(mmd, min=0.0)


# =========================
# 7) Evaluation and plotting
# =========================
@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate accuracy and collect predictions."""
    model.eval()
    all_preds = []
    all_targets = []
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        feat = model.feature_extractor(x)
        logits = model.classifier(feat, return_probs=False)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

        correct += (preds == y).sum().item()
        total += y.size(0)

    all_preds = np.concatenate(all_preds, axis=0) if all_preds else np.array([])
    all_targets = np.concatenate(all_targets, axis=0) if all_targets else np.array([])
    acc = correct / max(total, 1)
    return acc, all_targets, all_preds


def confusion_matrix_numpy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    """Manual confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def plot_training_curves(history: dict, out_path: str):
    """Plot loss curves and accuracies."""
    epochs = np.arange(1, len(history["cls_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, history["cls_loss"], label="Classification Loss")
    ax1.plot(epochs, history["mmd_loss"], label="MMD Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    ax2 = ax1.twinx()
    ax2.plot(epochs, history["src_acc"], label="Source Accuracy")
    if len(history["tgt_acc"]) > 0:
        ax2.plot(epochs, history["tgt_acc"], label="Target Accuracy")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    plt.title("Training Curves")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: str, class_names=None):
    """Plot confusion matrix."""
    if class_names is None:
        class_names = [f"C{i}" for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Target Domain Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# =========================
# 8) Training
# =========================
def train_domain_adaptation(config: Config):
    """Main training pipeline."""
    os.makedirs(config.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Load raw data ----
    X_src_raw, y_src_raw = load_csv_data(config.src_csv, config.label_col)
    X_tgt_raw, y_tgt_raw = load_csv_data(config.tgt_csv, config.label_col)

    print(f"Source raw shape: {X_src_raw.shape}, labels: {y_src_raw.shape}")
    print(f"Target raw shape: {X_tgt_raw.shape}, labels: {y_tgt_raw.shape}")

    # ---- Low-pass filter (same parameters for source and target) ----
    X_src_filt = lowpass_filter(
        X_src_raw,
        fs=config.fs,
        cutoff_hz=config.cutoff_hz,
        order=config.filter_order,
    )
    X_tgt_filt = lowpass_filter(
        X_tgt_raw,
        fs=config.fs,
        cutoff_hz=config.cutoff_hz,
        order=config.filter_order,
    )

    # ---- Normalize: fit source stats, transform both domains ----
    src_mean, src_std = fit_standardizer(X_src_filt)
    X_src_norm = standardize(X_src_filt, src_mean, src_std)
    X_tgt_norm = standardize(X_tgt_filt, src_mean, src_std)

    # ---- Sliding window ----
    X_src_win, y_src_win = create_windows(
        X_src_norm,
        y_src_raw,
        window_size=config.window_size,
        stride=config.stride,
    )
    X_tgt_win, y_tgt_win = create_windows(
        X_tgt_norm,
        y_tgt_raw,
        window_size=config.window_size,
        stride=config.stride,
    )

    print(f"Source windows: {X_src_win.shape}, {y_src_win.shape}")
    print(f"Target windows: {X_tgt_win.shape}, {y_tgt_win.shape}")

    # ---- Split target into alignment-train and test sets (if labels are available) ----
    tgt_train_idx, tgt_test_idx = stratified_split_indices(
        y_tgt_win,
        test_ratio=config.target_test_ratio,
        seed=config.split_seed,
    )

    X_tgt_train, y_tgt_train = X_tgt_win[tgt_train_idx], y_tgt_win[tgt_train_idx]
    X_tgt_test, y_tgt_test = X_tgt_win[tgt_test_idx], y_tgt_win[tgt_test_idx]

    # ---- Build datasets/loaders ----
    src_dataset = WindowDataset(X_src_win, y_src_win)
    tgt_train_dataset = WindowDataset(X_tgt_train, y_tgt_train)
    tgt_test_dataset = WindowDataset(X_tgt_test, y_tgt_test)

    src_loader = DataLoader(
        src_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )
    tgt_loader = DataLoader(
        tgt_train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )
    tgt_test_loader = DataLoader(
        tgt_test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
    )

    # ---- Model ----
    in_channels = X_src_win.shape[1]
    model = MMDDomainAdaptationNet(
        in_channels=in_channels,
        feature_dim=config.cnn_out_dim,
        num_classes=config.num_classes,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion_cls = nn.CrossEntropyLoss()

    # ---- Training history ----
    history = {
        "cls_loss": [],
        "mmd_loss": [],
        "src_acc": [],
        "tgt_acc": [],
    }

    best_tgt_acc = -1.0
    best_state = None

    # Create infinite iterator for target loader if needed
    def cycle(loader):
        while True:
            for batch in loader:
                yield batch

    tgt_iter = cycle(tgt_loader)

    # ---- Training loop ----
    for epoch in range(1, config.epochs + 1):
        model.train()

        running_cls_loss = 0.0
        running_mmd_loss = 0.0
        correct_src = 0
        total_src = 0

        num_steps = len(src_loader)
        for step, (x_src, y_src) in enumerate(src_loader, start=1):
            x_tgt, _ = next(tgt_iter)

            x_src = x_src.to(device)
            y_src = y_src.to(device)
            x_tgt = x_tgt.to(device)

            optimizer.zero_grad()

            # Forward
            feat_src = model.feature_extractor(x_src)
            logits_src = model.classifier(feat_src, return_probs=False)

            feat_tgt = model.feature_extractor(x_tgt)

            # Losses
            cls_loss = criterion_cls(logits_src, y_src)
            mmd_loss = compute_mmd(
                feat_src,
                feat_tgt,
                kernel="rbf",
                sigmas=None,
            )
            total_loss = cls_loss + config.beta_mmd * mmd_loss

            # Backprop
            total_loss.backward()
            optimizer.step()

            # Metrics
            running_cls_loss += cls_loss.item()
            running_mmd_loss += mmd_loss.item()

            preds_src = torch.argmax(logits_src, dim=1)
            correct_src += (preds_src == y_src).sum().item()
            total_src += y_src.size(0)

        avg_cls_loss = running_cls_loss / max(num_steps, 1)
        avg_mmd_loss = running_mmd_loss / max(num_steps, 1)
        src_acc = correct_src / max(total_src, 1)

        # Evaluate on target test set
        tgt_acc, y_true_tgt, y_pred_tgt = evaluate(model, tgt_test_loader, device)

        history["cls_loss"].append(avg_cls_loss)
        history["mmd_loss"].append(avg_mmd_loss)
        history["src_acc"].append(src_acc)
        history["tgt_acc"].append(tgt_acc)

        print(
            f"Epoch [{epoch:03d}/{config.epochs}] "
            f"Cls Loss: {avg_cls_loss:.4f} | "
            f"MMD Loss: {avg_mmd_loss:.4f} | "
            f"Src Acc: {src_acc:.4f} | "
            f"Tgt Acc: {tgt_acc:.4f}"
        )

        # Save best model based on target accuracy
        if tgt_acc > best_tgt_acc:
            best_tgt_acc = tgt_acc
            best_state = copy.deepcopy(model.state_dict())

    # ---- Load best model ----
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- Final evaluation ----
    final_tgt_acc, y_true_tgt, y_pred_tgt = evaluate(model, tgt_test_loader, device)
    cm = confusion_matrix_numpy(y_true_tgt, y_pred_tgt, config.num_classes)

    print(f"Final target accuracy: {final_tgt_acc:.4f}")
    print("Confusion matrix:\n", cm)

    # ---- Save outputs ----
    loss_curve_path = os.path.join(config.output_dir, "training_curves.png")
    cm_path = os.path.join(config.output_dir, "target_confusion_matrix.png")

    plot_training_curves(history, loss_curve_path)
    plot_confusion_matrix(
        cm,
        cm_path,
        class_names=[f"Class {i}" for i in range(config.num_classes)],
    )

    # Save training log
    log_df = pd.DataFrame(history)
    log_csv = os.path.join(config.output_dir, "training_log.csv")
    log_df.to_csv(log_csv, index=False)

    # Save model
    model_path = os.path.join(config.output_dir, "mmd_dann_1dcnn.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "source_mean": src_mean,
            "source_std": src_std,
        },
        model_path,
    )

    print(f"Saved training curves to: {loss_curve_path}")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved training log to: {log_csv}")
    print(f"Saved model to: {model_path}")

    return model, history, cm


# =========================
# 9) Main entry
# =========================
if __name__ == "__main__":
    cfg = Config(
        src_csv="source/data1.csv",
        tgt_csv="source/data2.csv",
        label_col=-1,          # last column is label
        fs=1000.0,             # replace with your actual sampling frequency X Hz
        cutoff_hz=100.0,       # adjust according to your noise characteristics
        filter_order=4,
        window_size=256,
        stride=128,
        num_classes=6,
        cnn_out_dim=128,
        batch_size=64,
        epochs=50,
        lr=1e-3,
        beta_mmd=0.5,          # suggested range: 0.1 ~ 1.0
        target_test_ratio=0.2,
        split_seed=42,
        output_dir="outputs",
    )

    try:
        train_domain_adaptation(cfg)
    except Exception as e:
        print(f"[ERROR] {e}")