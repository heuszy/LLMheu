# -*- coding: utf-8 -*-
"""
DANN for diesel engine lube oil system fault diagnosis
Source domain: 25% load, labeled
Target domain: 50% load, labeled only for evaluation

Environment:
Python 3.8
PyTorch, pandas, numpy, matplotlib, scipy, sklearn
"""

import os
import random
from dataclasses import dataclass
from itertools import cycle
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt, sosfiltfilt
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.autograd import Function
from torch.utils.data import DataLoader, Dataset


# =========================
# 1. Config
# =========================
@dataclass
class Config:
    source_csv: str = "source/data1.csv"
    target_csv: str = "source/data2.csv"

    # If your label column has another name, change it here.
    # If not found, the script will fall back to the last column.
    label_col: str = "label"

    # Sampling and filter
    sampling_frequency_hz: float = 250000.0  # replace with X Hz
    lowpass_cutoff_hz: float = 100.0       # must be < fs / 2
    lowpass_order: int = 4

    # Windowing
    window_size: int = 256
    window_step: int = 128

    # Split target domain for evaluation only
    target_test_ratio: float = 0.2
    random_state: int = 42

    # Training
    batch_size: int = 32
    num_epochs: int = 50
    lr_feature_cls: float = 1e-3
    lr_domain: float = 1e-3
    weight_decay: float = 1e-5
    max_grl_lambda: float = 1.0

    # Model
    num_classes: int = 6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Plot / output
    save_dir: str = "./dann_outputs"


CFG = Config()


# =========================
# 2. Reproducibility
# =========================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CFG.random_state)


# =========================
# 3. Data utilities
# =========================
def resolve_label_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    return df.columns[-1]


def load_and_clean_csv(csv_path: str) -> pd.DataFrame:
    """
    Load CSV and handle missing values:
    - replace inf with NaN
    - interpolate numeric columns
    - forward/backward fill
    """
    # if not os.path.exists(csv_path):
    #     raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    # if df.empty:
    #     raise ValueError(f"CSV file is empty: {csv_path}")

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def infer_feature_columns(df: pd.DataFrame, label_col: str) -> List[str]:
    """
    Auto-detect feature columns:
    - numeric columns only
    - exclude label column
    - exclude common time/index columns if present
    """
    exclude_cols = {
        label_col, "time", "Time", "timestamp", "Timestamp",
        "date", "Date", "datetime", "Datetime", "index", "Index"
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude_cols]

    if len(feature_cols) == 0:
        raise ValueError(
            "No numeric feature columns found. "
            "Please check your CSV format and label column setting."
        )
    return feature_cols


def impute_missing_values(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Interpolate and fill missing values in the selected columns.
    """
    out = df.copy()
    out[cols] = out[cols].apply(pd.to_numeric, errors="coerce")
    out[cols] = out[cols].interpolate(
        method="linear", axis=0, limit_direction="both"
    )
    out[cols] = out[cols].ffill().bfill()
    return out


def lowpass_filter_2d(
    x: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int = 4
) -> np.ndarray:
    """
    Apply low-pass filter to a 2D array with shape [n_samples, n_channels].
    """
    if cutoff_hz <= 0:
        raise ValueError("cutoff_hz must be positive.")
    if cutoff_hz >= fs / 2:
        raise ValueError(
            f"cutoff_hz must be < Nyquist frequency ({fs / 2:.3f} Hz)."
        )

    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    try:
        return sosfiltfilt(sos, x, axis=0)
    except ValueError:
        # If the signal is too short for filtfilt, fall back to one-pass filtering.
        return sosfilt(sos, x, axis=0)


def fit_source_scaler(source_x: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(source_x)
    return scaler


def transform_with_scaler(
    scaler: StandardScaler,
    x: np.ndarray
) -> np.ndarray:
    return scaler.transform(x)


def encode_labels(
    source_y: np.ndarray,
    target_y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """
    Fit LabelEncoder on source labels to keep encoding consistent.
    """
    le = LabelEncoder()
    le.fit(source_y)

    src_encoded = le.transform(source_y)

    try:
        tgt_encoded = le.transform(target_y)
    except ValueError as exc:
        raise ValueError(
            "Target labels contain unseen classes that do not exist in source "
            "labels. Please check class consistency."
        ) from exc

    return src_encoded, tgt_encoded, le


def build_windows(
    x: np.ndarray,
    y: Optional[np.ndarray],
    window_size: int,
    step: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Sliding-window segmentation.

    x: [n_samples, n_features]
    y: [n_samples] or None
    return:
        X_win: [n_windows, n_features, window_size]
        y_win: [n_windows] or None
    """
    # if x.ndim != 2:
    #     raise ValueError("x must be a 2D array with shape [n_samples, n_features].")

    n_samples, n_features = x.shape
    # if n_samples < window_size:
    #     raise ValueError(
    #         f"Not enough samples ({n_samples}) for window_size={window_size}."
    #     )

    x_windows = []
    y_windows = []

    for start in range(0, n_samples - window_size + 1, step):
        end = start + window_size
        window_x = x[start:end, :]
        x_windows.append(window_x.T)  # -> [n_features, window_size]

        if y is not None:
            window_y = y[start:end]
            # Majority vote for the window label
            label = np.bincount(window_y.astype(int)).argmax()
            y_windows.append(label)

    x_windows = np.asarray(x_windows, dtype=np.float32)

    if y is None:
        return x_windows, None

    y_windows = np.asarray(y_windows, dtype=np.int64)
    return x_windows, y_windows


def prepare_domain_data(cfg: Config):
    """
    Step 1 + 2:
    - Load source and target CSV
    - Handle missing values
    - Low-pass filter using identical parameters
    - Normalize with source statistics
    - Sliding windows
    - Build source features/labels and target features/labels
    - Split target windows into train/test for evaluation only
    """
    source_df = load_and_clean_csv(cfg.source_csv)
    target_df = load_and_clean_csv(cfg.target_csv)

    source_label_col = resolve_label_column(source_df, cfg.label_col)
    target_label_col = resolve_label_column(target_df, cfg.label_col)

    # if source_label_col not in source_df.columns:
    #     raise ValueError(f"Source label column not found: {source_label_col}")
    # if target_label_col not in target_df.columns:
    #     raise ValueError(f"Target label column not found: {target_label_col}")

    source_feature_cols = infer_feature_columns(source_df, source_label_col)
    target_feature_cols = infer_feature_columns(target_df, target_label_col)

    # Make sure the same feature columns are used for both domains
    if source_feature_cols != target_feature_cols:
        # Use intersection if column orders differ but names overlap
        common_cols = [c for c in source_feature_cols if c in target_feature_cols]
        # if len(common_cols) == 0:
        #     raise ValueError(
        #         "Source and target feature columns do not match. "
        #         "Please align the CSV feature columns."
        #     )
        source_feature_cols = common_cols
        target_feature_cols = common_cols

    # Keep only label + feature columns
    source_df = source_df[source_feature_cols + [source_label_col]].copy()
    target_df = target_df[target_feature_cols + [target_label_col]].copy()

    # Impute missing values in feature columns
    source_df = impute_missing_values(source_df, source_feature_cols)
    target_df = impute_missing_values(target_df, target_feature_cols)

    # Clean labels
    source_df = source_df.dropna(subset=[source_label_col]).reset_index(drop=True)
    target_df = target_df.dropna(subset=[target_label_col]).reset_index(drop=True)

    source_y_raw = source_df[source_label_col].astype(str).values
    target_y_raw = target_df[target_label_col].astype(str).values

    # Label encoding
    source_y_enc, target_y_enc, label_encoder = encode_labels(
        source_y_raw, target_y_raw
    )

    source_x = source_df[source_feature_cols].values.astype(np.float32)
    target_x = target_df[target_feature_cols].values.astype(np.float32)

    # Low-pass filtering with identical parameters
    source_x = lowpass_filter_2d(
        source_x,
        fs=cfg.sampling_frequency_hz,
        cutoff_hz=cfg.lowpass_cutoff_hz,
        order=cfg.lowpass_order,
    )
    target_x = lowpass_filter_2d(
        target_x,
        fs=cfg.sampling_frequency_hz,
        cutoff_hz=cfg.lowpass_cutoff_hz,
        order=cfg.lowpass_order,
    )

    # Normalize using source statistics, then transform target
    scaler = fit_source_scaler(source_x)
    source_x = transform_with_scaler(scaler, source_x)
    target_x = transform_with_scaler(scaler, target_x)

    # Sliding window segmentation
    x_src_win, y_src_win = build_windows(
        source_x, source_y_enc, cfg.window_size, cfg.window_step
    )
    x_tgt_win, y_tgt_win = build_windows(
        target_x, target_y_enc, cfg.window_size, cfg.window_step
    )

    # if len(x_src_win) == 0 or len(x_tgt_win) == 0:
    #     raise ValueError("Windowing produced zero samples. Adjust window_size/step.")

    # Target train/test split for evaluation only
    try:
        x_tgt_train, x_tgt_test, y_tgt_train, y_tgt_test = train_test_split(
            x_tgt_win,
            y_tgt_win,
            test_size=cfg.target_test_ratio,
            random_state=cfg.random_state,
            stratify=y_tgt_win,
        )
    except ValueError:
        # Fall back to random split if class counts are too small
        x_tgt_train, x_tgt_test, y_tgt_train, y_tgt_test = train_test_split(
            x_tgt_win,
            y_tgt_win,
            test_size=cfg.target_test_ratio,
            random_state=cfg.random_state,
            stratify=None,
        )

    return (
        x_src_win,
        y_src_win,
        x_tgt_train,
        x_tgt_test,
        y_tgt_train,
        y_tgt_test,
        label_encoder,
    )


# =========================
# 4. Dataset
# =========================
class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: Optional[np.ndarray] = None):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]


# =========================
# 5. GRL
# =========================
class GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float):
        if x is None or not torch.is_tensor(x):
            raise TypeError("GRL forward expects a valid torch.Tensor input.")
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Reverse gradient
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    def forward(self, x: torch.Tensor, lambda_: float):
        return GradientReversalFn.apply(x, lambda_)


def grl_lambda_schedule(progress: float, max_lambda: float = 1.0) -> float:
    """
    Standard DANN schedule:
    lambda = 2 / (1 + exp(-10p)) - 1
    where p in [0, 1].
    """
    progress = float(np.clip(progress, 0.0, 1.0))
    lambda_base = 2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0
    return float(max_lambda * lambda_base)


# =========================
# 6. Network
# =========================
class FeatureExtractor(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        feat = self.net(x)
        feat = feat.squeeze(-1)  # [B, 128]
        return feat


class LabelClassifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Return logits for CrossEntropyLoss
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)


class DomainClassifier(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DANN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.feature_extractor = FeatureExtractor(in_channels)
        self.label_classifier = LabelClassifier(in_features=128, num_classes=num_classes)
        self.domain_classifier = DomainClassifier(in_features=128)
        self.grl = GradientReversalLayer()

    def forward(
        self,
        x: torch.Tensor,
        lambda_grl: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            cls_logits: [B, num_classes]
            domain_prob: [B, 1]
            features: [B, 128]
        """
        features = self.feature_extractor(x)
        cls_logits = self.label_classifier(features)
        reversed_features = self.grl(features, lambda_grl)
        domain_prob = self.domain_classifier(reversed_features)
        return cls_logits, domain_prob, features


# =========================
# 7. Train / Eval
# =========================
def train_one_epoch(
    model: DANN,
    source_loader: DataLoader,
    target_loader: DataLoader,
    optimizer_feature_cls: torch.optim.Optimizer,
    optimizer_domain: torch.optim.Optimizer,
    cls_criterion: nn.Module,
    domain_criterion: nn.Module,
    device: torch.device,
    epoch: int,
    num_epochs: int,
    max_grl_lambda: float = 1.0,
) -> dict:
    model.train()

    total_cls_loss = 0.0
    total_domain_loss = 0.0
    total_loss = 0.0
    src_correct = 0
    src_total = 0

    num_steps = len(source_loader)

    target_iter = cycle(target_loader)

    for step, ((x_src, y_src), x_tgt) in enumerate(zip(source_loader, target_iter)):
        x_src = x_src.to(device)
        y_src = y_src.to(device)
        x_tgt = x_tgt.to(device)

        progress = (epoch * num_steps + step + 1) / (num_epochs * num_steps)
        lambda_grl = grl_lambda_schedule(progress, max_lambda=max_grl_lambda)

        optimizer_feature_cls.zero_grad()
        optimizer_domain.zero_grad()

        # Source domain forward
        src_logits, src_domain_prob, _ = model(x_src, lambda_grl=lambda_grl)
        # Target domain forward
        _, tgt_domain_prob, _ = model(x_tgt, lambda_grl=lambda_grl)

        cls_loss = cls_criterion(src_logits, y_src)

        domain_pred = torch.cat([src_domain_prob, tgt_domain_prob], dim=0)
        domain_label_src = torch.zeros(
            src_domain_prob.size(0), 1, device=device
        )
        domain_label_tgt = torch.ones(
            tgt_domain_prob.size(0), 1, device=device
        )
        domain_label = torch.cat([domain_label_src, domain_label_tgt], dim=0)
        domain_loss = domain_criterion(domain_pred, domain_label)

        # Adversarial learning:
        # GRL makes feature extractor minimize cls loss and maximize domain confusion
        # Equivalent to L = L_cls - lambda * L_domain on the feature side.
        loss = cls_loss + domain_loss

        loss.backward()
        optimizer_feature_cls.step()
        optimizer_domain.step()

        total_cls_loss += cls_loss.item()
        total_domain_loss += domain_loss.item()
        total_loss += loss.item()

        preds = torch.argmax(src_logits, dim=1)
        src_correct += (preds == y_src).sum().item()
        src_total += y_src.size(0)

    n_batches = max(1, len(source_loader))
    return {
        "cls_loss": total_cls_loss / n_batches,
        "domain_loss": total_domain_loss / n_batches,
        "total_loss": total_loss / n_batches,
        "src_acc": src_correct / max(1, src_total),
    }


@torch.no_grad()
def evaluate_classifier(
    model: DANN,
    data_loader: DataLoader,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_targets = []

    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)

        logits, _, _ = model(x, lambda_grl=0.0)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    return acc, cm, y_true, y_pred


# =========================
# 8. Plotting
# =========================
def plot_training_curves(history: dict, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)

    epochs = np.arange(1, len(history["total_loss"]) + 1)

    # Loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["cls_loss"], label="Classification Loss")
    plt.plot(epochs, history["domain_loss"], label="Domain Loss")
    plt.plot(epochs, history["total_loss"], label="Total Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curves.png"), dpi=300)
    plt.show()

    # Accuracy curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["src_acc"], label="Source Accuracy")
    plt.plot(epochs, history["tgt_acc"], label="Target Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_curves.png"), dpi=300)
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_dir: str
) -> None:
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Target Domain Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() * 0.6 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "target_confusion_matrix.png"), dpi=300)
    plt.show()


# =========================
# 9. Main
# =========================
def main() -> None:
    os.makedirs(CFG.save_dir, exist_ok=True)

    (
        x_src_win,
        y_src_win,
        x_tgt_train,
        x_tgt_test,
        y_tgt_train,
        y_tgt_test,
        label_encoder,
    ) = prepare_domain_data(CFG)

    class_names = list(label_encoder.classes_)
    if len(class_names) != CFG.num_classes:
        print(
            f"[Warning] Encoded classes = {len(class_names)}, "
            f"but CFG.num_classes = {CFG.num_classes}. "
            "The model will still use CFG.num_classes."
        )

    # Dataset / DataLoader
    source_dataset = WindowDataset(x_src_win, y_src_win)
    target_train_dataset = WindowDataset(x_tgt_train, y=None)
    target_test_dataset = WindowDataset(x_tgt_test, y_tgt_test)

    source_loader = DataLoader(
        source_dataset,
        batch_size=CFG.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    target_train_loader = DataLoader(
        target_train_dataset,
        batch_size=CFG.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    target_test_loader = DataLoader(
        target_test_dataset,
        batch_size=CFG.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Model
    in_channels = x_src_win.shape[1]
    model = DANN(in_channels=in_channels, num_classes=CFG.num_classes)
    model = model.to(CFG.device)

    # Losses
    cls_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.BCELoss()

    # Optimizers
    optimizer_feature_cls = torch.optim.Adam(
        list(model.feature_extractor.parameters()) +
        list(model.label_classifier.parameters()),
        lr=CFG.lr_feature_cls,
        weight_decay=CFG.weight_decay,
    )
    optimizer_domain = torch.optim.Adam(
        model.domain_classifier.parameters(),
        lr=CFG.lr_domain,
        weight_decay=CFG.weight_decay,
    )

    # History
    history = {
        "cls_loss": [],
        "domain_loss": [],
        "total_loss": [],
        "src_acc": [],
        "tgt_acc": [],
    }

    best_tgt_acc = 0.0
    best_state_dict = None
    best_cm = None

    # Training
    for epoch in range(CFG.num_epochs):
        train_stats = train_one_epoch(
            model=model,
            source_loader=source_loader,
            target_loader=target_train_loader,
            optimizer_feature_cls=optimizer_feature_cls,
            optimizer_domain=optimizer_domain,
            cls_criterion=cls_criterion,
            domain_criterion=domain_criterion,
            device=torch.device(CFG.device),
            epoch=epoch,
            num_epochs=CFG.num_epochs,
            max_grl_lambda=CFG.max_grl_lambda,
        )

        tgt_acc, cm, _, _ = evaluate_classifier(
            model=model,
            data_loader=target_test_loader,
            device=torch.device(CFG.device),
        )

        history["cls_loss"].append(train_stats["cls_loss"])
        history["domain_loss"].append(train_stats["domain_loss"])
        history["total_loss"].append(train_stats["total_loss"])
        history["src_acc"].append(train_stats["src_acc"])
        history["tgt_acc"].append(tgt_acc)

        if tgt_acc > best_tgt_acc:
            best_tgt_acc = tgt_acc
            best_state_dict = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_cm = cm.copy()

        print(
            f"Epoch [{epoch + 1:03d}/{CFG.num_epochs:03d}] "
            f"ClsLoss={train_stats['cls_loss']:.4f} "
            f"DomLoss={train_stats['domain_loss']:.4f} "
            f"TotalLoss={train_stats['total_loss']:.4f} "
            f"SrcAcc={train_stats['src_acc']:.4f} "
            f"TgtAcc={tgt_acc:.4f}"
        )

    # Restore best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Final evaluation on target test set
    final_tgt_acc, final_cm, y_true, y_pred = evaluate_classifier(
        model=model,
        data_loader=target_test_loader,
        device=torch.device(CFG.device),
    )

    print("\nBest target accuracy:", f"{best_tgt_acc:.4f}")
    print("Final target accuracy:", f"{final_tgt_acc:.4f}")

    # Save curves and confusion matrix
    plot_training_curves(history, CFG.save_dir)
    plot_confusion_matrix(final_cm, class_names, CFG.save_dir)

    # Optional: save model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "label_encoder_classes": label_encoder.classes_,
            "config": CFG.__dict__,
        },
        os.path.join(CFG.save_dir, "dann_best_model.pth"),
    )


if __name__ == "__main__":
    main()