# -*- coding: utf-8 -*-
"""
船用柴油机滑油系统故障诊断：1D-CNN 完整实现
功能：
1. 数据加载与校验
2. 低通滤波、归一化、滑动窗口样本构建、分层划分
3. 1D-CNN 建模
4. 训练、验证、早停、学习率调度
5. 测试评估：准确率、混淆矩阵、分类报告
6. 保存训练曲线与混淆矩阵图

运行环境：
Python 3.8
依赖：pandas, numpy, matplotlib, scipy, scikit-learn, torch
"""

import os
import random
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")


# =========================
# 1. 全局配置
# =========================
CONFIG = {
    "data_path": "source/data1.csv",
    "output_dir": "outputs",
    "random_seed": 42,
    "num_classes": 6,
    "window_size": 64,       # 滑动窗口长度，可按需修改
    "step_size": 32,         # 步长，可按需修改
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "patience": 8,            # 早停耐心值
    "use_early_stopping": True,
    "use_scheduler": True,
    "scheduler_patience": 3,
    "scheduler_factor": 0.5,
    "num_workers": 0,
    "fs": 250000,               # 采样频率 X Hz，请按实际修改
    "lowpass_ratio": 0.008,     # 截止频率 = lowpass_ratio * Nyquist
    "test_size": 0.15,
    "val_size": 0.15,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# =========================
# 2. 随机种子设置
# =========================
def set_seed(seed: int = 42):
    """固定随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["random_seed"])


# =========================
# 3. 工具函数：数据读取、预处理
# =========================
def ensure_output_dir(output_dir: str):
    """创建输出目录。"""
    os.makedirs(output_dir, exist_ok=True)


def detect_label_column(df: pd.DataFrame):
    """
    自动检测标签列。
    优先尝试常见名称，否则默认最后一列为标签。
    """
    candidate_names = [
        "label", "Label", "y", "Y", "target", "Target",
        "class", "Class", "fault", "Fault"
    ]
    for col in candidate_names:
        if col in df.columns:
            return col
    return df.columns[-1]


def load_and_validate_data(file_path: str):
    """
    数据加载与校验：
    1) 读取CSV
    2) 检查缺失值
    3) 用前向填充 + 均值填充处理
    4) 添加异常捕获
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")

        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError("CSV文件为空，无法继续处理。")

        label_col = detect_label_column(df)

        # 仅对特征列做数值化处理，标签列保留
        feature_cols = [c for c in df.columns if c != label_col]

        # 尝试将特征列转为数值
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # 缺失值处理：前向填充、后向填充、均值填充
        if df[feature_cols].isnull().values.any():
            df[feature_cols] = df[feature_cols].ffill().bfill()
            df[feature_cols] = df[feature_cols].fillna(df[feature_cols].mean())

        # 标签列缺失检查
        if df[label_col].isnull().values.any():
            df[label_col] = df[label_col].ffill().bfill()
            if df[label_col].isnull().values.any():
                raise ValueError("标签列存在无法修复的缺失值。")

        return df, label_col, feature_cols

    except Exception as e:
        print(f"[数据加载错误] {e}")
        raise


def butter_lowpass_filter(data, fs, cutoff_ratio=0.2, order=4):
    """
    Butterworth低通滤波器：
    - data: 形状 [N, D]
    - fs: 采样频率
    - cutoff_ratio: 截止频率相对于 Nyquist 的比例
    """
    try:
        nyquist = 0.5 * fs
        cutoff = cutoff_ratio * nyquist
        if cutoff >= nyquist:
            cutoff = 0.95 * nyquist
        if cutoff <= 0:
            cutoff = 0.1 * nyquist

        b, a = butter(order, cutoff / nyquist, btype="low", analog=False)

        filtered = np.zeros_like(data, dtype=np.float64)
        for i in range(data.shape[1]):
            filtered[:, i] = filtfilt(b, a, data[:, i])

        return filtered.astype(np.float32)

    except Exception as e:
        print(f"[滤波错误] {e}")
        raise


def create_sliding_windows(features, labels, window_size=256, step_size=128):
    """
    使用滑动窗口将连续信号切分为固定长度样本。
    窗口标签采用窗口内多数表决（mode）。
    返回：
    X: [num_samples, window_size, num_features]
    y: [num_samples]
    """
    try:
        X_list, y_list = [], []
        n_samples = features.shape[0]

        if n_samples < window_size:
            raise ValueError(
                f"样本数({n_samples})小于窗口长度({window_size})，无法切分。"
            )

        for start in range(0, n_samples - window_size + 1, step_size):
            end = start + window_size
            window_x = features[start:end]
            window_y = labels[start:end]

            # 多数表决作为窗口标签
            y_mode = Counter(window_y).most_common(1)[0][0]

            X_list.append(window_x)
            y_list.append(y_mode)

        X = np.stack(X_list, axis=0)
        y = np.array(y_list)

        return X, y

    except Exception as e:
        print(f"[滑窗构建错误] {e}")
        raise


def split_dataset_stratified(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    分层划分数据集，保持类别平衡：
    70%训练、15%验证、15%测试
    """
    try:
        # 先划分出测试集
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        # 再从剩余数据中划分验证集
        val_ratio_in_train_val = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_ratio_in_train_val,
            random_state=random_state,
            stratify=y_train_val,
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    except Exception as e:
        print(f"[数据集划分错误] {e}")
        raise


def fit_standard_scaler(train_X, val_X, test_X):
    """
    对每个特征维度进行Z-score归一化。
    注意：只在训练集上拟合，再应用到验证集和测试集，避免数据泄漏。
    输入形状：[N, T, D]
    """
    try:
        n_train, t_train, d = train_X.shape

        scaler = StandardScaler()
        train_2d = train_X.reshape(-1, d)
        val_2d = val_X.reshape(-1, d)
        test_2d = test_X.reshape(-1, d)

        train_scaled = scaler.fit_transform(train_2d)
        val_scaled = scaler.transform(val_2d)
        test_scaled = scaler.transform(test_2d)

        train_scaled = train_scaled.reshape(n_train, t_train, d)
        val_scaled = val_scaled.reshape(val_X.shape[0], val_X.shape[1], d)
        test_scaled = test_scaled.reshape(test_X.shape[0], test_X.shape[1], d)

        return train_scaled, val_scaled, test_scaled, scaler

    except Exception as e:
        print(f"[归一化错误] {e}")
        raise


# =========================
# 4. 自定义数据集
# =========================
class FaultDataset(Dataset):
    """故障诊断数据集封装。"""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Conv1d 输入格式：[C, L]，这里 C = 特征维度，L = 窗口长度
        x = self.X[idx].transpose(0, 1)  # [T, D] -> [D, T]
        y = self.y[idx]
        return x, y


# =========================
# 5. 1D-CNN 网络
# =========================
class CNN1DClassifier(nn.Module):
    """
    1D-CNN 故障诊断模型：
    - 至少3个卷积层 + BN + 池化
    - 全局平均池化
    - 全连接层输出6类
    """

    def __init__(self, input_channels, num_classes=6):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels=input_channels,
                out_channels=32,
                kernel_size=7,
                stride=1,
                padding=3,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                stride=1,
                padding=2,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

        # Softmax用于推理阶段输出概率
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        训练时返回 logits，配合 CrossEntropyLoss 使用。
        """
        x = self.feature_extractor(x)
        logits = self.classifier(x)
        return logits

    def predict_proba(self, x):
        """推理时返回类别概率。"""
        logits = self.forward(x)
        probs = self.softmax(logits)
        return probs


# =========================
# 6. 训练与评估函数
# =========================
def accuracy_from_logits(logits, y_true):
    """根据 logits 计算准确率。"""
    preds = torch.argmax(logits, dim=1)
    correct = (preds == y_true).sum().item()
    total = y_true.size(0)
    return correct / total


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """单个epoch训练。"""
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_num = 0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = y_batch.size(0)
        total_loss += loss.item() * batch_size
        total_acc += accuracy_from_logits(logits, y_batch) * batch_size
        total_num += batch_size

    return total_loss / total_num, total_acc / total_num


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """验证/测试评估。"""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_num = 0

    all_preds = []
    all_targets = []

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        preds = torch.argmax(logits, dim=1)

        batch_size = y_batch.size(0)
        total_loss += loss.item() * batch_size
        total_acc += (preds == y_batch).sum().item()
        total_num += batch_size

        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(y_batch.cpu().numpy().tolist())

    avg_loss = total_loss / total_num
    avg_acc = total_acc / total_num
    return avg_loss, avg_acc, np.array(all_targets), np.array(all_preds)


def plot_training_curves(history, output_dir):
    """绘制训练曲线并保存。"""
    try:
        epochs = range(1, len(history["train_loss"]) + 1)

        # 损失曲线
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history["train_loss"], label="Train Loss")
        plt.plot(epochs, history["val_loss"], label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        loss_path = os.path.join(output_dir, "training_loss.png")
        plt.tight_layout()
        plt.savefig(loss_path, dpi=300)
        plt.close()

        # 准确率曲线
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history["train_acc"], label="Train Accuracy")
        plt.plot(epochs, history["val_acc"], label="Val Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training and Validation Accuracy")
        plt.legend()
        plt.grid(True)
        acc_path = os.path.join(output_dir, "training_accuracy.png")
        plt.tight_layout()
        plt.savefig(acc_path, dpi=300)
        plt.close()

        print(f"训练曲线已保存：\n- {loss_path}\n- {acc_path}")

    except Exception as e:
        print(f"[训练曲线绘制错误] {e}")
        raise


def plot_confusion_matrix(cm, class_names, output_dir):
    """绘制并保存混淆矩阵。"""
    try:
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation="nearest")
        plt.title("Confusion Matrix")
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    horizontalalignment="center",
                    verticalalignment="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300)
        plt.close()
        print(f"混淆矩阵图已保存：{cm_path}")

    except Exception as e:
        print(f"[混淆矩阵绘制错误] {e}")
        raise


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs=50,
    use_early_stopping=True,
    patience=8,
    scheduler=None,
):
    """
    模型训练主流程：
    - 记录每个epoch的训练/验证损失和准确率
    - 支持早停和学习率调度
    """
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    best_state_dict = None
    early_stop_counter = 0

    try:
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc, _, _ = evaluate(
                model, val_loader, criterion, device
            )

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if scheduler is not None:
                scheduler.step(val_loss)

            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            # 保存最优模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            # 早停
            if use_early_stopping and early_stop_counter >= patience:
                print(
                    f"验证集准确率连续 {patience} 个epoch未提升，触发早停。"
                )
                break

        # 恢复最佳模型参数
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        return model, history

    except Exception as e:
        print(f"[训练循环错误] {e}")
        raise


# =========================
# 7. 主函数
# =========================
def main():
    try:
        ensure_output_dir(CONFIG["output_dir"])

        # 1) 数据加载与校验
        df, label_col, feature_cols = load_and_validate_data(
            CONFIG["data_path"]
        )
        print(f"数据加载成功，样本数：{len(df)}")
        print(f"标签列：{label_col}")
        print(f"特征维度：{len(feature_cols)}")

        # 标签编码
        label_encoder = LabelEncoder()
        df[label_col] = label_encoder.fit_transform(df[label_col].astype(str))

        # 2) 提取原始特征与标签
        raw_features = df[feature_cols].values.astype(np.float32)
        raw_labels = df[label_col].values.astype(np.int64)

        # 3) 低通滤波，去除高频噪声
        filtered_features = butter_lowpass_filter(
            raw_features,
            fs=CONFIG["fs"],
            cutoff_ratio=CONFIG["lowpass_ratio"],
            order=4,
        )

        # 4) 滑动窗口构建样本
        X, y = create_sliding_windows(
            filtered_features,
            raw_labels,
            window_size=CONFIG["window_size"],
            step_size=CONFIG["step_size"],
        )
        print(f"滑窗构建完成：X.shape={X.shape}, y.shape={y.shape}")

        # 5) 分层划分数据集
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset_stratified(
            X,
            y,
            test_size=CONFIG["test_size"],
            val_size=CONFIG["val_size"],
            random_state=CONFIG["random_seed"],
        )

        print(
            f"数据集划分完成："
            f"Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)}"
        )

        # 6) Z-score归一化
        X_train, X_val, X_test, scaler = fit_standard_scaler(
            X_train, X_val, X_test
        )

        # 7) 构建数据集与 DataLoader
        train_dataset = FaultDataset(X_train, y_train)
        val_dataset = FaultDataset(X_val, y_val)
        test_dataset = FaultDataset(X_test, y_test)

        train_loader = DataLoader(
            train_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=True,
            num_workers=CONFIG["num_workers"],
            drop_last=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=CONFIG["num_workers"],
            drop_last=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=CONFIG["num_workers"],
            drop_last=False,
        )

        # 8) 构建模型
        input_channels = X_train.shape[2]  # 特征维度D
        model = CNN1DClassifier(
            input_channels=input_channels,
            num_classes=CONFIG["num_classes"],
        ).to(CONFIG["device"])

        # 9) 损失函数、优化器、调度器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=CONFIG["learning_rate"],
            weight_decay=CONFIG["weight_decay"],
        )

        scheduler = None
        if CONFIG["use_scheduler"]:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=CONFIG["scheduler_factor"],
                patience=CONFIG["scheduler_patience"],
                verbose=True,
            )

        print(f"设备：{CONFIG['device']}")
        print("开始训练...")

        # 10) 训练模型
        model, history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=CONFIG["device"],
            epochs=CONFIG["epochs"],
            use_early_stopping=CONFIG["use_early_stopping"],
            patience=CONFIG["patience"],
            scheduler=scheduler,
        )

        # 11) 绘制训练曲线
        plot_training_curves(history, CONFIG["output_dir"])

        # 12) 测试集评估
        test_loss, test_acc, y_true, y_pred = evaluate(
            model, test_loader, criterion, CONFIG["device"]
        )

        print("\n===== 测试集结果 =====")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")

        # 13) 分类报告与混淆矩阵
        class_names = [str(c) for c in label_encoder.classes_]
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            digits=4,
        )

        print("\n===== 分类报告 =====")
        print(report)

        # 保存分类报告
        report_path = os.path.join(CONFIG["output_dir"], "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Test Loss: {test_loss:.6f}\n")
            f.write(f"Test Accuracy: {test_acc:.6f}\n\n")
            f.write(report)

        # 保存混淆矩阵图
        plot_confusion_matrix(cm, class_names, CONFIG["output_dir"])

        # 14) 保存模型
        model_path = os.path.join(CONFIG["output_dir"], "cnn1d_fault_model.pth")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "label_encoder_classes": label_encoder.classes_,
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "config": CONFIG,
            },
            model_path,
        )
        print(f"模型已保存：{model_path}")
        print(f"分类报告已保存：{report_path}")

    except Exception as e:
        print(f"[主流程错误] {e}")
        raise


if __name__ == "__main__":
    main()