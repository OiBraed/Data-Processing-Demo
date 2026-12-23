#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified 2D CNN demo for 3-channel time-series/vibration fault diagnosis.
Public portfolio version: keeps a clean training pipeline while omitting
proprietary experiment strategies and high-precision tuning details.
"""

import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = "./demo_data"
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 10
N_SAMPLES = 512
MAX_SAMPLES_PER_FILE = 20
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_label(file_name):
    return 0 if "normal" in file_name.lower() else 1


def clean_signal(sig, sigma=1):
    return gaussian_filter1d(sig, sigma=sigma)


def extract_samples(file_path, n_len, max_samples):
    """Read 3-column Excel, smooth, slice into fixed-length samples."""
    df = pd.read_excel(file_path, usecols=[0, 1, 2])
    if df.shape[1] < 3:
        return []
    ch1 = clean_signal(df.iloc[:, 0].values.astype(np.float32))
    ch2 = clean_signal(df.iloc[:, 1].values.astype(np.float32))
    ch3 = clean_signal(df.iloc[:, 2].values.astype(np.float32))

    total_len = len(ch1)
    if total_len < n_len:
        return []

    samples = []
    for start in range(0, total_len - n_len + 1, n_len):
        sample = np.stack(
            [ch1[start:start + n_len],
             ch2[start:start + n_len],
             ch3[start:start + n_len]],
            axis=0
        )
        samples.append(sample)
        if len(samples) >= max_samples:
            break
    return samples


class SimpleCNN(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(16, 32, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((16, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_dataset(file_list, label_list):
    xs, ys = [], []
    for f, label in zip(file_list, label_list):
        samples = extract_samples(f, N_SAMPLES, MAX_SAMPLES_PER_FILE)
        for s in samples:
            xs.append(s)
            ys.append(label)
    x = torch.tensor(np.array(xs, dtype=np.float32)).unsqueeze(-1)
    y = torch.tensor(np.array(ys, dtype=np.float32)).view(-1, 1)
    return x, y


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
    preds = (probs > 0.5).astype(int).flatten()
    acc = accuracy_score(y.numpy().flatten(), preds)
    f1 = f1_score(y.numpy().flatten(), preds)
    return acc, f1


def main():
    print(f"Using device: {device}")
    files = [
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.endswith((".xls", ".xlsx"))
    ]
    files.sort()
    labels = [parse_label(os.path.basename(f)) for f in files]

    if len(files) < 4:
        raise RuntimeError("Not enough demo files. Run generate_dummy_data.py first.")

    train_files, test_files, train_labels, test_labels = train_test_split(
        files, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    x_train, y_train = build_dataset(train_files, train_labels)
    x_test, y_test = build_dataset(test_files, test_labels)
    print(f"Train slices: {x_train.shape[0]}, Test slices: {x_test.shape[0]}")

    model = SimpleCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_losses, val_accs = [], []
    best_acc = 0.0
    best_path = os.path.join(OUTPUT_DIR, "best_model.pth")

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for i in range(0, len(x_train), BATCH_SIZE):
            xb = x_train[i:i + BATCH_SIZE].to(device)
            yb = y_train[i:i + BATCH_SIZE].to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, (len(x_train) // BATCH_SIZE))
        train_losses.append(avg_loss)

        test_acc, test_f1 = evaluate(model, x_test, y_test)
        val_accs.append(test_acc)
        print(f"Epoch {epoch + 1:02d} | loss={avg_loss:.4f} | test_acc={test_acc:.4f} | f1={test_f1:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_path)

    elapsed = time.time() - start

    # 保存结果
    pd.DataFrame([{
        "best_test_acc": best_acc,
        "epochs": EPOCHS,
        "n_samples": N_SAMPLES,
        "train_time_sec": round(elapsed, 2),
    }]).to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)

    # 简单训练曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(val_accs)
    plt.title("Test Accuracy")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curve.png"), dpi=150)
    plt.close()

    print(f"Done. Best test acc: {best_acc:.4f}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
