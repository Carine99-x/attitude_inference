"""Training phase 1."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPTS_DIR = os.path.dirname(__file__)
DATA_DIR    = os.path.join(SCRIPTS_DIR, "../data")
MODELS_DIR  = os.path.join(SCRIPTS_DIR, "../models")


class BehaviorDataset(Dataset):
    def __init__(self, csv_path, scaler=None, is_train=False):
        df = pd.read_csv(csv_path)
        features = df[['length', 'latency', 'sentiment']].values

        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['friendly', 'indifferent', 'hostile'])
        self.y = self.label_encoder.transform(df['attitude'])

        if is_train:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(features)
        else:
            self.X = scaler.transform(features) if scaler else features

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx], dtype=torch.float32),
                torch.tensor(self.y[idx], dtype=torch.long))


class AttitudeMLP(nn.Module):
    def __init__(self):
        super(AttitudeMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
        )

    def forward(self, x):
        return self.net(x)


def run_experiment():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading data and fitting scaler...")
    train_set = BehaviorDataset(os.path.join(DATA_DIR, "train.csv"), is_train=True)
    scaler    = train_set.scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print(f"Scaler saved. mean={scaler.mean_}")

    val_set      = BehaviorDataset(os.path.join(DATA_DIR, "val.csv"), scaler=scaler)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=64)

    model     = AttitudeMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Starting training...")
    for epoch in range(20):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/20 completed.")

    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "phase1_baseline.pth"))
    print("Model saved as 'models/phase1_baseline.pth'")

    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for bx, by in val_loader:
            _, preds = torch.max(model(bx), 1)
            all_preds.extend(preds.numpy())
            all_true.extend(by.numpy())

    cm = confusion_matrix(all_true, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                xticklabels=['Friendly', 'Indifferent', 'Hostile'],
                yticklabels=['Friendly', 'Indifferent', 'Hostile'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Phase 1')
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    print("Confusion matrix saved as 'models/confusion_matrix.png'")

    print("\nClassification Report:")
    print(classification_report(all_true, all_preds,
                                target_names=['Friendly', 'Indifferent', 'Hostile']))


if __name__ == "__main__":
    run_experiment()
