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


ARCHITECTURES = {
    "shallow": [3, 8, 3],
    "medium":  [3, 16, 8, 3],
    "deep":    [3, 32, 16, 8, 3],
}


class AttitudeMLP(nn.Module):
    def __init__(self, layers: list) -> None:
        super().__init__()
        modules = []
        for i in range(len(layers) - 1):
            modules.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                modules.append(nn.ReLU())
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_experiment():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # fit scaler once on train data
    print("Loading data and fitting scaler...")
    train_set = BehaviorDataset(os.path.join(DATA_DIR, "train.csv"), is_train=True)
    scaler    = train_set.scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print(f"Scaler saved. mean={scaler.mean_}\n")

    val_set      = BehaviorDataset(os.path.join(DATA_DIR, "val.csv"), scaler=scaler)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=32)

    criterion = nn.CrossEntropyLoss()

    for arch_name, layers in ARCHITECTURES.items():
        print(f"{'='*50}")
        print(f"Training: {arch_name} — layers: {layers}")
        print(f"{'='*50}")

        torch.manual_seed(42)
        model     = AttitudeMLP(layers)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(1, 101):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(batch_X), batch_y)
                loss.backward()
                optimizer.step()

            if epoch % 10 == 0:
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for bx, by in val_loader:
                        val_loss += criterion(model(bx), by).item()
                print(f"Epoch {epoch}/100 — val loss: {val_loss/len(val_loader):.4f}")

        # save model
        model_path = os.path.join(MODELS_DIR, f"phase1_{arch_name}.pth")
        torch.save(model.state_dict(), model_path)
        print(f"Model saved: models/phase1_{arch_name}.pth")

        # evaluate
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                preds = torch.argmax(model(bx), dim=1)
                all_preds.extend(preds.numpy())
                all_true.extend(by.numpy())

        # confusion matrix
        cm = confusion_matrix(all_true, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                    xticklabels=['Friendly', 'Indifferent', 'Hostile'],
                    yticklabels=['Friendly', 'Indifferent', 'Hostile'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix — phase1_{arch_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, f"cm_phase1_{arch_name}.png"))
        plt.close()
        print(f"Confusion matrix saved: models/cm_phase1_{arch_name}.png")

        print(f"\nClassification Report — {arch_name}:")
        print(classification_report(all_true, all_preds,
                                    target_names=['Friendly', 'Indifferent', 'Hostile']))


if __name__ == "__main__":
    run_experiment()