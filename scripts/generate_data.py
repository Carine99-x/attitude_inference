"""Generates behavior data."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from attitude_inference.simulator import get_attitude, generate_behavior

SCRIPTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(SCRIPTS_DIR, "../data")


def run_generation(num_samples=30000, train_ratio=0.7, val_ratio=0.15) -> None:
    """Generates simulation data and divides it into Train, Val, Test sets (70/15/15)."""
    np.random.seed(42)
    results = []
    print(f"Generating {num_samples} samples...")

    for _ in range(num_samples):
        content    = np.random.uniform(-1, 1)
        politeness = np.random.uniform(0, 1)
        attitude                   = get_attitude(content, politeness)
        latency, length, sentiment = generate_behavior(attitude)
        results.append({
            "content":    content,
            "politeness": politeness,
            "attitude":   attitude,
            "length":     length,
            "latency":    latency,
            "sentiment":  sentiment,
        })

    df = pd.DataFrame(results)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_end = int(num_samples * train_ratio)
    val_end   = int(num_samples * (train_ratio + val_ratio))

    train_df = df[:train_end]
    val_df   = df[train_end:val_end]
    test_df  = df[val_end:]

    os.makedirs(DATA_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(DATA_DIR, "val.csv"),     index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "test.csv"),   index=False)

    print(f"Total samples: {len(df)}")
    print("Saved to data/:")
    print(f"  - train.csv: {len(train_df)}")
    print(f"  - val.csv:   {len(val_df)}")
    print(f"  - test.csv:  {len(test_df)}")


if __name__ == "__main__":
    run_generation()
