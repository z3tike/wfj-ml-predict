import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from model import LogisticRegressionModel


DATA_PATH = "processed_matches.csv"
MODEL_PATH = "cs2_model.pth"

EPOCHS = 5000
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.1

torch.manual_seed(42)


def main():
    print("Loading processed match data")

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    metadata = ["match_id", "date", "team_a", "team_b", "target"]
    feature_cols = [c for c in df.columns if c not in metadata]

    if len(df) < 5:
        raise ValueError("Not enough matches for training.")

    if df[feature_cols].isnull().any().any():
        raise ValueError("The feature data contains missing values.")

    if df["target"].nunique() < 2:
        raise ValueError("The dataset must contain both target classes.")

    print(f"Total matches: {len(df)}")
    print(f"Number of features: {len(feature_cols)}")

    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    # Prepare all available matches
    X_df = df[feature_cols].astype(float)

    mean = torch.tensor(
        X_df.mean().values,
        dtype=torch.float32
    )

    std = torch.tensor(
        X_df.std(ddof=0).values,
        dtype=torch.float32
    )

    std[std < 1e-8] = 1.0

    X = torch.tensor(
        X_df.values,
        dtype=torch.float32
    )

    y = torch.tensor(
        df["target"].values,
        dtype=torch.float32
    ).view(-1, 1)

    X = (X - mean) / std

    model = LogisticRegressionModel(len(feature_cols))

    criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print("\nStarting training on all matches...")

    model.train()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 25 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"- Loss: {loss.item():.4f}"
            )

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_cols": feature_cols,
        "mean": mean,
        "std": std,
        "threshold": 0.5,
    }, MODEL_PATH)

    print("\nTraining completed successfully.")
    print(f"Matches used for training: {len(df)}")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
