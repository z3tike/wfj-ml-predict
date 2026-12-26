import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from model import LogisticRegressionModel

DATA_PATH = "processed_matches.csv"
MODEL_PATH = "cs2_model.pth"
EPOCHS = 10000
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.01
TRAIN_RATIO = 0.75

torch.manual_seed(42)

def main():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    metadata = ["match_id", "date", "team_a", "team_b", "target"]
    feature_cols = [c for c in df.columns if c not in metadata]

    unique_dates = sorted(df["date"].unique())
    split_index = max(1, min(int(len(unique_dates) * TRAIN_RATIO), len(unique_dates) - 1))
    split_date = unique_dates[split_index]

    train_df = df[df["date"] < split_date].copy()
    test_df = df[df["date"] >= split_date].copy()

    X_train_df = train_df[feature_cols].astype(float)
    X_test_df = test_df[feature_cols].astype(float)

    mean = torch.tensor(X_train_df.mean().values, dtype=torch.float32)
    std = torch.tensor(X_train_df.std(ddof=0).values, dtype=torch.float32)
    std[std < 1e-8] = 1.0

    X_train = (torch.tensor(X_train_df.values, dtype=torch.float32) - mean) / std
    X_test = (torch.tensor(X_test_df.values, dtype=torch.float32) - mean) / std

    y_train = torch.tensor(train_df["target"].values, dtype=torch.float32).view(-1, 1)
    y_test = torch.tensor(test_df["target"].values, dtype=torch.float32).view(-1, 1)

    model = LogisticRegressionModel(len(feature_cols))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    model.train()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS} - Loss: {loss.item():.4f}")

    model.eval()

    with torch.no_grad():
        test_logits = model(X_test)
        probabilities = torch.sigmoid(test_logits)
        predictions = (probabilities >= 0.5).float()
        accuracy = (predictions == y_test).float().mean().item()
        test_loss = criterion(test_logits, y_test).item()

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.1f}%")
    print("\nTest predictions:")

    for i, (_, row) in enumerate(test_df.iterrows()):
        probability = probabilities[i].item()
        predicted = row["team_a"] if predictions[i].item() == 1 else row["team_b"]
        actual = row["team_a"] if row["target"] == 1 else row["team_b"]

        print(f"\n{row['team_a']} vs {row['team_b']}")
        print(f"{row['team_a']} probability: {probability * 100:.1f}%")
        print(f"Predicted: {predicted} | Actual: {actual}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_cols": feature_cols,
        "mean": mean,
        "std": std,
        "threshold": 0.5
    }, MODEL_PATH)

    print(f"\nTraining completed. Model saved: {MODEL_PATH}")
    print(f"Training matches: {len(train_df)} | Testing matches: {len(test_df)}")


if __name__ == "__main__":
    main()
