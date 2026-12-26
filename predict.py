
import torch
import pandas as pd

from model import LogisticRegressionModel
from preprocessing import MatchPreprocessor


MODEL_PATH = "cs2_model.pth"
DATA_PATH = "dataset.csv"


def main():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)

    feature_cols = checkpoint["feature_cols"]
    mean = checkpoint["mean"]
    std = checkpoint["std"]
    threshold = checkpoint.get("threshold", 0.5)

    processor = MatchPreprocessor(DATA_PATH)
    processor.load_data()
    processor.aggregate_matches()
    processor.build_features()

    team_a = input("Team A: ").strip()
    team_b = input("Team B: ").strip()

    if not team_a or not team_b or team_a == team_b:
        raise ValueError("Enter two different team names.")

    feature_row = processor._feature_row(team_a, team_b)

    X = torch.tensor([[feature_row[c] for c in feature_cols]], dtype=torch.float32)
    X = (X - mean) / std

    model = LogisticRegressionModel(len(feature_cols))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probability_a = torch.sigmoid(model(X)).item()

    probability_b = 1 - probability_a

    print("\n--- Predicted Result ---")
    print(f"{team_a}: {probability_a * 100:.1f}%")
    print(f"{team_b}: {probability_b * 100:.1f}%")
    print(f"Predicted winner: {team_a if probability_a >= threshold else team_b}")


if __name__ == "__main__":
    main()
