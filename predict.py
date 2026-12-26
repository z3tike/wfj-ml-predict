import torch
import pandas as pd
from model import LogisticRegressionModel
from preprocessing import MatchPreprocessor


MODEL_PATH = "cs2_model.pth"
DATA_PATH = "dataset.csv"


def main():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    feature_cols = checkpoint["feature_cols"]
    mean = checkpoint["mean"]
    std = checkpoint["std"]
    threshold = checkpoint.get("threshold", 0.5)

    processor = MatchPreprocessor(DATA_PATH)
    processor.load_data()
    processor.aggregate_matches()
    processor.build_features()

    team_a = input("Enter Team A's exact name: ").strip()
    team_b = input("Enter Team B's exact name: ").strip()

    if not team_a or not team_b or team_a == team_b:
        raise ValueError("Please enter two different, non-empty team names.")

    known_teams = set(processor.history.keys())
    if team_a not in known_teams:
        print(f"Warning: {team_a} does not appear in previous matches.")
    if team_b not in known_teams:
        print(f"Warning: {team_b} does not appear in previous matches.")

    feature_row = processor._feature_row(team_a, team_b)
    X_df = pd.DataFrame([[feature_row[c] for c in feature_cols]], columns=feature_cols)
    X = torch.tensor(X_df.values, dtype=torch.float32)
    X = (X - mean) / std

    model = LogisticRegressionModel(len(feature_cols))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logit = model(X)
        probability_a = torch.sigmoid(logit).item()

    probability_b = 1.0 - probability_a

    print("\n--- Predicted Result ---")
    print(f"{team_a}: {probability_a * 100:.1f}%")
    print(f"{team_b}: {probability_b * 100:.1f}%")
    print(
        "Team more likely to win according to the model: "
        f"{team_a if probability_a >= threshold else team_b}"
    )


if __name__ == "__main__":
    main()
