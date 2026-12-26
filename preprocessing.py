import pandas as pd

class MatchPreprocessor:
    REQUIRED_COLUMNS = [
        "match_id", "match_date", "team", "opponent",
        "team_score", "opponent_score", "winner",
        "kills", "deaths", "assists", "ADR", "HS_percent"
    ]

    FEATURE_COLUMNS = [
        "winrate_diff", "matches_diff", "score_diff_diff",
        "kills_diff", "deaths_diff", "adr_diff", "hs_diff", "kd_diff"
    ]

    def __init__(self, csv_path="dataset.csv"):
        self.csv_path = csv_path
        self.df = None
        self.matches = None
        self.history = {}

    def load_data(self):
        self.df = pd.read_csv(self.csv_path)

        missing = [c for c in self.REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        self.df["match_date"] = pd.to_datetime(self.df["match_date"], errors="coerce")
        if self.df["match_date"].isna().any():
            raise ValueError("Invalid match_date values found.")

        numeric = ["team_score", "opponent_score", "kills", "deaths", "assists", "ADR", "HS_percent"]
        self.df[numeric] = self.df[numeric].apply(pd.to_numeric, errors="coerce").fillna(0)

        mask = (
            (self.df["match_id"].astype(str) == "M14") &
            (self.df["team"].astype(str) == "drift") &
            (self.df["team_score"] < self.df["opponent_score"])
        )

        old_team = self.df.loc[mask, "team"].copy()
        self.df.loc[mask, "team"] = self.df.loc[mask, "opponent"]
        self.df.loc[mask, "opponent"] = old_team

        print(f"Player rows: {len(self.df)}")
        print(f"Unique matches: {self.df['match_id'].nunique()}")

        return self.df

    def aggregate_matches(self):
        if self.df is None:
            self.load_data()

        rows = []

        for match_id, match_df in self.df.groupby("match_id"):
            teams = match_df["team"].dropna().astype(str).unique()
            winners = match_df["winner"].dropna().astype(str).unique()

            if len(teams) != 2:
                raise ValueError(f"{match_id}: Expected 2 teams, found {list(teams)}")

            if len(winners) != 1:
                raise ValueError(f"{match_id}: Invalid winner.")

            for team in teams:
                team_df = match_df[match_df["team"].astype(str) == team]

                rows.append({
                    "match_id": str(match_id),
                    "date": match_df["match_date"].iloc[0],
                    "team": team,
                    "opponent": str(team_df["opponent"].iloc[0]),
                    "winner": winners[0],
                    "team_score": float(team_df["team_score"].iloc[0]),
                    "opponent_score": float(team_df["opponent_score"].iloc[0]),
                    "kills": float(team_df["kills"].sum()),
                    "deaths": float(team_df["deaths"].sum()),
                    "assists": float(team_df["assists"].sum()),
                    "adr": float(team_df["ADR"].mean()),
                    "hs": float(team_df["HS_percent"].mean())
                })

        self.matches = pd.DataFrame(rows)
        return self.matches

    @staticmethod
    def _summary(history):
        if not history:
            return {
                "winrate": 0.5, "matches": 0.0, "score_diff": 0.0,
                "kills": 0.0, "deaths": 0.0, "adr": 0.0,
                "hs": 0.0, "kd": 1.0
            }

        count = len(history)
        wins = sum(x["win"] for x in history)
        kills = sum(x["kills"] for x in history) / count
        deaths = sum(x["deaths"] for x in history) / count

        return {
            "winrate": wins / count,
            "matches": float(count),
            "score_diff": sum(x["score_diff"] for x in history) / count,
            "kills": kills,
            "deaths": deaths,
            "adr": sum(x["adr"] for x in history) / count,
            "hs": sum(x["hs"] for x in history) / count,
            "kd": kills / max(deaths, 1.0)
        }

    def _feature_row(self, team_a, team_b):
        a = self._summary(self.history.get(team_a, []))
        b = self._summary(self.history.get(team_b, []))

        return {
            "winrate_diff": a["winrate"] - b["winrate"],
            "matches_diff": a["matches"] - b["matches"],
            "score_diff_diff": a["score_diff"] - b["score_diff"],
            "kills_diff": a["kills"] - b["kills"],
            "deaths_diff": a["deaths"] - b["deaths"],
            "adr_diff": a["adr"] - b["adr"],
            "hs_diff": a["hs"] - b["hs"],
            "kd_diff": a["kd"] - b["kd"]
        }

    def build_features(self):
        if self.matches is None:
            self.aggregate_matches()

        self.history = {}
        output = []

        for date, day_df in self.matches.sort_values(["date", "match_id"]).groupby("date", sort=True):
            day_updates = []

            for match_id in day_df["match_id"].unique():
                match_rows = day_df[day_df["match_id"] == match_id]
                teams = sorted(match_rows["team"].astype(str).unique())

                if len(teams) != 2:
                    raise ValueError(f"{match_id}: Invalid teams.")

                team_a, team_b = teams
                features = self._feature_row(team_a, team_b)
                winner = str(match_rows["winner"].iloc[0])

                if winner not in (team_a, team_b):
                    raise ValueError(f"{match_id}: Invalid winner: {winner}")

                output.append({
                    "match_id": match_id,
                    "date": date,
                    "team_a": team_a,
                    "team_b": team_b,
                    **features,
                    "target": int(winner == team_a)
                })

                for team in (team_a, team_b):
                    team_row = match_rows[match_rows["team"].astype(str) == team].iloc[0]

                    day_updates.append((
                        team,
                        {
                            "win": int(winner == team),
                            "score_diff": float(team_row["team_score"] - team_row["opponent_score"]),
                            "kills": float(team_row["kills"]),
                            "deaths": float(team_row["deaths"]),
                            "adr": float(team_row["adr"]),
                            "hs": float(team_row["hs"])
                        }
                    ))

            for team, result in day_updates:
                self.history.setdefault(team, []).append(result)

        result_df = pd.DataFrame(output).sort_values(["date", "match_id"]).reset_index(drop=True)
        result_df.to_csv("processed_matches.csv", index=False)

        print(f"Preprocessed matches: {len(result_df)}")
        print(result_df["target"].value_counts().sort_index())
        print("Saved: processed_matches.csv")

        return result_df

    def process(self):
        self.load_data()
        self.aggregate_matches()
        return self.build_features()


if __name__ == "__main__":
    MatchPreprocessor("dataset.csv").process()
