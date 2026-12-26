# CS2 Match Predictor

## 1. What is this project?

This is a small Python project that tries to predict which of two Counter-Strike 2 teams is more likely to win a match.

The program uses data from previous matches to make its predictions. It looks at things like team wins, kills, deaths, ADR and head-to-head performance.

The project uses **PyTorch** to build and train a simple machine learning model.

It is important to know that this is only a prediction. It cannot know the future, and its results are not always correct.

## 2. How does it work?

The project has four main steps:

1. Load the match data.
2. Process the data and calculate useful statistics.
3. Train the machine learning model.
4. Use the trained model to predict a match.

Let's look at each step.

## 3. The dataset

The program reads match information from a file called `dataset.csv`.

The dataset contains information such as:

- `match_date` – when the match was played.
- `team` – the team name.
- `opponent` – the opposing team.
- `team_score` – the team's score.
- `opponent_score` – the opponent's score.
- `winner` – the winner of the match.
- `kills` – number of kills.
- `deaths` – number of deaths.
- `ADR` – average damage per round.
- `HS_percent` – headshot percentage.
- `rating` – player rating.

Each match contains multiple rows because every player's statistics are stored separately.

For example, if a match has 10 players, it usually has 10 rows in the CSV file.

## 4. Data preprocessing

The `preprocessing.py` file is responsible for preparing the dataset.

The model cannot directly use all the original player rows, so the program first combines the player statistics into team-level statistics.

For example:

If a team has five players, the program adds their kills together and calculates average ADR and headshot percentage.

It also calculates historical statistics for each team.

These include:

- Win rate
- Number of previous matches
- Score difference
- Total kills and deaths
- Average ADR
- Average headshot percentage
- Kill/death ratio

The program then compares the two teams.

For example:

If Team A has a 60% win rate and Team B has a 40% win rate, the difference is 20 percentage points.

The model uses these differences as input data.

**An important detail:** The program only uses information from matches played before the match it is processing. This helps prevent the model from accidentally using future information.

## 5. The machine learning model

The `model.py` file contains the model.

I decided to use logistic regression instead of a large neural network.

The reason is simple: the dataset is quite small, so a complicated neural network would probably not be a good choice.

The model receives the calculated statistics and produces a number between 0 and 1 after applying the sigmoid function.

This number represents the estimated probability that Team A wins.

For example:

- 0.75 means an estimated 75% chance for Team A.
- 0.25 means an estimated 25% chance for Team A.

The probability for Team B is calculated by subtracting Team A's probability from 1.

## 6. Training the model

The `train.py` file trains the model.

During training, the model compares its predictions with the actual match results.

It calculates the loss, which measures how far its predictions are from the correct answers.

The goal is to reduce this loss during training.

The training process uses:

- **BCEWithLogitsLoss** – measures prediction error.
- **Adam optimizer** – updates the model's parameters.
- **Weight decay** – helps reduce overfitting.
- **Normalization** – scales the input features so they are easier for the model to work with.

The model is also tested on matches that come later in time than the training matches. This gives a more realistic idea of how it might perform on unseen matches.

After training, the model is saved as:

`cs2_model.pth`

This file contains the trained model parameters and the information needed to prepare the input data for predictions.

## 7. Making predictions

The `predict.py` file loads the trained model and asks the user to enter two team names.

For example:

```text
Enter Team A's exact name: Team A
Enter Team B's exact name: Team B
```

The program calculates their statistics using the available match history and sends them to the model.

A possible result could look like this:

```text
--- Predicted Result ---
Team A: 65.3%
Team B: 34.7%

Team more likely to win according to the model: Team A
```

This means the model estimates that Team A is more likely to win.

It does not mean Team A will definitely win.

## 8. Project files

The project contains these main files:

| File | Purpose |
|---|---|
| `dataset.csv` | Original match data |
| `preprocessing.py` | Loads and prepares the data |
| `model.py` | Defines the logistic regression model |
| `train.py` | Trains and saves the model |
| `predict.py` | Makes predictions |
| `processed_matches.csv` | Prepared match data |
| `cs2_model.pth` | Saved trained model |

## 9. How to run the project

First, install the required libraries:

```bash
pip install torch pandas
```

Make sure all the Python files and `dataset.csv` are in the same project folder.

Then run the training script:

```bash
python train.py
```

After the model has been trained and saved, run:

```bash
python predict.py
```

Enter the names of the two teams when asked.

## 10. Limitations

There are some limitations to this project.

- The dataset is small, so the predictions may not be very reliable.
- Teams can improve or get worse over time.
- The model only knows the information included in the dataset.
- It does not consider every possible factor, such as roster changes, player form or map-specific strategies.
- A high predicted probability does not guarantee a win.

The project is mainly an experiment to learn how machine learning works with real CS2 match statistics.

## 11. What I learned

While making this project, I learned how to:

- Work with CSV files using pandas.
- Clean and prepare data.
- Calculate statistics from previous matches.
- Build a machine learning model with PyTorch.
- Train a model using a loss function and an optimizer.
- Save and load a trained model.
- Use a trained model to make predictions.

Overall, this project helped me understand the basic process of creating a machine learning application, from raw data to a working prediction.