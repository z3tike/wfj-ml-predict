# CS2 Match Prediction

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

5. The machine learning model

The model.py file contains the model.

I decided to use logistic regression instead of a large neural network.

The reason is simple: the dataset is quite small, so a complicated neural network would probably not be a good choice.

The model receives the calculated statistics and first calculates a linear score:

$$
z = \mathbf{w}^{T}\mathbf{x} + b
$$

Where:

$\mathbf{x}$ is the input feature vector containing the differences between the teams' statistics.

$\mathbf{w}$ is the vector of learned model weights.

$b$ is the bias.

$z$ is the model's raw output, also called the logit.

The sigmoid function converts this score into a value between 0 and 1:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The predicted probability that Team A wins is:

$$
P(A\text{ wins}\mid\mathbf{x}) =
\sigma(\mathbf{w}^{T}\mathbf{x}+b)
$$

The probability for Team B is calculated by subtracting Team A's probability from 1:

$$
P(B\text{ wins}\mid\mathbf{x}) =
1-P(A\text{ wins}\mid\mathbf{x})
$$

### Predicted probability curve

The following graph shows how the predicted probability of Team A winning changes depending on the relative strength of the two teams.

![Predicted Probability of Team A Winning](https://github.com/z3tike/wfj-ml-predict/blob/fdde1f9dcdfdac26529e993944aaa3f1705e9268/f0130eae-f4b2-428a-b221-4675b34f9142.png)

The blue curve represents the predicted probability calculated by the sigmoid function.

The black dots represent previous match results:

- `1` means Team A won.
- `0` means Team B won.

When Team A has a higher relative strength, its predicted probability of winning increases.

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

The Binary Cross Entropy loss function can be expressed mathematically as:

$$
L(y,p) =
-\left[
y\log(p)+(1-y)\log(1-p)
\right]
$$

Where:

- $y$ is the actual result (0 or 1).
- $p$ is the predicted probability.
- $L$ is the calculated loss.

The goal of training is to minimize this loss.

**Note:** `BCEWithLogitsLoss` works directly with the raw logits and combines the sigmoid and loss calculations in a numerically stable way.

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
| `pct.png` | Predicted probability graph |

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
