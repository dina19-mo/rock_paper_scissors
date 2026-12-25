# Rock Paper Scissors with Machine Learning

A webcam game where you play Rock, Paper, Scissors against the computer. The camera detects your hand with MediaPipe, and a classical ML model (SVM, KNN, Random Forest or Logistic Regression) recognizes your gesture ----> See [Rock_Paper_Scissors_Final_Report] for full results and methodology.

## Results

- Trained on 3100 samples from 9 recording sessions (different backgrounds, lighting, hands).
- Leave-one-session-out evaluation with the SVM (RBF): mean accuracy 98.4%, lowest session 88.3%.
- Final test split: SVM 99.4%, KNN 99.4%, Random Forest 98.7%, Logistic Regression 98.9%.

## Requirements

- Python 3.11 (MediaPipe does not work with newer versions used here)
- A webcam

## Setup

```bash
py -3.11 -m pip install -r requirements.txt
```

## Run the game

```bash
py -3.11 rps_game.py
```

## Controls

| Key | Action |
|---|---|
| SPACE | Start a round (3 second countdown) |
| N | Switch model (SVM, KNN, RF, LogReg) |
| M | Cheat mode (computer always wins) |
| T | Smart mode (computer predicts your past moves) |
| F | End the game |
| R | Reset the session |
| X | Reset the all-time score |
| Q | Quit |

## Game modes

- **Random:** the computer picks randomly.
- **Smart:** the computer guesses your most common past move and plays the move that beats it.
- **Cheat:** the computer always plays the move that beats yours.

## Project structure

- `rps_game.py`: the game.
- `features.py`: normalizes the 21 hand landmarks (wrist as origin, scaled by the largest distance).
- `collect_data.py`: records hand samples into a CSV file.
- `train_all_models.py`: trains and saves the four models.
- `model_*.joblib`: trained models.
- `data/all_sessions.csv`: training data.

## Limitations

- The data comes from one person, so accuracy for other people may be lower.
- Paper and Scissors are the most confused pair.
- Requires a webcam and runs locally (it does not run in Google Colab).
