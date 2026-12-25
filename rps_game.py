import time
import random
import collections
import cv2
import joblib
import mediapipe as mp
from features import normalize_landmarks

# ===== Settings =====
MOVES = ["rock", "paper", "scissors"]
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
COUNTER = {v: k for k, v in BEATS.items()}  # the move that beats the given move

COUNTDOWN = 3
DECISION_WINDOW = 1.0    # only the last second of the countdown decides the move
MIN_VOTES = 5            # at least this many confident frames in that window
RESULT_TIME = 3
WIN_SCORE = 5            # first to reach this score wins, change to 10 if you want
CONF_THRESHOLD = 0.70    # below this confidence the hand is "unclear" and is not counted

# ===== Models =====
MODEL_FILES = {
    "SVM": "model_svm.joblib",
    "KNN": "model_knn.joblib",
    "RF": "model_rf.joblib",
    "LogReg": "model_logreg.joblib",
}
MODELS = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
MODEL_NAMES = list(MODELS.keys())
model_index = 0  # starts with SVM


def current_model():
    return MODELS[MODEL_NAMES[model_index]]


# ===== Setup =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

score = {"player": 0, "computer": 0, "draw": 0}           # session score
totals = {"wins": 0, "losses": 0, "draws": 0}             # all-time (memory only)
history = []                                              # (timestamp, prediction) during countdown
player_history = []                                       # your move in every past round
state = "idle"                                            # idle -> countdown -> result -> (idle or gameover)
state_start = 0.0
cheat_mode = False
smart_mode = False
player_move = computer_move = outcome = None


def decide_winner(p, c):
    if p == c:
        return "draw"
    return "player" if BEATS[p] == c else "computer"


def predict_player_move():
    # Based only on past rounds, never on the current move
    if len(player_history) < 2:
        return random.choice(MOVES)
    counts = collections.Counter(player_history)
    return counts.most_common(1)[0][0]


def pick_computer_move(player_move):
    if cheat_mode:
        return COUNTER[player_move]             # sees your move (cheat)
    if smart_mode:
        return COUNTER[predict_player_move()]   # guesses from history
    return random.choice(MOVES)                 # random


def classify(raw):
    # Returns the gesture only if the model is confident enough, else None
    probs = current_model().predict_proba([normalize_landmarks(raw)])[0]
    best = probs.argmax()
    if probs[best] >= CONF_THRESHOLD:
        return current_model().classes_[best]
    return None


def decide_from_window():
    # Only frames from the LAST second of the countdown are counted
    window_start = state_start + COUNTDOWN - DECISION_WINDOW
    votes = collections.Counter(
        pred for t, pred in history if t >= window_start and pred is not None)
    if sum(votes.values()) < MIN_VOTES:
        return None
    return votes.most_common(1)[0][0]


def game_over():
    return score["player"] >= WIN_SCORE or score["computer"] >= WIN_SCORE


def draw_scoreboard(frame):
    h, w = frame.shape[:2]
    x0, y0, pw, ph = w - 250, 10, 240, 105

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (0, 255, 255), 1)

    total_games = totals["wins"] + totals["losses"] + totals["draws"]
    rate = (totals["wins"] / total_games * 100) if total_games else 0

    cv2.putText(frame, "SCOREBOARD", (x0 + 8, y0 + 22), FONT, 0.55, (0, 255, 255), 2)
    cv2.putText(frame, f"Session W:{score['player']} L:{score['computer']} D:{score['draw']}",
                (x0 + 8, y0 + 45), FONT, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"All-time W:{totals['wins']} L:{totals['losses']} D:{totals['draws']}",
                (x0 + 8, y0 + 65), FONT, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"Win rate: {rate:.0f}% ({total_games} games)",
                (x0 + 8, y0 + 88), FONT, 0.42, (0, 255, 0), 1)


cv2.namedWindow("Rock Paper Scissors", cv2.WINDOW_NORMAL)

# ===== Main loop =====
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # 1) Classify the current hand (None = hand seen but not confident)
    live = None
    hand_seen = False
    if res.multi_hand_landmarks:
        hand_seen = True
        hand = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        raw = [c for p in hand.landmark for c in (p.x, p.y, p.z)]
        live = classify(raw)

    now = time.time()
    if state == "countdown":
        history.append((now, live))

    # 2) Round state machine
    if state == "countdown" and now - state_start >= COUNTDOWN:
        player_move = decide_from_window()
        if player_move:
            computer_move = pick_computer_move(player_move)
            outcome = decide_winner(player_move, computer_move)
            score[outcome] += 1
            player_history.append(player_move)  # save AFTER deciding

            key = {"player": "wins", "computer": "losses", "draw": "draws"}[outcome]
            totals[key] += 1
        else:
            computer_move = outcome = None
        state, state_start = "result", now

    elif state == "result" and now - state_start >= RESULT_TIME:
        state = "gameover" if game_over() else "idle"

    # 3) Interface
    h, w = frame.shape[:2]
    if live:
        live_text = f"Live: {live}"
    elif hand_seen:
        live_text = "Live: unclear (low confidence)"
    else:
        live_text = "Live: -"
    cv2.putText(frame, live_text, (10, 30), FONT, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Dina {score['player']} | PC {score['computer']} | Draw {score['draw']}",
                (10, 65), FONT, 0.7, (255, 255, 255), 2)

    if cheat_mode:
        mode_text = "Mode: CHEAT (PC always wins)"
    elif smart_mode:
        mode_text = "Mode: SMART (PC learns your moves)"
    else:
        mode_text = "Mode: Random"
    cv2.putText(frame, mode_text, (10, 100), FONT, 0.6, (0, 165, 255), 2)
    cv2.putText(frame, f"Model: {MODEL_NAMES[model_index]}  (N: next)", (10, 135),
                FONT, 0.6, (0, 255, 255), 2)

    draw_scoreboard(frame)

    if state == "countdown":
        n = max(COUNTDOWN - int(now - state_start), 1)
        cv2.putText(frame, str(n), (w // 2 - 40, h // 2), FONT, 4, (0, 0, 255), 8)
        cv2.putText(frame, "Hold your move steady!", (10, h - 60), FONT, 0.7, (0, 255, 255), 2)

    elif state == "result":
        if outcome is None:
            msg = "No clear hand, try again"
        else:
            msg = {"player": "Dina win!", "computer": "PC win!", "draw": "Draw!"}[outcome]
            msg += f"   Dina: {player_move} | PC: {computer_move}"
        cv2.putText(frame, msg, (10, h - 30), FONT, 0.7, (0, 255, 0), 2)

    elif state == "gameover":
        if score["player"] > score["computer"]:
            winner = "Dina win!"
        elif score["computer"] > score["player"]:
            winner = "PC win!"
        else:
            winner = "Draw!"
        cv2.putText(frame, winner, (w // 2 - 250, h // 2 - 20), FONT, 2.5, (0, 0, 255), 6)
        cv2.putText(frame, "R: new game | Q: quit", (w // 2 - 180, h // 2 + 40),
                    FONT, 0.8, (230, 230, 230), 2)

    else:
        cv2.putText(frame, "SPACE: start | M: cheat | T: smart | N: model | F: end | R: reset | X: clear all-time | Q: quit",
                    (10, h - 30), FONT, 0.5, (200, 200, 200), 2)

    cv2.imshow("Rock Paper Scissors", frame)

    # 4) Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and state in ("idle", "result"):
        state, state_start = "countdown", now
        history = []
    if key == ord("m"):
        cheat_mode = not cheat_mode
    if key == ord("t"):
        smart_mode = not smart_mode
    if key == ord("n"):
        model_index = (model_index + 1) % len(MODEL_NAMES)
    if key == ord("f") and state != "gameover":
        state = "gameover"
    if key == ord("r"):
        score = {"player": 0, "computer": 0, "draw": 0}
        player_history = []
        state = "idle"
    if key == ord("x"):
        totals = {"wins": 0, "losses": 0, "draws": 0}

cap.release()
hands.close()
cv2.destroyAllWindows()
