import os
import sys
import csv
import cv2
import mediapipe as mp
from features import normalize_landmarks

# Usage: py -3.11 collect_data.py <csv_file> <session_name>
# Example: py -3.11 collect_data.py data/all_sessions.csv bright_daylight
if len(sys.argv) < 3:
    print("Usage: py -3.11 collect_data.py <csv_file> <session_name>")
    sys.exit(1)

DATA_PATH = sys.argv[1]
SESSION = sys.argv[2]
KEYS = {ord('r'): 'rock', ord('p'): 'paper', ord('s'): 'scissors'}
TARGET = 100  # samples per class, per session

os.makedirs(os.path.dirname(DATA_PATH) or ".", exist_ok=True)

# Count samples already saved for THIS session (so you can resume later)
counts = {'rock': 0, 'paper': 0, 'scissors': 0}
file_exists = os.path.exists(DATA_PATH)
if file_exists:
    with open(DATA_PATH, newline='') as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 2 and row[-1] == SESSION and row[-2] in counts:
                counts[row[-2]] += 1

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with open(DATA_PATH, 'a', newline='') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow([f"f{i}" for i in range(63)] + ["label", "session"])

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        hand = None
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        if key in KEYS:
            label = KEYS[key]
            if hand is None:
                print("No hand detected, sample not saved")
            elif counts[label] >= TARGET:
                print(f"{label} already has {TARGET} samples in this session")
            else:
                raw = [c for p in hand.landmark for c in (p.x, p.y, p.z)]
                features = normalize_landmarks(raw)
                writer.writerow(list(features) + [label, SESSION])
                counts[label] += 1

        text = f"[{SESSION}] Rock {counts['rock']}/{TARGET} | Paper {counts['paper']}/{TARGET} | Scissors {counts['scissors']}/{TARGET}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "r=Rock p=Paper s=Scissors q=Quit", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Collect Data", frame)

cap.release()
hands.close()
cv2.destroyAllWindows()
print(f"Done. Session '{SESSION}' counts:", counts)