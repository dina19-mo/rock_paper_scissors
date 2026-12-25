import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("data/all_sessions.csv")
X = df.iloc[:, :63].values
y = df["label"].values
labels = ["paper", "rock", "scissors"]

X_search, X_final, y_search, y_final = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "SVM (RBF)": (SVC(kernel="rbf"),
                  {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}),
    "KNN": (KNeighborsClassifier(),
            {"kneighborsclassifier__n_neighbors": [3, 5, 7, 9]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"randomforestclassifier__n_estimators": [100, 200],
                       "randomforestclassifier__max_depth": [None, 10]}),
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"logisticregression__C": [0.1, 1, 10]}),
}

names, accs, train_times, pred_times, matrices = [], [], [], [], []

for name, (estimator, grid) in candidates.items():
    pipe = make_pipeline(StandardScaler(), estimator)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy")

    start = time.time()
    search.fit(X_search, y_search)
    train_time = time.time() - start

    start = time.time()
    pred = search.best_estimator_.predict(X_final)
    pred_time = time.time() - start

    names.append(name)
    accs.append(accuracy_score(y_final, pred) * 100)
    train_times.append(train_time)
    pred_times.append(pred_time * 1000)
    matrices.append(confusion_matrix(y_final, pred, labels=labels))

fig = plt.figure(figsize=(16, 9))

for i, (name, cm) in enumerate(zip(names, matrices)):
    ax = fig.add_subplot(2, 4, i + 1)
    ax.imshow(cm, cmap="Blues")
    ax.set_title(name)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for r in range(3):
        for c in range(3):
            color = "white" if cm[r, c] > cm.max() / 2 else "black"
            ax.text(c, r, cm[r, c], ha="center", va="center", color=color, fontsize=12)

ax_acc = fig.add_subplot(2, 2, 3)
ax_acc.bar(names, accs, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"])
ax_acc.set_title("Final test accuracy (%)")
ax_acc.set_ylim(90, 101)
ax_acc.tick_params(axis="x", rotation=15)
for i, v in enumerate(accs):
    ax_acc.text(i, v + 0.2, f"{v:.1f}", ha="center")

ax_time = fig.add_subplot(2, 2, 4)
x = np.arange(len(names))
ax_time.bar(x - 0.2, train_times, width=0.4, label="Train time (s)")
ax_time.bar(x + 0.2, pred_times, width=0.4, label="Predict time (ms)")
ax_time.set_xticks(x)
ax_time.set_xticklabels(names, rotation=15)
ax_time.set_title("Speed comparison")
ax_time.legend()

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.show()