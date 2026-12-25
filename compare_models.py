import time
import pandas as pd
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

summary = []

for name, (estimator, grid) in candidates.items():
    pipe = make_pipeline(StandardScaler(), estimator)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=1)

    start = time.time()
    search.fit(X_search, y_search)
    train_time = time.time() - start

    start = time.time()
    pred = search.best_estimator_.predict(X_final)
    pred_time = time.time() - start

    final_acc = accuracy_score(y_final, pred)
    summary.append({
        "model": name,
        "cv_accuracy": round(search.best_score_, 3),
        "final_test_accuracy": round(final_acc, 3),
        "best_params": search.best_params_,
        "train_time_s": round(train_time, 2),
        "predict_time_s": round(pred_time, 4),
    })

    print("=" * 60)
    print(name)
    print("Best params:", search.best_params_)
    print(f"CV accuracy: {search.best_score_:.3f} | Final test: {final_acc:.3f}")
    print(pd.DataFrame(confusion_matrix(y_final, pred, labels=labels),
                       index=[f"true_{l}" for l in labels],
                       columns=[f"pred_{l}" for l in labels]))
    print()

result = pd.DataFrame(summary).sort_values("final_test_accuracy", ascending=False)
print("=" * 60)
print("SUMMARY")
print(result.to_string(index=False))