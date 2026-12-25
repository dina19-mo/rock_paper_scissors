import joblib
import pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Load ALL sessions (both hands, all lighting and backgrounds)
df = pd.read_csv("data/all_sessions.csv")
X = df.iloc[:, :63].values   # first 63 columns = features
y = df["label"].values       # label column (session column is ignored)

# Best settings from stage 5. probability=True lets the game show confidence.
models = {
    "svm": make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", C=1, gamma="scale", probability=True)),
    "knn": make_pipeline(StandardScaler(),
                         KNeighborsClassifier(n_neighbors=3)),
    "rf": make_pipeline(StandardScaler(),
                        RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)),
    "logreg": make_pipeline(StandardScaler(),
                            LogisticRegression(C=10, max_iter=2000)),
}

for name, model in models.items():
    model.fit(X, y)
    joblib.dump(model, f"model_{name}.joblib")
    print("Saved", f"model_{name}.joblib")

print("Done. Trained on", len(y), "samples")