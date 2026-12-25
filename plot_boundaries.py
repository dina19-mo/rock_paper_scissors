import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/all_sessions.csv")
X = df.iloc[:, :63].values
y = df["label"].values

X_scaled = StandardScaler().fit_transform(X)
X2 = PCA(n_components=2).fit_transform(X_scaled)

labels = ["paper", "rock", "scissors"]
point_colors = {"paper": "#1f77b4", "rock": "#d62728", "scissors": "#2ca02c"}
region_cmap = ListedColormap(["#1f77b4", "#d62728", "#2ca02c"])

configs = [
    ("Linear, C=1", dict(kernel="linear", C=1.0)),
    ("RBF, C=1", dict(kernel="rbf", C=1.0, gamma="scale")),
    ("Poly, degree=3, C=1", dict(kernel="poly", degree=3, C=1.0)),
]

x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, (name, params) in zip(axes, configs):
    clf = SVC(**params).fit(X2, y)

    Z = clf.predict(grid)
    Z = pd.Series(Z).map({l: i for i, l in enumerate(labels)}).values.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap=region_cmap)

    for label in labels:
        mask = y == label
        ax.scatter(X2[mask, 0], X2[mask, 1], c=point_colors[label],
                   label=label, edgecolor="k", s=25)

    sv = clf.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=120, facecolors="none",
               edgecolors="black", linewidths=1.2)

    ax.set_title(f"{name}\nSupport vectors: {len(sv)}")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")

axes[0].legend()
plt.tight_layout()
plt.savefig("decision_boundaries.png", dpi=120)
plt.show()