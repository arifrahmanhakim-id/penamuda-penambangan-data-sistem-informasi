"""Bab 8: kurva entropi/Gini dan gambar pohon."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import (DecisionTreeClassifier,
                          plot_tree)

MARUN, ABU = "#7B1E2B", "#9A9AA0"
p = np.linspace(0.001, 0.999, 300)
h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
fig, ax = plt.subplots(figsize=(3.85, 2.3), dpi=200)
ax.plot(p, h, color=MARUN, label="Entropi")
ax.plot(p, 2 * p * (1 - p), color=ABU, ls="--",
        label="Gini")
ax.scatter([9 / 14], [0.9403], color=MARUN, s=18)
ax.text(9 / 14 + .02, .96, "akar (9/14)", fontsize=8)
ax.set_xlabel("Proporsi kelas ya")
ax.set_ylabel("Ketidakmurnian")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g8-01-entropi.png")

df = pd.read_csv("data/pelanggan14.csv")
F = ["kanal", "harga", "kirim", "member"]
X = pd.get_dummies(df[F], dtype=int)
pohon = DecisionTreeClassifier(criterion="entropy",
                               random_state=0)
pohon.fit(X, df["beli_lagi"])
fig, ax = plt.subplots(figsize=(3.85, 5.0), dpi=200)
plot_tree(pohon, feature_names=list(X.columns),
          class_names=list(pohon.classes_),
          impurity=False, rounded=True, fontsize=8,
          ax=ax, node_ids=False, proportion=False)
for t in ax.texts:
    kotak = t.get_bbox_patch()
    if kotak is not None:
        kotak.set(fc="#F4ECEE", ec=MARUN)
fig.tight_layout()
fig.savefig("gambar/g8-04-pohon.png")
print("tersimpan: g8-01, g8-04")
