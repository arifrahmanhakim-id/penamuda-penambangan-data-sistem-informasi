"""Bab 5: bobot data pada tiap putaran AdaBoost."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

df = pd.read_csv("data/langganan.csv")
x = df[["bulan"]].to_numpy(float)
y = np.where(df["aktif"] == "ya", 1, -1)
w = np.full(len(y), 1 / len(y))

fig, axs = plt.subplots(3, 1, figsize=(3.27, 3.2),
                        dpi=200, sharex=True)
for t, ax in enumerate(axs, start=1):
    s = DecisionTreeClassifier(max_depth=1)
    h = s.fit(x, y, sample_weight=w).predict(x)
    warna = [MARUN if v == 1 else ABU for v in y]
    ax.bar(x[:, 0], w, color=warna, width=.7)
    for xi, hi, yi in zip(x[:, 0], h, y):
        if hi != yi:
            ax.text(xi, 0.01, "×", ha="center",
                    color="white", fontsize=8)
    ax.set_ylabel(f"bobot t={t}")
    ax.set_ylim(0, .2)
    ax.spines[["top", "right"]].set_visible(False)
    eps = w[h != y].sum()
    a = np.log((1 - eps) / eps)
    w = w * np.exp(a * (h != y))
    w = w / w.sum()
axs[-1].set_xticks(range(1, 11))
axs[-1].set_xlabel("bulan berlangganan (A1 s.d. A10)")
fig.tight_layout()
fig.savefig("gambar/g5-01-bobot.png")
print("tersimpan: g5-01")
