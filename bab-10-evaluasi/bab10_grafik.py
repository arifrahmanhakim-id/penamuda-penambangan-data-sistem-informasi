"""Bab 10: matriks kebingungan dan kurva ROC."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (confusion_matrix,
                             roc_curve)

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU = "#7B1E2B", "#9A9AA0"
df = pd.read_csv("data/skor.csv")
y, s = df["aktual"], df["skor"]
cm = confusion_matrix(y, (s >= 0.5).astype(int),
                      labels=[1, 0])
nama = [["TP", "FN"], ["FP", "TN"]]
fig, ax = plt.subplots(figsize=(2.72, 2.38), dpi=200)
peta = LinearSegmentedColormap.from_list(
    "marun", ["#FFFFFF", MARUN])
ax.imshow(cm, cmap=peta, vmin=0, vmax=6)
for i in range(2):
    for j in range(2):
        warna = "white" if cm[i, j] > 3 else "black"
        ax.text(j, i, f"{nama[i][j]}\n{cm[i, j]}",
                ha="center", va="center", fontsize=7,
                color=warna)
ax.set_xticks([0, 1], ["prediksi 1", "prediksi 0"])
ax.set_yticks([0, 1], ["aktual 1", "aktual 0"])
fig.tight_layout()
fig.savefig("gambar/g10-01-matriks.png")

fpr, tpr, amb = roc_curve(y, s,
                          drop_intermediate=False)
fig, ax = plt.subplots(figsize=(3.27, 3.30), dpi=200)
ax.fill_between(fpr, tpr, step=None, color=MARUN,
                alpha=.12)
ax.plot(fpr, tpr, marker="o", ms=3, color=MARUN,
        label="model (AUC = 0,80)")
ax.plot([0, 1], [0, 1], ls="--", color=ABU,
        label="tebakan acak (AUC = 0,50)")
i = list(amb).index(0.55)
ax.annotate("ambang 0,5", (fpr[i], tpr[i]),
            (fpr[i] + .12, tpr[i] - .12), fontsize=7,
            arrowprops=dict(arrowstyle="->", lw=.6))
ax.set_xlabel("FPR (1 − spesifisitas)")
ax.set_ylabel("TPR (recall)")
ax.legend(frameon=False, fontsize=7,
          loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g10-02-roc.png")
print("tersimpan: g10-01, g10-02")
