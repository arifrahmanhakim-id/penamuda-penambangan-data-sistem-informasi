"""Bab 3: lingkaran satuan dan peta jarak."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial.distance import cdist

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

t = np.linspace(0, 2 * np.pi, 400)
fig, ax = plt.subplots(figsize=(3.06, 3.06), dpi=200)
ax.plot(np.cos(t), np.sin(t), color=MARUN,
        label="Euclidean")
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0],
        color=GELAP, ls="--", label="Manhattan")
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1],
        color=ABU, ls=":", lw=2, label="Chebyshev")
ax.scatter([0], [0], color="black", s=12)
ax.set_aspect("equal")
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.4, 1.6)
ax.legend(frameon=False, fontsize=7, ncol=3,
          loc="upper center")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-02-lingkaran.png")

df = pd.read_csv("data/titik.csv", index_col="id")
D = cdist(df.to_numpy(), df.to_numpy())
cm = LinearSegmentedColormap.from_list(
    "marun", ["#FFFFFF", MARUN])
fig, ax = plt.subplots(figsize=(3.06, 2.72), dpi=200)
im = ax.imshow(D, cmap=cm)
ax.set_xticks(range(5), df.index)
ax.set_yticks(range(5), df.index)
for i in range(5):
    for j in range(5):
        warna = "white" if D[i, j] > 4 else "black"
        ax.text(j, i, f"{D[i, j]:.2f}", ha="center",
                va="center", fontsize=7, color=warna)
fig.colorbar(im, fraction=0.046)
fig.tight_layout()
fig.savefig("gambar/g3-03-matriks.png")
print("tersimpan: g3-02, g3-03")
