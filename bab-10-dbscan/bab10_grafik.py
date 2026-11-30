"""Bab 10: titik inti/tepi/derau dan peta studi kasus."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from sklearn.cluster import DBSCAN

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

df = pd.read_csv("data/lokasi.csv")
X = df[["x", "y"]].to_numpy(float)
m = DBSCAN(eps=1.5, min_samples=4).fit(X)
inti = np.zeros(len(X), bool)
inti[m.core_sample_indices_] = True
fig, ax = plt.subplots(figsize=(3.27, 2.9), dpi=200)
for i, (x, y) in enumerate(X):
    if inti[i]:
        ax.add_patch(Circle((x, y), 1.5, color=MARUN, alpha=.06))
for kond, warna, mk, lab in [
        (inti, MARUN, "o", "inti"),
        (~inti & (m.labels_ >= 0), MARUN, "o", "tepi"),
        (m.labels_ < 0, ABU, "x", "derau")]:
    if mk == "x":
        ax.scatter(X[kond, 0], X[kond, 1], s=34,
                   marker=mk, color=warna, label=lab)
        continue
    face = warna if lab == "inti" else "white"
    ax.scatter(X[kond, 0], X[kond, 1], s=34, marker=mk,
               facecolor=face, edgecolor=warna, label=lab)
for (x, y), n in zip(X, df["id"]):
    ax.text(x + .15, y + .18, n, fontsize=6.5)
ax.set_aspect("equal")
ax.set_xlim(0, 10)
ax.set_ylim(0, 9)
ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")
ax.legend(frameon=False, loc="center right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g10-01-inti.png")

p = pd.read_csv("data/pesanan.csv")
P = p[["x_km", "y_km"]].to_numpy()
lab = DBSCAN(eps=1.0, min_samples=5).fit(P).labels_
fig, ax = plt.subplots(figsize=(3.27, 3.2), dpi=200)
gaya = {0: ("o", MARUN), 1: ("s", GELAP), 2: ("^", "#B5566A")}
for k, (mk, w) in gaya.items():
    q = P[lab == k]
    ax.scatter(q[:, 0], q[:, 1], s=14, marker=mk, color=w,
               label=f"klaster {k}")
    c = q.mean(axis=0)
    ax.scatter(*c, s=150, marker="*", color="white",
               edgecolor=GELAP, lw=.8, zorder=3)
q = P[lab < 0]
ax.scatter(q[:, 0], q[:, 1], s=20, marker="x", color=ABU,
           label="derau")
ax.set_aspect("equal")
ax.set_xlim(0, 11)
ax.set_ylim(0, 11)
ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")
ax.legend(frameon=False, loc="upper center", ncol=4,
          bbox_to_anchor=(.5, -.22), handletextpad=.1,
          columnspacing=.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g10-05-peta.png")
print("tersimpan: g10-01, g10-05")
