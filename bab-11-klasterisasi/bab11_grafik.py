"""Bab 11: iterasi K-Means, siku, dan dendrogram."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import (dendrogram,
                                     linkage)
from sklearn.cluster import KMeans

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
df = pd.read_csv("data/segmen.csv")
X = df[["frekuensi", "nilai"]].to_numpy(float)

fig, axs = plt.subplots(1, 3, figsize=(3.27, 2.21),
                        dpi=220, sharey=True)
c = X[[0, 2]].copy()
judul3 = ["centroid awal", "iterasi 1", "iterasi 2"]
for ax, judul in zip(axs, judul3):
    lab = ((X[:, None] - c) ** 2).sum(2).argmin(1)
    for k, w in [(0, MARUN), (1, ABU)]:
        ax.scatter(*X[lab == k].T, color=w, s=22)
        ax.scatter(*c[k], marker="X", s=70, color=w,
                   edgecolor=GELAP)
    for i, r in df.iterrows():
        ax.text(r["frekuensi"] + .1, r["nilai"] - .8,
                r["id"], fontsize=7)
    ax.set_title(judul, fontsize=7.5)
    ax.set_xlim(0, 9)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(0, 8)
    ax.set_xlabel("frekuensi", fontsize=7)
    ax.tick_params(labelsize=8)
    c = np.array([X[lab == k].mean(0)
                  for k in range(2)])
axs[0].set_ylabel("nilai", fontsize=7)
fig.tight_layout()
fig.savefig("gambar/g11-02-iterasi.png")

sse = [KMeans(k, n_init=10, random_state=0).fit(X)
       .inertia_ for k in range(1, 6)]
fig, ax = plt.subplots(figsize=(3.27, 2.00), dpi=200)
ax.plot(range(1, 6), sse, marker="o", color=MARUN)
ax.annotate("siku", (2, sse[1]), (2.6, 35),
            fontsize=7,
            arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("Banyak gugus k")
ax.set_ylabel("SSE")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g11-03-siku.png")

fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.95),
                        dpi=220)
for ax, m in zip(axs, ["single", "complete"]):
    dendrogram(linkage(X, m), labels=list(df["id"]),
               ax=ax, color_threshold=0,
               above_threshold_color=MARUN)
    ax.set_title(f"linkage {m}", fontsize=7.5)
    ax.set_ylabel("jarak", fontsize=7)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g11-04-dendrogram.png")
print("tersimpan: g11-02, g11-03, g11-04")
