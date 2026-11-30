"""Bab 7: data transaksi dan titik sintetis SMOTE."""
import io
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

with redirect_stdout(io.StringIO()):
    import bab07_smote as b   # hasil SMOTE yang sama

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

df = pd.read_csv("data/transaksi.csv")
fig, ax = plt.subplots(figsize=(3.27, 2.6), dpi=200)
for kelas, warna, mk in [("normal", ABU, "s"),
                         ("curang", MARUN, "o")]:
    p = df[df["kelas"] == kelas]
    ax.scatter(p["nominal"], p["frekuensi"], s=30,
               color=warna, marker=mk, label=kelas)
    dy = .12 if kelas == "normal" else -.45
    for _, r in p.iterrows():
        ax.text(r["nominal"] + .15, r["frekuensi"] + dy,
                r["id"], fontsize=6.5)
M = b.M
from sklearn.neighbors import NearestNeighbors
_, idx = NearestNeighbors(n_neighbors=3).fit(M).kneighbors(M)
for i in range(len(M)):              # garis ke 2 tetangga
    for j in idx[i, 1:]:
        ax.plot(*zip(M[i], M[j]), color=MARUN, lw=.5,
                ls=":")
ax.scatter(b.S[:, 0], b.S[:, 1], s=22, marker="^",
           facecolor="white", edgecolor=MARUN,
           label="sintetis SMOTE")
ax.set_xlim(0, 10.8)
ax.set_ylim(0, 8)
ax.set_xlabel("nominal (ratus ribu rupiah)")
ax.set_ylabel("frekuensi per jam")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g7-01-smote.png")
print("tersimpan: g7-01")
