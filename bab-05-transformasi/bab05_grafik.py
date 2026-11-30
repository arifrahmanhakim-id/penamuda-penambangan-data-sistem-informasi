"""Bab 5: efek normalisasi dan proyeksi PCA."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

b = pd.read_csv("data/pelanggan.csv")["belanja"]
rentang = b.max() - b.min()
skala = {"asli (ribu Rp)": b,
         "min-max": (b - b.min()) / rentang,
         "skor-z": (b - b.mean()) / b.std(ddof=0)}
fig, axs = plt.subplots(3, 1, figsize=(3.27, 2.89),
                        dpi=200)
for ax, (nama, v) in zip(axs, skala.items()):
    ax.scatter(v, [0] * len(v), color=MARUN, s=18)
    ax.set_yticks([])
    ax.set_title(nama, fontsize=7, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(
        False)
fig.tight_layout()
fig.savefig("gambar/g5-01-skala.png")

X = pd.read_csv("data/titik.csv",
                index_col="id")
m = X.mean().to_numpy()
nilai, vektor = np.linalg.eigh(np.cov(X.T))
v1 = vektor[:, 1]                    # PC1
fig, ax = plt.subplots(figsize=(3.27, 3.30), dpi=200)
t = np.array([-4.5, 4.5])
ax.plot(m[0] + t * v1[0], m[1] + t * v1[1],
        color=MARUN, label="PC1")
for nama, p in X.iterrows():
    s = (p.to_numpy() - m) @ v1
    q = m + s * v1
    ax.plot([p.iloc[0], q[0]], [p.iloc[1], q[1]],
            color=ABU, ls=":", lw=1)
    ax.scatter(*p, color=GELAP, s=18, zorder=3)
    ax.text(p.iloc[0] + .15, p.iloc[1] + .15, nama,
            fontsize=7)
ax.scatter(*m, marker="x", color=MARUN,
           label="rata-rata")
ax.set_aspect("equal")
ax.set_xlabel("kunjungan")
ax.set_ylabel("keranjang")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g5-03-pca.png")
print("tersimpan: g5-01, g5-03")
