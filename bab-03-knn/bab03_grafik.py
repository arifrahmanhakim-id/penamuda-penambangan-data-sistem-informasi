"""Bab 3: tetangga KNN dan galat leave-one-out."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

df = pd.read_csv("data/tetangga.csv")
fig, ax = plt.subplots(figsize=(3.27, 3.48), dpi=200)
for kelas, warna, mk in [("ya", MARUN, "o"),
                         ("tidak", ABU, "s")]:
    p = df[df["churn"] == kelas]
    ax.scatter(p["kunjungan"], p["keranjang"], s=30,
               color=warna, marker=mk,
               label=f"churn = {kelas}")
    for _, r in p.iterrows():
        ax.text(r["kunjungan"] + .12, r["keranjang"]
                + .12, r["id"], fontsize=7)
ax.scatter([4], [3], marker="*", s=120, color=GELAP,
           label="pelanggan baru")
for r, gaya, k in [(1.5, "--", 3), (3.05, ":", 5)]:
    ax.add_patch(Circle((4, 3), r, fill=False,
                        ls=gaya, color=GELAP, lw=.8))
    ax.text(4 + r * .72, 3 - r * .72 - .3, f"k={k}",
            fontsize=7)
ax.set_aspect("equal")
ax.set_xlim(0, 8)
ax.set_ylim(-0.5, 8)
ax.set_xlabel("kunjungan")
ax.set_ylabel("keranjang")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-01-knn.png")

X = df[["kunjungan", "keranjang"]].to_numpy(float)
y = df["churn"].to_numpy()
ks, salah = [1, 3, 5, 7], []
for k in ks:
    n = 0
    for j in range(len(X)):
        m = np.arange(len(X)) != j
        d = np.sqrt(((X[m] - X[j])**2).sum(axis=1))
        tet = y[m][np.argsort(d, kind="stable")[:k]]
        n += (tet == "ya").sum() * 2 > k and y[j] != "ya" \
            or (tet == "ya").sum() * 2 < k and y[j] == "ya"
    salah.append(n)
fig, ax = plt.subplots(figsize=(3.27, 1.8), dpi=200)
ax.bar([str(k) for k in ks], salah,
       color=[ABU, MARUN, ABU, ABU])
for i, v in enumerate(salah):
    ax.text(i, v + .15, str(v), ha="center", fontsize=7)
ax.set_xlabel("k")
ax.set_ylabel("salah (dari 8)")
ax.set_ylim(0, 9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g3-02-loo.png")
print("tersimpan: g3-01, g3-02")
