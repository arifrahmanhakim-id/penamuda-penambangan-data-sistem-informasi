"""Bab 7: kurva Gaussian NB dan tetangga KNN."""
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

d = pd.read_csv("data/durasi.csv")
t = np.linspace(0, 40, 400)
fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
for kelas, warna in [("ya", MARUN), ("tidak", ABU)]:
    v = d.loc[d["kelas"] == kelas, "durasi"]
    m, s2 = v.mean(), v.var(ddof=0)
    f = np.exp(-(t - m)**2 / (2 * s2))
    f /= np.sqrt(2 * np.pi * s2)
    ax.plot(t, f, color=warna, label=f"kelas {kelas}")
    ax.scatter(v, [0] * len(v), color=warna, s=14)
ax.axvline(15, color=GELAP, ls="--", lw=1)
ax.text(15.5, 0.2, "x = 15", fontsize=7)
ax.set_xlabel("Durasi kunjungan (menit)")
ax.set_ylabel("f(x | kelas)")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g7-02-gauss.png")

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
fig.savefig("gambar/g7-03-knn.png")
print("tersimpan: g7-02, g7-03")
