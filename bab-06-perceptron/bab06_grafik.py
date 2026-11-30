"""Bab 6: garis pemisah AND, XOR, dan data churn."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"

fig, axs = plt.subplots(1, 2, figsize=(3.27, 1.75),
                        dpi=200)
titik = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for ax, lab, judul in [(axs[0], [0, 0, 0, 1], "AND"),
                       (axs[1], [0, 1, 1, 0], "XOR")]:
    for (a, b), l in zip(titik, lab):
        ax.scatter(a, b, s=40, marker="o" if l else "s",
                   color=MARUN if l else ABU)
    ax.set_title(judul, fontsize=7.5)
    ax.set_xlim(-.4, 1.4)
    ax.set_ylim(-.4, 1.4)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_aspect("equal")
    ax.set_xlabel("email")
    ax.spines[["top", "right"]].set_visible(False)
t = np.linspace(-.4, 1.4, 10)
axs[0].plot(t, (4 - 3 * t) / 2, color=GELAP, lw=1)
axs[0].set_ylabel("kupon")
axs[1].text(.5, .5, "?", ha="center", va="center",
            fontsize=14, color=GELAP)
fig.tight_layout()
fig.savefig("gambar/g6-01-and-xor.png")

df = pd.read_csv("data/tetangga.csv")
fig, ax = plt.subplots(figsize=(3.27, 2.4), dpi=200)
for kelas, warna, mk in [("ya", MARUN, "o"),
                         ("tidak", ABU, "s")]:
    p = df[df["churn"] == kelas]
    ax.scatter(p["kunjungan"], p["keranjang"], s=28,
               color=warna, marker=mk,
               label=f"churn = {kelas}")
    for _, r in p.iterrows():
        ax.text(r["kunjungan"] + .12,
                r["keranjang"] + .12, r["id"], fontsize=7)
ax.scatter([4], [3], marker="*", s=110, color=GELAP,
           label="pelanggan baru")
t = np.linspace(0, 8, 10)
ax.plot(t, 16 - 4 * t, color=GELAP, lw=1)
ax.text(4.3, 0.2, "16 - 4k - c = 0", fontsize=7)
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.set_xlabel("kunjungan (k)")
ax.set_ylabel("keranjang (c)")
ax.legend(frameon=False, fontsize=7, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g6-02-kasus-garis.png")
print("tersimpan: g6-01, g6-02")
