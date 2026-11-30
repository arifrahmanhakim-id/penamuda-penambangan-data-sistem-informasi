"""Bab 4: tiga aturan pencilan pada data durasi."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
x = pd.read_csv("data/kunjungan.csv")["durasi"]
q1, q3 = x.quantile([0.25, 0.75])
pagar = q3 + 1.5 * (q3 - q1)
z3 = x.mean() + 3 * x.std()
mad = (x - x.median()).abs().median()
m35 = x.median() + 3.5 * mad / 0.6745

fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
warna = [MARUN if v > pagar else ABU for v in x]
tinggi = x.groupby(x).cumcount() * 0.012  # kembar
ax.scatter(x, tinggi, s=40, color=warna, zorder=3)
garis = [(z3, ":", "z = 3", .05),
         (pagar, "--", "IQR", .05),
         (m35, "-", "MAD 3,5", .025)]
for v, gaya, teks, y in garis:
    ax.axvline(v, color=GELAP, ls=gaya, lw=1)
    ax.text(v + 0.4, y, f"{teks}\n{v:.2f}".replace(
        ".", ","), fontsize=7)
ax.set_yticks([])
ax.set_ylim(-0.02, 0.07)
ax.set_xlabel("Durasi kunjungan (menit)")
ax.spines[["top", "right", "left"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g4-02-pencilan.png")
print("tersimpan: g4-02-pencilan.png")
