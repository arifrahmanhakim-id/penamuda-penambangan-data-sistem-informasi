"""Bab 2: histogram, boxplot, dan diagram pencar."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU = "#7B1E2B", "#9A9AA0"
df = pd.read_csv("data/kunjungan.csv")
x, y = df["durasi"], df["belanja"]

fig, (a, b) = plt.subplots(2, 1, figsize=(3.27, 3.57),
                           dpi=200)
a.hist(x, bins=[5, 10, 15, 20, 25, 30, 35, 40, 45],
       color=ABU, edgecolor="white")
a.axvline(x.mean(), color=MARUN, label="rata-rata")
a.axvline(x.median(), color=MARUN, ls="--",
          label="median")
a.set_xlabel("Durasi kunjungan (menit)")
a.set_ylabel("Frekuensi")
a.legend(frameon=False, fontsize=7)
b.boxplot(x, orientation="horizontal", widths=0.5,
          medianprops={"color": MARUN},
          flierprops={"markerfacecolor": MARUN})
b.set_xlabel("Durasi kunjungan (menit)")
b.set_yticks([])
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g2-02-sebaran.png")

fig, ax = plt.subplots(figsize=(3.27, 2.20), dpi=200)
ax.scatter(x, y, color=MARUN)
for i, t in enumerate(df["id"]):
    ax.annotate(t, (x[i], y[i]), fontsize=7,
                xytext=(4, -3),
                textcoords="offset points")
ax.set_xlabel("Durasi kunjungan (menit)")
ax.set_ylabel("Belanja (ribu Rp)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g2-03-pencar.png")
print("tersimpan: g2-02, g2-03")
