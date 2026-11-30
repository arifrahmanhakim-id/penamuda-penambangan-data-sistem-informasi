"""Bab 6: garis regresi, residu, dan kurva MSE."""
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
df = pd.read_csv("data/iklan.csv")
x, y = df["iklan"], df["penjualan"]
b1 = (((x - x.mean()) * (y - y.mean())).sum()
      / ((x - x.mean())**2).sum())
b0 = y.mean() - b1 * x.mean()

fig, ax = plt.subplots(figsize=(3.27, 2.20), dpi=200)
xs = np.linspace(1, 13, 50)
ax.plot(xs, b0 + b1 * xs, color=MARUN,
        label=f"y = {b0:.0f} + {b1:.4f}x".replace(
            ".", ","))
ax.vlines(x, y, b0 + b1 * x, color=ABU, ls=":")
ax.scatter(x, y, color=GELAP, zorder=3, s=20)
ax.set_xlabel("Biaya iklan (juta Rp)")
ax.set_ylabel("Penjualan (juta Rp)")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g6-02-regresi.png")

w0, w1, n, mse = 0.0, 0.0, len(x), []
for _ in range(30):
    e = (w0 + w1 * x) - y
    mse.append((e**2).mean())
    w0 -= 0.01 * 2 / n * e.sum()
    w1 -= 0.01 * 2 / n * (e * x).sum()
fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
ax.plot(range(30), mse, marker="o", ms=3, color=MARUN)
ax.axhline(((y - b0 - b1 * x)**2).mean(), color=ABU,
           ls="--", label="MSE kuadrat terkecil")
ax.set_yscale("log")
ax.set_xlabel("Iterasi")
ax.set_ylabel("MSE (skala log)")
ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g6-04-mse.png")
print("tersimpan: g6-02, g6-04")
