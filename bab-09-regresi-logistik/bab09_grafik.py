"""Bab 9: fungsi sigmoid dan kurva model."""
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
z = np.linspace(-6, 6, 200)
fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
ax.plot(z, 1 / (1 + np.exp(-z)), color=MARUN)
ax.axhline(0.5, color=ABU, ls="--", lw=.8)
ax.axvline(0, color=ABU, ls="--", lw=.8)
ax.set_xlabel("z = b0 + b1 x")
ax.set_ylabel("σ(z)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g9-01-sigmoid.png")

df = pd.read_csv("data/promo.csv")
b0, b1 = -5.7703, 1.2823
t = np.linspace(0, 9, 200)
fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
ax.plot(t, 1 / (1 + np.exp(-(b0 + b1 * t))),
        color=MARUN, label="P(beli = 1)")
ax.scatter(df["email_dibuka"], df["beli"], s=20,
           color=GELAP, zorder=3, label="data")
ax.axvline(-b0 / b1, color=ABU, ls="--", lw=.8)
ax.text(-b0 / b1 + .1, .45, "x = 4,5", fontsize=7)
ax.set_xlabel("Email promosi yang dibuka")
ax.set_ylabel("Peluang membeli")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g9-03-kurva.png")
print("tersimpan: g9-01, g9-03")
