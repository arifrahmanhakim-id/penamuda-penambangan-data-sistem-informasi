"""Bab 9: penjualan aktual, SES, dan Holt."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bab09_ramal import holt, ses

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU, GELAP = "#7B1E2B", "#9A9AA0", "#2F2F33"
y = pd.read_csv("data/penjualan.csv")["terjual"].to_numpy(float)
t = range(1, len(y) + 2)
fig, ax = plt.subplots(figsize=(3.27, 2.2), dpi=200)
ax.plot(range(1, len(y) + 1), y, "o-", color=GELAP, ms=3.5,
        lw=1, label="aktual")
ax.plot(t, ses(y, 0.3), "s--", color=ABU, ms=3, lw=1,
        label="SES α = 0,3")
ax.plot(t, holt(y, 0.5, 0.3), "^-", color=MARUN, ms=3,
        lw=1, label="Holt α = 0,5; β = 0,3")
ax.axvline(10.5, color=ABU, lw=.6, ls=":")
ax.text(10.6, 41, "ramalan", fontsize=6.5, color=ABU)
ax.set_xticks(list(t))
ax.set_xlabel("minggu")
ax.set_ylabel("unit terjual")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g9-01-ramalan.png")
print("tersimpan: g9-01")
