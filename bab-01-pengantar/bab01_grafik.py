"""Bab 1: grafik total belanja per pelanggan."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU = "#7B1E2B", "#9A9AA0"

df = pd.read_csv("data/pelanggan.csv")
warna = [MARUN if c == "ya" else ABU
         for c in df["churn"]]

fig, ax = plt.subplots(figsize=(3.27, 1.95), dpi=200)
ax.bar(df["id"], df["belanja"], color=warna)
for i, v in enumerate(df["belanja"]):
    ax.text(i, v + 30, str(v), ha="center",
            fontsize=7)
ax.set_xlabel("Pelanggan")
ax.set_ylabel("Total belanja (ribu Rp)")
ax.spines[["top", "right"]].set_visible(False)
ax.bar(0, 0, color=MARUN, label="churn = ya")
ax.bar(0, 0, color=ABU, label="churn = tidak")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("gambar/g1-04-belanja.png")
print("tersimpan: gambar/g1-04-belanja.png")
