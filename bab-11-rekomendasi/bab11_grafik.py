"""Bab 11: peta kemiripan antarproduk (ulasan.csv)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from bab11_cf import kemiripan_item

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
R = pd.read_csv("data/ulasan.csv", index_col=0)
S = kemiripan_item(R)
peta = LinearSegmentedColormap.from_list(
    "marun", ["#FFFFFF", "#C98C95", "#7B1E2B"])
fig, ax = plt.subplots(figsize=(3.27, 2.8), dpi=200)
M = S.to_numpy().copy()
np.fill_diagonal(M, np.nan)
im = ax.imshow(M, cmap=peta, vmin=0.2, vmax=0.75)
n = len(S)
ax.set_xticks(range(n), S.columns, rotation=60, ha="right")
ax.set_yticks(range(n), S.index)
for a in range(n):
    for b in range(n):
        if a != b:
            v = M[a, b]
            ax.text(b, a, f"{v:.2f}".replace(".", ","),
                    ha="center", va="center", fontsize=5.6,
                    color="white" if v > .55 else "#2F2F33")
for x in (3.5,):
    ax.axvline(x, color="#9A9AA0", lw=.6)
    ax.axhline(x, color="#9A9AA0", lw=.6)
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02)
cb.ax.yaxis.set_major_formatter(
    lambda v, _: f"{v:.1f}".replace(".", ","))
fig.tight_layout()
fig.savefig("gambar/g11-04-kemiripan.png")
print("tersimpan: g11-04")
