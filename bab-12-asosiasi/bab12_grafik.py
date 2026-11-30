"""Bab 12: support itemset dan peta aturan."""
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import (
    apriori, association_rules)
from mlxtend.preprocessing import TransactionEncoder

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})

MARUN, ABU = "#7B1E2B", "#9A9AA0"
GESER = {"susu→roti": (-.01, -.07),
         "gula→susu": (-.02, -.07),
         "roti→susu": (.008, -.07)}
df = pd.read_csv("data/transaksi.csv")
T = [set(b.split(";")) for b in df["barang"]]
barang = sorted(set().union(*T))
data = []
for k in (1, 2):
    for c in combinations(barang, k):
        s = sum(set(c) <= t for t in T) / len(T)
        if s > 0:
            data.append((", ".join(c), s))
data.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(3.27, 2.86), dpi=200)
warna = [MARUN if s >= 0.5 else ABU for _, s in data]
ax.barh([d[0] for d in data], [d[1] for d in data],
        color=warna)
ax.axvline(0.5, color="black", ls="--", lw=.8)
ax.text(0.51, 0.3, "min support 0,5", fontsize=7)
ax.set_xlabel("Support")
ax.tick_params(labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g12-02-support.png")

te = TransactionEncoder()
X = pd.DataFrame(te.fit(T).transform(T),
                 columns=te.columns_)
sering = apriori(X, min_support=0.5,
                 use_colnames=True)
r = association_rules(sering, metric="confidence",
                      min_threshold=0.7)
fig, ax = plt.subplots(figsize=(3.27, 2.23), dpi=200)
for _, b in r.iterrows():
    nama = (",".join(b["antecedents"]) + "→"
            + ",".join(b["consequents"]))
    conf, lift = b["confidence"], b["lift"]
    w = MARUN if lift > 1 else ABU
    ax.scatter(conf, lift, color=w, s=30)
    dx, dy = GESER.get(nama, (.008, .02))
    ax.text(conf + dx, lift + dy, nama, fontsize=7)
ax.axhline(1, color="black", ls="--", lw=.8)
ax.text(0.9, 1.02, "lift = 1 (saling bebas)",
        fontsize=7)
ax.set_ylim(0.8, 1.72)
ax.set_xlim(0.69, 1.08)
ax.set_xlabel("Confidence")
ax.set_ylabel("Lift")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g12-03-aturan.png")
print("tersimpan: g12-02, g12-03")
