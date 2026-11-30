"""Bab 12: PageRank vs banyak tautan masuk."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bab12_pagerank import matriks_transisi, pagerank

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7,
                     "legend.fontsize": 7})
MARUN, ABU = "#7B1E2B", "#9A9AA0"
df = pd.read_csv("data/bantuan.csv")
hal, M = matriks_transisi(df)
pr, _ = pagerank(M)
s = pd.DataFrame({"pr": pr}, index=hal)
s["masuk"] = df["tujuan"].value_counts().reindex(
    hal, fill_value=0)
s = s.sort_values("pr")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.27, 2.9),
                             dpi=200, sharey=True)
warna = [MARUN if h in ("refund", "cara-pesan") else ABU
         for h in s.index]
a1.barh(s.index, s["pr"], color=warna)
a1.set_xlabel("PageRank")
a1.xaxis.set_major_formatter(
    lambda v, _: f"{v:.1f}".replace(".", ","))
a2.barh(s.index, s["masuk"], color=warna)
a2.set_xlabel("tautan masuk")
a2.set_xticks([0, 2, 4, 6])
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gambar/g12-04-banding.png")
print("tersimpan: g12-04")
