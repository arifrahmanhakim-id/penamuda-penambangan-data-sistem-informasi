"""Bab 8: peta kemiripan kosinus tiket uji vs latih."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

plt.rcParams.update({"font.size": 7.5,
                     "xtick.labelsize": 7,
                     "ytick.labelsize": 7})
df = pd.read_csv("data/keluhan.csv")
latih, uji = df[df["peran"] == "latih"], df[df["peran"] == "uji"]
HENTI = ["saya", "tidak", "bisa", "belum", "sudah",
         "tetapi", "ke", "saat", "untuk"]
v = TfidfVectorizer(stop_words=HENTI)
X = v.fit_transform(latih["teks"])
S = cosine_similarity(v.transform(uji["teks"]), X)
peta = LinearSegmentedColormap.from_list(
    "marun", ["#FFFFFF", "#C98C95", "#7B1E2B"])
fig, ax = plt.subplots(figsize=(3.27, 2.4), dpi=200)
im = ax.imshow(S, cmap=peta, vmin=0, vmax=1)
ax.set_xticks(range(len(latih)), latih["id"], rotation=90)
ax.set_yticks(range(len(uji)), uji["id"])
for i, j in enumerate(S.argmax(axis=1)):
    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                               ec="#2F2F33", lw=1))
for x in (3.5, 7.5):
    ax.axvline(x, color="#9A9AA0", lw=.6)
ax.set_xlabel("tiket latih (K1-K4 kirim, K5-K8 bayar, K9-K12 akun)")
fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
fig.tight_layout()
fig.savefig("gambar/g8-03-peta.png")
print("tersimpan: g8-03")
