"""Bab 8: studi kasus penerusan tiket keluhan."""
import pandas as pd
from sklearn.feature_extraction.text import (
    TfidfVectorizer)
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/keluhan.csv")
latih = df[df["peran"] == "latih"]
uji = df[df["peran"] == "uji"]
HENTI = ["saya", "tidak", "bisa", "belum", "sudah",
         "tetapi", "ke", "saat", "untuk"]

for nama, henti in [("tanpa kata henti", None),
                    ("buang kata henti", HENTI)]:
    v = TfidfVectorizer(stop_words=henti)
    X = v.fit_transform(latih["teks"])
    Q = v.transform(uji["teks"])
    S = cosine_similarity(Q, X)
    j = S.argmax(axis=1)        # tiket terdekat
    k_id = latih["id"].to_numpy()[j]
    tebak = latih["kategori"].to_numpy()[j]
    benar = tebak == uji["kategori"].to_numpy()
    print(f"\n{nama}: benar {benar.sum()} dari "
          f"{len(uji)}")
    s_max = S.max(axis=1)
    for u, k, s, t, b in zip(uji["id"], k_id, s_max,
                             tebak, benar):
        print(f"  {u} -> {k:3s} cos={s:.4f} "
              f"{t:10s} {'ok' if b else 'SALAH'}")
