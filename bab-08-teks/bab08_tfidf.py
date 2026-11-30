"""Bab 8: TF-IDF dan kemiripan kosinus tiket."""
import pandas as pd
from sklearn.feature_extraction.text import (
    TfidfVectorizer)
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/tiket.csv")
v = TfidfVectorizer()            # idf halus, norma L2
X = v.fit_transform(df["teks"])
kata = v.get_feature_names_out()

print("IDF:")
print(pd.Series(v.idf_, index=kata).round(4)
      .to_string())
tabel = pd.DataFrame(X.toarray(), index=df["id"],
                     columns=kata).round(4)
print("\nTF-IDF ternormalisasi:")
print(tabel.T.to_string())

for kalimat in ["paket sampai rusak",
                "pembayaran belum masuk"]:
    q = v.transform([kalimat])
    s = cosine_similarity(q, X)[0].round(4)
    print(f"\n'{kalimat}':")
    print(dict(zip(df["id"], s.tolist())))
