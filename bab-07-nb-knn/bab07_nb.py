"""Bab 7: Naive Bayes kategorik dan Gaussian."""
import pandas as pd
from sklearn.naive_bayes import (CategoricalNB,
                                 GaussianNB)
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("data/pelanggan14.csv")
F = ["kanal", "harga", "kirim", "member"]
enc = OrdinalEncoder()
X, y = enc.fit_transform(df[F]), df["beli_lagi"]

x1 = ["web", "murah", "lambat", "tidak"]
x2 = ["aplikasi", "mahal", "lambat", "tidak"]
uji = [(1e-10, x1), (1e-10, x2), (1.0, x2)]
for alpha, baris in uji:
    nb = CategoricalNB(alpha=alpha, force_alpha=True)
    nb.fit(X, y)
    xq = pd.DataFrame([baris], columns=F)
    xq = enc.transform(xq)
    p = nb.predict_proba(xq)[0]
    print(f"alpha={alpha:g} {baris}")
    print(f"  P(tidak)={p[0]:.4f}  P(ya)={p[1]:.4f}")

d = pd.read_csv("data/durasi.csv")
g = GaussianNB().fit(d[["durasi"]], d["kelas"])
print("\nGaussian NB, kelas:", g.classes_)
print("rata-rata:", g.theta_.ravel().round(4))
print("varians  :", g.var_.ravel().round(4))
xq = pd.DataFrame({"durasi": [15]})
print("P(kelas | 15):", g.predict_proba(xq).round(4))
