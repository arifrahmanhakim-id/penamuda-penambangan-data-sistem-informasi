"""Bab 7: studi kasus mini pembatalan pesanan."""
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("data/batal.csv")
F = ["metode", "waktu", "akun"]
enc = OrdinalEncoder()
X, y = enc.fit_transform(df[F]), df["batal"]
for f in F:
    print(pd.crosstab(df[f], df["batal"]), "\n")

uji = [(1e-10, ["COD", "malam", "baru"]),
       (1e-10, ["transfer", "malam", "baru"]),
       (1.0, ["transfer", "malam", "baru"])]
for alpha, baris in uji:
    nb = CategoricalNB(alpha=alpha, force_alpha=True)
    nb.fit(X, y)
    xq = enc.transform(pd.DataFrame([baris],
                                    columns=F))
    p = nb.predict_proba(xq)[0]
    print(f"alpha={alpha:g} {baris}")
    print(f"  P(tidak)={p[0]:.4f}  P(ya)={p[1]:.4f}")
