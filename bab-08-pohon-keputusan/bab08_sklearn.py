"""Bab 8: pohon keputusan dengan scikit-learn."""
import pandas as pd
from sklearn.tree import (DecisionTreeClassifier,
                          export_text)

df = pd.read_csv("data/pelanggan14.csv")
F = ["kanal", "harga", "kirim", "member"]
X = pd.get_dummies(df[F], dtype=int)
y = df["beli_lagi"]

pohon = DecisionTreeClassifier(criterion="entropy",
                               random_state=0)
pohon.fit(X, y)
nama = list(X.columns)
print(export_text(pohon, feature_names=nama))

baru = pd.DataFrame([["medsos", "mahal", "cepat",
                      "tidak"]], columns=F)
xb = pd.get_dummies(baru, dtype=int)
xb = xb.reindex(columns=X.columns, fill_value=0)
print("Pelanggan baru:", baru.iloc[0].tolist())
print("Prediksi      :", pohon.predict(xb)[0])
print("Akurasi latih :", pohon.score(X, y))
