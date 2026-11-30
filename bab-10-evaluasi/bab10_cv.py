"""Bab 10: validasi silang leave-one-out untuk KNN."""
import pandas as pd
from sklearn.model_selection import (LeaveOneOut,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/tetangga.csv")
X, y = df[["kunjungan", "keranjang"]], df["churn"]

for k in (3, 5):
    hasil = []
    for i in range(len(df)):
        latih = df.index != i
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X[latih], y[latih])
        tebak = m.predict(X.iloc[[i]])[0]
        hasil.append(tebak == y[i])
        if tebak != y[i]:
            print(f"k={k}: {df['id'][i]} salah "
                  f"(asli {y[i]}, tebak {tebak})")
    manual = sum(hasil) / len(hasil)
    knn = KNeighborsClassifier(n_neighbors=k)
    sk = cross_val_score(knn, X, y,
                         cv=LeaveOneOut()).mean()
    print(f"k={k}: LOOCV manual={manual:.4f} "
          f"sklearn={sk:.4f}")
