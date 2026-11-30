"""Bab 5: AdaBoost dengan stump, tiga putaran."""
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/langganan.csv")
x = df[["bulan"]].to_numpy(float)
y = np.where(df["aktif"] == "ya", 1, -1)

w = np.full(len(y), 1 / len(y))
F = np.zeros(len(y))
for t in range(1, 4):
    s = DecisionTreeClassifier(max_depth=1)
    h = s.fit(x, y, sample_weight=w).predict(x)
    salah = h != y
    eps = w[salah].sum()
    a = np.log((1 - eps) / eps)
    F += a * h
    w = w * np.exp(a * salah)
    w = w / w.sum()
    print(f"putaran {t}: ambang "
          f"{s.tree_.threshold[0]:.1f} eps={eps:.4f} "
          f"alpha={a:.4f}")
    print(f"  salah {list(df['id'][salah])}")
    g = [0, 3, 7]  # wakil tiap kelompok
    print("  bobot", w[g].round(4))
    print("  F    ", F[g].round(4))
benar = (np.sign(F) == y).mean()
print(f"akurasi gabungan: {benar:.1f}")

m = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=3).fit(x, y)
alpha = m.estimator_weights_.round(4)
print("sklearn alpha :", alpha)
benar = (m.predict(x) == y).mean()
print(f"sklearn benar : {benar:.1f}")
