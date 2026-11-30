"""Bab 5: studi kasus, berapa banyak pohon?"""
from math import comb

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def voting(p, m):
    """Peluang mayoritas benar, m model bebas."""
    return sum(comb(m, j) * p**j * (1 - p)**(m - j)
               for j in range(m // 2 + 1, m + 1))


X, y = make_classification(n_samples=600,
                           n_features=8,
                           n_informative=4,
                           random_state=0)
Xl, Xu, yl, yu = train_test_split(
    X, y, test_size=0.5, random_state=0)
rf = RandomForestClassifier(n_estimators=25,
                            random_state=0)
rf.fit(Xl, yl)
pohon = rf.estimators_
p = np.mean([t.score(Xu, yu) for t in pohon])
print(f"akurasi rata-rata satu pohon: {p:.4f}")
print(" m   teori-bebas   hutan-nyata")
for m in [1, 3, 5, 11, 25]:
    suara = np.mean([t.predict(Xu)
                     for t in pohon[:m]], axis=0)
    nyata = ((suara > 0.5) == yu).mean()
    print(f"{m:2d}   {voting(p, m):.4f}"
          f"        {nyata:.4f}")
