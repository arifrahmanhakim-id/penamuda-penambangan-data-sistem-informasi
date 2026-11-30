"""Bab 7: studi kasus deteksi transaksi curang."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=2000, n_features=6, n_informative=3,
    weights=[0.97], flip_y=0.01, class_sep=0.8,
    random_state=1)                # 1 = curang
Xl, Xu, yl, yu = train_test_split(
    X, y, test_size=0.5, stratify=y, random_state=0)
print(f"curang latih: {yl.sum()} dari {len(yl)}")
print(f"curang uji  : {yu.sum()} dari {len(yu)}")

M = Xl[yl == 1]
n = (yl == 0).sum() - len(M)       # kekurangan
rng = np.random.default_rng(0)
dup = M[rng.integers(len(M), size=n)]
_, idx = NearestNeighbors(n_neighbors=6).fit(M) \
    .kneighbors(M)
i = rng.integers(len(M), size=n)
j = idx[i, rng.integers(1, 6, size=n)]
lam = rng.random((n, 1))
sin = M[i] + lam * (M[j] - M[i])   # SMOTE


def latih(Xa, ya, bobot=None):
    m = DecisionTreeClassifier(max_depth=5,
                               class_weight=bobot,
                               random_state=0)
    p = m.fit(Xa, ya).predict(Xu)
    tp = ((p == 1) & (yu == 1)).sum()
    fp = ((p == 1) & (yu == 0)).sum()
    return (p == yu).mean(), tp, fp


y2 = np.r_[yl, np.ones(n)]
X_dup = np.vstack([Xl, dup])
X_sin = np.vstack([Xl, sin])
cara = {
    "asli": latih(Xl, yl),
    "bobot kelas": latih(Xl, yl, "balanced"),
    "oversampling": latih(X_dup, y2),
    "SMOTE": latih(X_sin, y2),
}
print("\ncara          akurasi  tangkap  alarm")
for k, (a, tp, fp) in cara.items():
    print(f"{k:12s}  {a:.4f}   {tp:2d}/{yu.sum()}"
          f"    {fp:3d}")
