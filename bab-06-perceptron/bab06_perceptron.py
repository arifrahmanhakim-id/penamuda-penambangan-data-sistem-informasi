"""Bab 6: aturan belajar perceptron (data AND)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron

df = pd.read_csv("data/promo.csv")
X = df[["email", "kupon"]].to_numpy(float)
y = np.where(df["beli"] == "ya", 1, -1)

w, b = np.zeros(2), 0.0
for ep in range(1, 20):
    ubah = 0
    for xi, yi in zip(X, y):
        if yi * (w @ xi + b) <= 0:   # salah/batas
            w, b = w + yi * xi, b + yi
            ubah += 1
    print(f"epoch {ep}: w={w} b={b:4.1f} ubah={ubah}")
    if ubah == 0:
        break

p = Perceptron(eta0=1, alpha=0, shuffle=False,
               tol=None, max_iter=ep).fit(X, y)
print("sklearn  : w =", p.coef_[0],
      "b =", p.intercept_[0])

xor = np.array([-1, 1, 1, -1])
for n in [10, 100, 1000]:
    q = Perceptron(eta0=1, alpha=0, shuffle=False,
                   tol=None, max_iter=n).fit(X, xor)
    print(f"XOR, {n:4d} epoch: akurasi "
          f"{q.score(X, xor):.2f}")
