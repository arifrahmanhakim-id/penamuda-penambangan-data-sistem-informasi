"""Bab 6: studi kasus perceptron data churn."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/tetangga.csv")
X = df[["kunjungan", "keranjang"]].to_numpy(float)
y = np.where(df["churn"] == "ya", 1, -1)

w, b = np.zeros(2), 0.0
for ep in range(1, 50):
    ubah = 0
    for xi, yi in zip(X, y):
        if yi * (w @ xi + b) <= 0:
            w, b = w + yi * xi, b + yi
            ubah += 1
    print(f"epoch {ep:2d}: w={w} b={b:5.1f}"
          f" ubah={ubah}")
    if ubah == 0:
        break

z = X @ w + b
df["z"] = z
df["tebak"] = np.where(z > 0, "ya", "tidak")
print(df[["id", "churn", "z", "tebak"]]
      .to_string(index=False))
q = np.array([4, 3.0])
print("pelanggan baru (4, 3): z =", q @ w + b)
