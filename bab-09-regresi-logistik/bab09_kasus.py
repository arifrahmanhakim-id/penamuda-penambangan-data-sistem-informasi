"""Bab 9: studi kasus mini pelanggan kembali."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

df = pd.read_csv("data/kembali.csv")
x = df["hari_absen"].to_numpy(float)
y = df["kembali"].to_numpy()

X = np.c_[np.ones(len(x)), x]
p0 = np.full(len(y), 0.5)          # w0 = w1 = 0
g = X.T @ (p0 - y) / len(y)
w = np.zeros(2) - 0.1 * g
print(f"Iterasi 1: g={g.round(4)} w={w.round(4)}")

m = LogisticRegression(C=np.inf, tol=1e-10,
                       max_iter=10_000)
m.fit(df[["hari_absen"]], y)
b0, b1 = m.intercept_[0], m.coef_[0, 0]
print(f"b0={b0:.4f} b1={b1:.4f}")
print(f"odds ratio e^b1 = {np.exp(b1):.4f}")
print(f"batas keputusan x = {-b0 / b1:.4f}")

df["p"] = m.predict_proba(df[["hari_absen"]])[:, 1]
df["rugi"] = -np.log(np.where(y == 1, df["p"],
                              1 - df["p"]))
print(df.round(4).to_string(index=False))
print(f"log-loss = {log_loss(y, df['p']):.4f}")
baru = pd.DataFrame({"hari_absen": [4, 10]})
print("P(kembali | 4, 10):",
      m.predict_proba(baru)[:, 1].round(4))
