"""Bab 9: regresi logistik manual dan scikit-learn."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

df = pd.read_csv("data/promo.csv")
x = df["email_dibuka"].to_numpy(float)
y = df["beli"].to_numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


X = np.c_[np.ones(len(x)), x]
w, alpha = np.zeros(2), 0.1
print("Gradient descent (alpha = 0.1)")
for i in range(1, 4):
    p = sigmoid(X @ w)
    g = X.T @ (p - y) / len(y)
    w = w - alpha * g
    rugi = log_loss(y, sigmoid(X @ w))
    print(f"iter {i}: g={g.round(4)} "
          f"w={w.round(4)} loss={rugi:.4f}")

m = LogisticRegression(C=np.inf, tol=1e-10,
                       max_iter=10_000)
m.fit(df[["email_dibuka"]], y)
b0, b1 = m.intercept_[0], m.coef_[0, 0]
print(f"\nscikit-learn: b0={b0:.4f} b1={b1:.4f}")
print(f"odds ratio e^b1 = {np.exp(b1):.4f}")
print(f"batas keputusan x = {-b0 / b1:.4f}")

df["p"] = sigmoid(b0 + b1 * x).round(4)
df["prediksi"] = (df["p"] >= 0.5).astype(int)
print(df.to_string(index=False))
print(f"log-loss = {log_loss(y, df['p']):.4f}")
