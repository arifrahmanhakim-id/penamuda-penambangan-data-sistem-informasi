"""Bab 6: regresi linear dan gradient descent."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score)

df = pd.read_csv("data/iklan.csv")
x, y = df["iklan"], df["penjualan"]

sxy = ((x - x.mean()) * (y - y.mean())).sum()
sxx = ((x - x.mean())**2).sum()
b1 = sxy / sxx
b0 = y.mean() - b1 * x.mean()
yh = b0 + b1 * x
print(f"b0 = {b0:.4f}, b1 = {b1:.4f}")
print(f"R2   = {r2_score(y, yh):.4f}")
print(f"MAE  = {mean_absolute_error(y, yh):.4f}")
rmse = mean_squared_error(y, yh) ** 0.5
print(f"RMSE = {rmse:.4f}")

X = np.c_[np.ones(len(df)), df[["iklan", "diskon"]]]
b = np.linalg.solve(X.T @ X, X.T @ y)
print("\nX^T X =\n", X.T @ X)
print("X^T y =", X.T @ y)
print("b (manual)  =", b.round(4))
m = LinearRegression().fit(df[["iklan", "diskon"]], y)
print("b (sklearn) =", round(m.intercept_, 4),
      m.coef_.round(4))

w0, w1, a, n = 0.0, 0.0, 0.01, len(x)
print("\nGradient descent (alpha = 0.01)")
for i in range(1, 4):
    e = (w0 + w1 * x) - y
    g0, g1 = 2 / n * e.sum(), 2 / n * (e * x).sum()
    w0, w1 = w0 - a * g0, w1 - a * g1
    mse = ((w0 + w1 * x - y)**2).mean()
    print(f"iter {i}: w0={w0:.4f} w1={w1:.4f} "
          f"MSE={mse:.4f}")
