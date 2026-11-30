"""Bab 6: studi kasus mini ongkir dari jarak."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error,
                             r2_score)

df = pd.read_csv("data/ongkir.csv")
x, y = df["jarak"], df["ongkir"]
n = len(df)
sxy = (x * y).sum() - x.sum() * y.sum() / n
sxx = (x**2).sum() - x.sum()**2 / n
print(f"Sxy = {sxy:.4f}, Sxx = {sxx:.4f}")

m = LinearRegression().fit(df[["jarak"]], y)
b0, b1 = m.intercept_, m.coef_[0]
print(f"b0 = {b0:.4f}, b1 = {b1:.4f}")
yh = m.predict(df[["jarak"]])
rmse = np.sqrt(mean_squared_error(y, yh))
print(f"R2 = {r2_score(y, yh):.4f}")
print(f"MAE = {mean_absolute_error(y, yh):.4f}")
print(f"RMSE = {rmse:.4f}")

baru = pd.DataFrame({"jarak": [12, 18]})
print("Prediksi S6, S7:", m.predict(baru).round(4))
