"""Bab 9: pemulusan eksponensial sederhana & Holt."""
import numpy as np
import pandas as pd


def ses(y, a):
    """F[t] = ramalan periode t+1; F[0] = y[0]."""
    F = [y[0]]
    for t in range(1, len(y) + 1):
        F.append(a * y[t - 1] + (1 - a) * F[-1])
    return np.array(F)


def holt(y, a, b):
    """Holt: level L dan tren T; F[t] periode t+1."""
    L, T = y[0], y[1] - y[0]
    F = [np.nan, L + T]
    for t in range(1, len(y)):
        L_lama = L
        L = a * y[t] + (1 - a) * (L + T)
        T = b * (L - L_lama) + (1 - b) * T
        F.append(L + T)
    return np.array(F)


def galat(y, F, mulai=2):
    """MAE dan RMSE sejak periode ke-(mulai+1)."""
    e = y[mulai:] - F[mulai:len(y)]
    return np.abs(e).mean(), np.sqrt((e**2).mean())


if __name__ == "__main__":
    y = pd.read_csv("data/penjualan.csv")["terjual"]
    y = y.to_numpy(float)
    hasil = pd.DataFrame({
        "aktual": np.r_[y, np.nan],
        "SES 0.3": ses(y, 0.3),
        "SES 0.7": ses(y, 0.7),
        "Holt": holt(y, 0.5, 0.3)},
        index=range(1, len(y) + 2))
    print(hasil.round(4).to_string())

    ewm = pd.Series(y).ewm(alpha=0.3, adjust=False)
    print("\ncek pandas ewm a=0.3:",
          ewm.mean().round(4).tolist()[:4])
    print("\nmetode   MAE     RMSE   (minggu 3-10)")
    for k in ["SES 0.3", "SES 0.7", "Holt"]:
        mae, rmse = galat(y, hasil[k].to_numpy())
        print(f"{k:7s} {mae:.4f}  {rmse:.4f}")
