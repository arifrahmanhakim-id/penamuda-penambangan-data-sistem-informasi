"""Bab 5: normalisasi, pengodean, diskretisasi."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import (MinMaxScaler,
                                   StandardScaler)

df = pd.read_csv("data/pelanggan.csv")
b = df[["belanja"]]
j = int(np.ceil(np.log10(b.abs().max().iloc[0])))
hasil = pd.DataFrame({
    "belanja": b["belanja"],
    "minmax": MinMaxScaler().fit_transform(b)[:, 0],
    "z": StandardScaler().fit_transform(b)[:, 0],
    "desimal": b["belanja"] / 10**j,
    "lebar": pd.cut(b["belanja"], 4, labels=False),
    "frek": pd.qcut(b["belanja"], 4, labels=False),
})
print(hasil.round(4).to_string(index=False))

urut = {"rendah": 0, "sedang": 1, "tinggi": 2}
print("\nKepuasan ordinal:",
      df["kepuasan"].map(urut).tolist())
print(pd.get_dummies(df["kota"], dtype=int))
