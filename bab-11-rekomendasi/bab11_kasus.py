"""Bab 11: studi kasus rekomendasi toko daring."""
import numpy as np
import pandas as pd

from bab11_cf import kemiripan_item, prediksi

R = pd.read_csv("data/ulasan.csv", index_col=0)
rng = np.random.default_rng(0)
sel = np.argwhere(R.to_numpy() > 0)
uji = sel[rng.uniform(size=len(sel)) < 0.2]
latih = R.copy()
for a, b in uji:
    latih.iat[a, b] = 0                 # sembunyikan

S = kemiripan_item(latih)
rerata = latih.replace(0, np.nan).mean()
g_cf, g_rata = [], []
for a, b in uji:
    u, i = R.index[a], R.columns[b]
    asli = R.iat[a, b]
    p = prediksi(latih, S, u, i)
    p = rerata[i] if np.isnan(p) else p
    g_cf.append(abs(asli - p))
    g_rata.append(abs(asli - rerata[i]))
print(f"rating diuji: {len(uji)}")
print(f"MAE rata-rata produk : {np.mean(g_rata):.4f}")
print(f"MAE berbasis item    : {np.mean(g_cf):.4f}")

S = kemiripan_item(R)                   # data penuh
u = "C01"
r = R.loc[u]
print(f"\nrating {u}:", ", ".join(
    f"{i}={v}" for i, v in r[r > 0].items()))
saran = pd.Series({i: prediksi(R, S, u, i)
                   for i in R.columns[r == 0]})
print("rekomendasi:")
for i, p in saran.sort_values(
        ascending=False).items():
    print(f"  {i:7s} {p:.4f}")
