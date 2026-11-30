"""Bab 9: studi kasus persediaan kopi sachet."""
import math

import pandas as pd

from bab09_ramal import galat, holt, ses

y = pd.read_csv("data/kopi.csv")["terjual"]
y = y.to_numpy(float)
metode = {"SES 0.3": ses(y, 0.3),
          "SES 0.7": ses(y, 0.7),
          "Holt": holt(y, 0.5, 0.3)}

print("metode   MAE     ramalan minggu 11")
terbaik = None
for k, F in metode.items():
    mae, _ = galat(y, F)
    print(f"{k:7s} {mae:.4f}  {F[-1]:.4f}")
    if terbaik is None or mae < terbaik[1]:
        terbaik = (k, mae, F[-1])

k, mae, ramal = terbaik
stok = 30                      # sisa di gudang
pesan = math.ceil(ramal + mae) - stok
print(f"\ndipakai {k}: pesan ceil({ramal:.4f} + "
      f"{mae:.4f}) - {stok} = {pesan} dus")
