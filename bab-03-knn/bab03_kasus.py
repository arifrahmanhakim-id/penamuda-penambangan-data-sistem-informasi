"""Bab 3: studi kasus menaksir lama pengiriman."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/kirim.csv")
X = df[["jarak", "berat"]].to_numpy(float)
q = np.array([18, 4.0])          # paket baru
R = X.max(axis=0) - X.min(axis=0)  # jangkauan

for nama, Z, qq in [("mentah", X, q),
                    ("dibagi R", X / R, q / R)]:
    d = np.sqrt(((Z - qq)**2).sum(axis=1))
    i = np.argsort(d, kind="stable")[:3]
    h = df["hari"].to_numpy()[i]
    w = (h / d[i]).sum() / (1 / d[i]).sum()
    print(f"{nama:8s}: tetangga {list(df['id'][i])}"
          f" jarak {d[i].round(4)}")
    print(f"          rata-rata {h.mean():.4f}"
          f"  berbobot {w:.4f}")
