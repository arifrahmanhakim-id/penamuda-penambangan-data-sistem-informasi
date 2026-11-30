"""Bab 8: entropi, information gain, dan Gini."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/pelanggan14.csv")
F = ["kanal", "harga", "kirim", "member"]
Y = "beli_lagi"


def entropi(s):
    p = s.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())


def gini(s):
    p = s.value_counts(normalize=True)
    return float(1 - (p**2).sum())


def rata_anak(d, f, ukur):
    return sum(len(g) / len(d) * ukur(g[Y])
               for _, g in d.groupby(f))


def laporan(d, judul):
    print(f"{judul}: n={len(d)}, "
          f"H={entropi(d[Y]):.4f}, "
          f"Gini={gini(d[Y]):.4f}")
    for f in F:
        if d[f].nunique() < 2:
            continue
        ig = entropi(d[Y]) - rata_anak(d, f, entropi)
        gr = ig / entropi(d[f])
        gg = gini(d[Y]) - rata_anak(d, f, gini)
        print(f"  {f:7s} IG={ig:.4f} GR={gr:.4f} "
              f"dGini={gg:.4f}")


laporan(df, "Akar")
laporan(df[df["kanal"] == "web"], "kanal=web")
laporan(df[df["kanal"] == "medsos"], "kanal=medsos")
