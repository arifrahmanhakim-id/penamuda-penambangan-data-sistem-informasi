"""Bab 4: studi kasus mini pohon ID3 pembatalan."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/batal.csv")
Y = "batal"


def entropi(s):
    p = s.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())


def gain(d, f):
    anak = sum(len(g) / len(d) * entropi(g[Y])
               for _, g in d.groupby(f))
    return entropi(d[Y]) - anak


def id3(d, F, inden=""):
    if d[Y].nunique() == 1 or not F:
        kelas = d[Y].mode()[0]
        print(f"{inden}-> {kelas} {d['id'].tolist()}")
        return
    ig = {f: round(gain(d, f), 4) for f in F}
    print(f"{inden}H={entropi(d[Y]):.4f} IG={ig}")
    best = max(F, key=ig.get)  # seri: yang pertama
    for v, g in d.groupby(best):
        print(f"{inden}{best} = {v}:")
        sisa = [f for f in F if f != best]
        id3(g, sisa, inden + "  ")


id3(df, ["metode", "waktu", "akun"])
