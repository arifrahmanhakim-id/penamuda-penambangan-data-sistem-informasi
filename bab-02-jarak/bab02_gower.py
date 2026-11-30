"""Bab 2: jarak Gower untuk atribut campuran."""
import pandas as pd

df = pd.read_csv("data/pelanggan.csv", index_col="id")
urut = {"rendah": 1, "sedang": 2, "tinggi": 3}
df["kepuasan"] = df["kepuasan"].map(urut)
num = ["kepuasan", "belanja"]
R = df[num].max() - df[num].min()   # jangkauan


def gower(i, j):
    a, b = df.loc[i], df.loc[j]
    s = [float(a["kota"] != b["kota"]),
         float(a["member"] != b["member"])]
    for k in num:
        s.append(abs(a[k] - b[k]) / R[k])
    return sum(s) / len(s)


for i, j in [("P01", "P02"), ("P01", "P04"),
             ("P02", "P04")]:
    print(f"Gower {i}-{j} : {gower(i, j):.4f}")
