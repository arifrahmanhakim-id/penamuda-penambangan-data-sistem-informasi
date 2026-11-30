"""Bab 11: klasterisasi hierarki single & complete."""
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

df = pd.read_csv("data/segmen.csv")
X = df[["frekuensi", "nilai"]]

for metode in ("single", "complete"):
    Z = linkage(X, method=metode)
    print(f"Linkage {metode}:")
    print("  gugus_a gugus_b   jarak  anggota")
    for a, b, jarak, n in Z:
        print(f"  {int(a):7d} {int(b):7d} "
              f"{jarak:7.4f} {int(n):7d}")
    label = fcluster(Z, t=2, criterion="maxclust")
    print("  potong jadi 2 gugus:", label)
