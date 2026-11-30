"""Bab 5: studi kasus mini skala data pengiriman."""
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import (MinMaxScaler,
                                   StandardScaler)

df = pd.read_csv("data/kirim_bersih.csv")
F = ["berat", "jarak"]
mm = MinMaxScaler().fit_transform(df[F])
zs = StandardScaler().fit_transform(df[F])
df["berat_mm"], df["jarak_mm"] = mm.T
df["berat_z"], df["jarak_z"] = zs.T
print(df.drop(columns="ongkir").round(4)
      .to_string(index=False))

kol = ["berat_mm", "jarak_mm", "ongkir"]
isi = KNNImputer(n_neighbors=2).fit_transform(df[kol])
df["ongkir_isi"] = isi[:, 2]
print("\nOngkir isian:")
hilang = df["ongkir"].isna()
print(df.loc[hilang, ["id", "ongkir_isi"]]
      .to_string(index=False))

print("\nOne-hot kurir:")
print(pd.get_dummies(df["kurir"], dtype=int).T
      .to_string(header=df["id"].tolist()))
kat = pd.cut(df["jarak"], bins=3,
             labels=["dekat", "sedang", "jauh"])
print("\nDiskretisasi jarak:")
print(" ".join(pd.Series(kat).astype(str)))
