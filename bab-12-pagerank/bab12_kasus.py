"""Bab 12: studi kasus artikel pusat bantuan."""
import pandas as pd

from bab12_pagerank import matriks_transisi, pagerank

df = pd.read_csv("data/bantuan.csv")
hal, M = matriks_transisi(df)
pr, it = pagerank(M)
masuk = df["tujuan"].value_counts()
hasil = pd.DataFrame({
    "pagerank": pr,
    "masuk": masuk.reindex(hal, fill_value=0)},
    index=hal)
hasil["urut_pr"] = hasil["pagerank"].rank(
    ascending=False, method="min").astype(int)
hasil["urut_masuk"] = hasil["masuk"].rank(
    ascending=False, method="min").astype(int)
print(f"{len(hal)} halaman, {len(df)} tautan, "
      f"konvergen {it} iterasi")
print(hasil.sort_values("pagerank", ascending=False)
      .round(4).to_string())

