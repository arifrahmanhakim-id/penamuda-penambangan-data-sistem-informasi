"""Bab 11: rekomendasi berbasis item (cosine)."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def kemiripan_item(R):
    """Cosine antarkolom; rating 0 = belum dinilai."""
    S = cosine_similarity(R.T.to_numpy())
    return pd.DataFrame(S, index=R.columns,
                        columns=R.columns)


def prediksi(R, S, u, i):
    """Rata-rata berbobot rating u pada item lain."""
    r = R.loc[u]
    ada = r[r > 0].index.drop(i, errors="ignore")
    s = S.loc[i, ada]
    if s.sum() == 0:
        return np.nan
    return float((s * r[ada]).sum() / s.sum())


if __name__ == "__main__":
    R = pd.read_csv("data/rating.csv", index_col=0)
    S = kemiripan_item(R)
    print("kemiripan antarproduk:")
    print(S.round(4).to_string())
    print("\nprediksi untuk sel kosong:")
    for u in R.index:
        for i in R.columns[R.loc[u] == 0]:
            p = prediksi(R, S, u, i)
            print(f"  {u:5s} {i:7s} {p:.4f}")
