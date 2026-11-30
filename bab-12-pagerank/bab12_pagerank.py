"""Bab 12: PageRank dengan iterasi pangkat."""
import numpy as np
import pandas as pd


def matriks_transisi(df):
    """M[t, a] = 1/L(a) bila a menaut ke t."""
    hal = sorted(set(df["asal"]) | set(df["tujuan"]))
    ix = {h: k for k, h in enumerate(hal)}
    n = len(hal)
    M = np.zeros((n, n))
    keluar = df.groupby("asal").size()
    for a, t in zip(df["asal"], df["tujuan"]):
        M[ix[t], ix[a]] = 1 / keluar[a]
    buntu = M.sum(axis=0) == 0          # tanpa tautan
    M[:, buntu] = 1 / n                 # sebar merata
    return hal, M


def pagerank(M, d=0.85, tol=1e-8, cetak=0):
    n = len(M)
    pr = np.full(n, 1 / n)
    for it in range(1, 1000):
        baru = (1 - d) / n + d * M @ pr
        if it <= cetak:
            print(f"iterasi {it}:", baru.round(4))
        if np.abs(baru - pr).sum() < tol:
            return baru, it
        pr = baru


if __name__ == "__main__":
    df = pd.read_csv("data/tautan.csv")
    hal, M = matriks_transisi(df)
    pr, it = pagerank(M, cetak=3)
    print(f"konvergen setelah {it} iterasi")
    print(pd.Series(pr, index=hal).round(4)
          .to_string())
    n = len(hal)              # cek sistem linear
    tepat = np.linalg.solve(np.eye(n) - 0.85 * M,
                            np.full(n, 0.15 / n))
    print("cek sistem linear:", tepat.round(4))
