"""Bab 5: PCA dua dimensi langkah demi langkah."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

X = pd.read_csv("data/titik.csv",
                index_col="id").to_numpy(float)
Xc = X - X.mean(axis=0)              # pemusatan
C = np.cov(Xc, rowvar=False)         # pembagi n-1
nilai, vektor = np.linalg.eigh(C)
print("Matriks kovarians:\n", C)
print("Nilai eigen :", nilai.round(4))
print("Vektor eigen (kolom):\n", vektor.round(4))

pca = PCA(n_components=2).fit(X)
print("\nscikit-learn")
print("Varians     :",
      pca.explained_variance_.round(4))
print("Proporsi    :",
      pca.explained_variance_ratio_.round(4))
print("Skor PC1    :",
      pca.transform(X)[:, 0].round(4))
