"""Bab 10: studi kasus mini menguji model Bab 9."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix,
                             f1_score,
                             matthews_corrcoef,
                             roc_auc_score)

latih = pd.read_csv("data/kembali.csv")
uji = pd.read_csv("data/kembali_uji.csv")
F = ["hari_absen"]
m = LogisticRegression(C=np.inf, tol=1e-10,
                       max_iter=10_000)
m.fit(latih[F], latih["kembali"])

y = uji["kembali"]
uji["skor"] = m.predict_proba(uji[F])[:, 1]
print(uji.round(4).to_string(index=False))

for t in (0.5, 0.9):
    pred = (uji["skor"] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"\nambang {t}: TP={tp} FP={fp} "
          f"FN={fn} TN={tn}")
    print(f"  akurasi={(tp + tn) / len(y):.4f} "
          f"F1={f1_score(y, pred):.4f} "
          f"MCC={matthews_corrcoef(y, pred):.4f}")
print(f"\nAUC = {roc_auc_score(y, uji['skor']):.4f}")
