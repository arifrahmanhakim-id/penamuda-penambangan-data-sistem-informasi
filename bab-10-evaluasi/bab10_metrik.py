"""Bab 10: matriks kebingungan, metrik, dan ROC."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score,
    roc_auc_score, roc_curve)

df = pd.read_csv("data/skor.csv")
y = df["aktual"]
pred = (df["skor"] >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"akurasi     = {accuracy_score(y, pred):.4f}")
print(f"presisi     = {precision_score(y, pred):.4f}")
print(f"recall      = {recall_score(y, pred):.4f}")
print(f"spesifisitas= {tn / (tn + fp):.4f}")
print(f"F1          = {f1_score(y, pred):.4f}")
mcc = matthews_corrcoef(y, pred)
print(f"MCC         = {mcc:.4f}")

fpr, tpr, ambang = roc_curve(y, df["skor"],
                             drop_intermediate=False)
roc = pd.DataFrame({"ambang": ambang, "FPR": fpr,
                    "TPR": tpr}).iloc[1:]
print(roc.round(4).to_string(index=False))
print(f"AUC = {roc_auc_score(y, df['skor']):.4f}")
