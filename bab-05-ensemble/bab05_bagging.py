"""Bab 5: bagging stump dan random forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/langganan.csv")
x = df[["bulan"]].to_numpy(float)
y = df["aktif"].to_numpy()

rng = np.random.default_rng(8)
suara = []
for b in range(3):
    i = rng.integers(0, len(x), len(x))  # bootstrap
    t = DecisionTreeClassifier(max_depth=1)
    t.fit(x[i], y[i])
    p = t.predict(x)
    suara.append(p)
    nomor = sorted(int(v) + 1 for v in i)
    print(f"sampel {b + 1}: {nomor}")
    print(f"  ambang {t.tree_.threshold[0]:.1f} "
          f"tebakan {''.join(v[0] for v in p)} "
          f"benar {(p == y).mean():.1f}")
suara = np.array(suara)
vote = np.where((suara == "ya").sum(axis=0) >= 2,
                "ya", "tidak")
print(f"voting  : {''.join(v[0] for v in vote)} "
      f"benar {(vote == y).mean():.1f}")
p0 = 0.9**10
print(f"P(tidak terambil) n=10 : {p0:.4f}")

c = pd.read_csv("data/pelanggan14.csv")
fitur = c.drop(columns=["id", "beli_lagi"])
X = pd.get_dummies(fitur)
rf = RandomForestClassifier(n_estimators=100,
                            max_features="sqrt",
                            oob_score=True,
                            random_state=0)
rf.fit(X, c["beli_lagi"])
print(f"\nRandom forest OOB : {rf.oob_score_:.4f}")
