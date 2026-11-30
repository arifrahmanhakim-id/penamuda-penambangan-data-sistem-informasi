"""Bab 12: support manual dan Apriori (mlxtend)."""
from itertools import combinations

import pandas as pd
from mlxtend.frequent_patterns import (
    apriori, association_rules)
from mlxtend.preprocessing import TransactionEncoder

df = pd.read_csv("data/transaksi.csv")
T = [set(b.split(";")) for b in df["barang"]]
n = len(T)


def support(itemset):
    return sum(set(itemset) <= t for t in T) / n


barang = sorted(set().union(*T))
for k in (1, 2, 3):
    print(f"Support {k}-itemset:")
    for c in combinations(barang, k):
        s = support(c)
        if s > 0:
            print(f"  {', '.join(c):18s} {s:.3f}")

te = TransactionEncoder()
X = pd.DataFrame(te.fit(T).transform(T),
                 columns=te.columns_)
sering = apriori(X, min_support=0.5,
                 use_colnames=True)
aturan = association_rules(sering,
                           metric="confidence",
                           min_threshold=0.7)
kolom = ["antecedents", "consequents", "support",
         "confidence", "lift"]
aturan = aturan[kolom].sort_values("lift",
                                   ascending=False)
for c in ["antecedents", "consequents"]:
    aturan[c] = aturan[c].apply(lambda s: ",".join(s))
print("\nAturan (min sup 0,5; min conf 0,7):")
print(aturan.round(4).to_string(index=False))
