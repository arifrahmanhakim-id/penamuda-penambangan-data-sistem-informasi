"""Bab 12: studi kasus mini paket bundling fesyen."""
import pandas as pd
from mlxtend.frequent_patterns import (
    apriori, association_rules)
from mlxtend.preprocessing import TransactionEncoder

df = pd.read_csv("data/fesyen.csv")
T = [b.split(";") for b in df["barang"]]
te = TransactionEncoder()
X = pd.DataFrame(te.fit(T).transform(T),
                 columns=te.columns_)

sering = apriori(X, min_support=0.3,
                 use_colnames=True)
sering["itemset"] = sering["itemsets"].apply(
    lambda s: ", ".join(sorted(s)))
print("Itemset sering (min sup 0,3):")
print(sering[["itemset", "support"]]
      .to_string(index=False))

aturan = association_rules(sering,
                           metric="confidence",
                           min_threshold=0.6)
for c in ["antecedents", "consequents"]:
    aturan[c] = aturan[c].apply(
        lambda s: ",".join(sorted(s)))
kolom = ["antecedents", "consequents", "support",
         "confidence", "lift"]
print("\nAturan (min conf 0,6):")
hasil = aturan[kolom].sort_values("lift",
                                  ascending=False)
print(hasil.round(4).to_string(index=False))
