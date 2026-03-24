"""
Practice No.: 7
Title: Demonstrate Association Rule Generation on Credit Card Data
       using Apriori Algorithm
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# APRIORI IMPLEMENTATION (from scratch)
# ─────────────────────────────────────────────

def get_support(itemset, transactions):
    count = sum(1 for t in transactions if set(itemset).issubset(set(t)))
    return count / len(transactions)

def apriori(transactions, min_support=0.3, min_confidence=0.6):
    # Get unique items
    all_items = sorted(set(item for t in transactions for item in t))

    # --- Frequent 1-itemsets ---
    freq_itemsets = {}
    C1 = [frozenset([item]) for item in all_items]
    for itemset in C1:
        sup = get_support(itemset, transactions)
        if sup >= min_support:
            freq_itemsets[itemset] = sup

    all_frequent = dict(freq_itemsets)
    k = 2

    while freq_itemsets:
        prev_frequent = list(freq_itemsets.keys())
        candidates = set()
        for i in range(len(prev_frequent)):
            for j in range(i + 1, len(prev_frequent)):
                union = prev_frequent[i] | prev_frequent[j]
                if len(union) == k:
                    candidates.add(union)

        freq_itemsets = {}
        for itemset in candidates:
            sup = get_support(itemset, transactions)
            if sup >= min_support:
                freq_itemsets[itemset] = sup
        all_frequent.update(freq_itemsets)
        k += 1

    # --- Generate Association Rules ---
    rules = []
    for itemset in all_frequent:
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent in [frozenset(x) for x in combinations(itemset, r)]:
                consequent = itemset - antecedent
                support    = all_frequent[itemset]
                confidence = support / all_frequent.get(antecedent, 0)
                if confidence >= min_confidence:
                    lift = confidence / all_frequent.get(consequent, 1)
                    rules.append({
                        'Antecedent' : set(antecedent),
                        'Consequent' : set(consequent),
                        'Support'    : round(support, 4),
                        'Confidence' : round(confidence, 4),
                        'Lift'       : round(lift, 4)
                    })
    return all_frequent, rules


# ─────────────────────────────────────────────
# DATASET: Supermarket / Credit Card Transactions
# ─────────────────────────────────────────────
transactions = [
    ['bread', 'milk', 'butter'],
    ['bread', 'diapers', 'beer', 'eggs'],
    ['milk', 'diapers', 'beer', 'cola'],
    ['bread', 'milk', 'diapers', 'beer'],
    ['bread', 'milk', 'diapers', 'cola'],
    ['milk', 'butter', 'eggs'],
    ['bread', 'butter', 'cola'],
    ['milk', 'butter', 'diapers'],
    ['bread', 'milk', 'butter', 'diapers'],
    ['bread', 'diapers', 'cola'],
    ['milk', 'diapers', 'eggs'],
    ['bread', 'milk', 'beer'],
    ['bread', 'milk', 'cola', 'butter'],
    ['diapers', 'beer', 'eggs'],
    ['bread', 'butter', 'eggs'],
]

print("=" * 60)
print("DATASET: Supermarket Transactions (Credit Card Simulation)")
print("=" * 60)
for i, t in enumerate(transactions, 1):
    print(f"  T{i:02d}: {t}")

# ─────────────────────────────────────────────
# RUN APRIORI
# ─────────────────────────────────────────────
MIN_SUPPORT    = 0.3    # 30%
MIN_CONFIDENCE = 0.6    # 60%

print(f"\nMin Support   : {MIN_SUPPORT} ({MIN_SUPPORT*100:.0f}%)")
print(f"Min Confidence: {MIN_CONFIDENCE} ({MIN_CONFIDENCE*100:.0f}%)")

frequent_itemsets, rules = apriori(transactions, MIN_SUPPORT, MIN_CONFIDENCE)

# ─────────────────────────────────────────────
# FREQUENT ITEMSETS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FREQUENT ITEMSETS")
print("=" * 60)
sorted_fi = sorted(frequent_itemsets.items(), key=lambda x: -x[1])
for itemset, sup in sorted_fi:
    print(f"  {set(itemset)}  →  support = {sup:.4f}")

# ─────────────────────────────────────────────
# ASSOCIATION RULES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ASSOCIATION RULES")
print("=" * 60)

if rules:
    rules_df = pd.DataFrame(rules).sort_values('Confidence', ascending=False)
    for _, row in rules_df.iterrows():
        print(f"  {row['Antecedent']}  =>  {row['Consequent']}")
        print(f"    Support={row['Support']:.4f}  Confidence={row['Confidence']:.4f}  Lift={row['Lift']:.4f}")
else:
    print("No rules found with given thresholds.")

# ─────────────────────────────────────────────
# INTERPRETATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)
print("1. Rules reveal frequently co-purchased item combinations.")
print("2. High-confidence rules identify strong purchasing patterns.")
print("3. Lift > 1 means items are more likely bought together than separately.")
print("4. Useful for: cross-selling, product placement, combo offers.")

print("\nConclusion:")
print("Apriori algorithm successfully generated association rules.")
print(f"  Frequent itemsets found : {len(frequent_itemsets)}")
print(f"  Association rules found : {len(rules)}")
