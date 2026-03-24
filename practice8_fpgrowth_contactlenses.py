"""
Practice No.: 8
Title: Demonstrate Association Rule Process on Contact Lenses
       using FP-Growth Algorithm
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# FP-GROWTH IMPLEMENTATION
# ─────────────────────────────────────────────

class FPTreeNode:
    def __init__(self, item, count, parent):
        self.item   = item
        self.count  = count
        self.parent = parent
        self.children = {}
        self.link   = None

def build_fp_tree(transactions, min_support):
    item_counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1

    frequent_items = {k: v for k, v in item_counts.items()
                      if v >= min_support}
    if not frequent_items:
        return None, None

    header_table = {item: [count, None]
                    for item, count in frequent_items.items()}

    root = FPTreeNode(None, 1, None)

    for transaction in transactions:
        sorted_items = sorted(
            [item for item in transaction if item in frequent_items],
            key=lambda x: frequent_items[x], reverse=True
        )
        if sorted_items:
            insert_tree(sorted_items, root, header_table)

    return root, header_table

def insert_tree(items, node, header_table):
    if not items:
        return
    first = items[0]
    if first in node.children:
        node.children[first].count += 1
    else:
        new_node = FPTreeNode(first, 1, node)
        node.children[first] = new_node
        update_header(header_table, first, new_node)
    insert_tree(items[1:], node.children[first], header_table)

def update_header(header_table, item, node):
    if header_table[item][1] is None:
        header_table[item][1] = node
    else:
        current = header_table[item][1]
        while current.link:
            current = current.link
        current.link = node

def ascend_tree(node, prefix_path):
    if node.parent and node.parent.item is not None:
        prefix_path.append(node.parent.item)
        ascend_tree(node.parent, prefix_path)

def find_prefix_paths(item, header_table):
    node = header_table[item][1]
    conditional_patterns = []
    while node:
        prefix_path = []
        ascend_tree(node, prefix_path)
        if prefix_path:
            conditional_patterns.append((prefix_path, node.count))
        node = node.link
    return conditional_patterns

def mine_fp_tree(header_table, min_support, prefix, frequent_itemsets):
    sorted_items = sorted(header_table.keys(),
                          key=lambda x: header_table[x][0])
    for item in sorted_items:
        new_prefix = prefix.copy()
        new_prefix.add(item)
        support = header_table[item][0]
        frequent_itemsets[frozenset(new_prefix)] = support

        conditional_patterns = find_prefix_paths(item, header_table)
        cond_transactions = []
        for path, count in conditional_patterns:
            cond_transactions.extend([path] * count)

        _, cond_header = build_fp_tree(cond_transactions, min_support)
        if cond_header:
            mine_fp_tree(cond_header, min_support, new_prefix, frequent_itemsets)

def fp_growth(transactions, min_support_ratio):
    n = len(transactions)
    min_sup = int(min_support_ratio * n)
    _, header_table = build_fp_tree(transactions, min_sup)
    if header_table is None:
        return {}
    frequent_itemsets = {}
    mine_fp_tree(header_table, min_sup, set(), frequent_itemsets)
    return {k: v / n for k, v in frequent_itemsets.items()}


# ─────────────────────────────────────────────
# DATASET: Contact Lenses
# ─────────────────────────────────────────────
data = {
    'age'          : ['young','young','young','young','young','young','young','young',
                      'pre_presbyopic','pre_presbyopic','pre_presbyopic','pre_presbyopic',
                      'pre_presbyopic','pre_presbyopic','pre_presbyopic','pre_presbyopic',
                      'presbyopic','presbyopic','presbyopic','presbyopic',
                      'presbyopic','presbyopic','presbyopic','presbyopic'],
    'spectacle'    : ['myope','myope','myope','myope','hypermetrope','hypermetrope','hypermetrope','hypermetrope',
                      'myope','myope','myope','myope','hypermetrope','hypermetrope','hypermetrope','hypermetrope',
                      'myope','myope','myope','myope','hypermetrope','hypermetrope','hypermetrope','hypermetrope'],
    'astigmatism'  : ['no','no','yes','yes','no','no','yes','yes',
                      'no','no','yes','yes','no','no','yes','yes',
                      'no','no','yes','yes','no','no','yes','yes'],
    'tear_rate'    : ['reduced','normal','reduced','normal','reduced','normal','reduced','normal',
                      'reduced','normal','reduced','normal','reduced','normal','reduced','normal',
                      'reduced','normal','reduced','normal','reduced','normal','reduced','normal'],
    'lens'         : ['none','soft','none','hard','none','soft','none','hard',
                      'none','soft','none','hard','none','none','none','hard',
                      'none','none','none','hard','none','none','none','none']
}

df = pd.DataFrame(data)

print("=" * 60)
print("DATASET: Contact Lenses (24 instances, 5 attributes)")
print("=" * 60)
print(df.to_string(index=False))
print(f"\nClass distribution (lens type):\n{df['lens'].value_counts().to_string()}")

# ─────────────────────────────────────────────
# CONVERT TO TRANSACTIONS (one-hot style)
# ─────────────────────────────────────────────
transactions = []
for _, row in df.iterrows():
    t = [f"age_{row['age']}",
         f"spec_{row['spectacle']}",
         f"asti_{row['astigmatism']}",
         f"tear_{row['tear_rate']}",
         f"lens_{row['lens']}"]
    transactions.append(t)

# ─────────────────────────────────────────────
# RUN FP-GROWTH
# ─────────────────────────────────────────────
MIN_SUPPORT    = 0.1
MIN_CONFIDENCE = 0.5

print(f"\nMin Support   : {MIN_SUPPORT} ({MIN_SUPPORT*100:.0f}%)")
print(f"Min Confidence: {MIN_CONFIDENCE} ({MIN_CONFIDENCE*100:.0f}%)")

frequent_itemsets = fp_growth(transactions, MIN_SUPPORT)

print("\n" + "=" * 60)
print("FREQUENT ITEMSETS (FP-Growth)")
print("=" * 60)
sorted_fi = sorted(frequent_itemsets.items(), key=lambda x: -x[1])
for itemset, sup in sorted_fi[:15]:
    print(f"  {set(itemset)}  →  support = {sup:.4f}")

# ─────────────────────────────────────────────
# GENERATE ASSOCIATION RULES
# ─────────────────────────────────────────────
from itertools import combinations as comb

rules = []
for itemset, sup in frequent_itemsets.items():
    if len(itemset) < 2:
        continue
    for r in range(1, len(itemset)):
        for ant in [frozenset(x) for x in comb(itemset, r)]:
            con = itemset - ant
            ant_sup = frequent_itemsets.get(ant, 0)
            if ant_sup == 0:
                continue
            conf = sup / ant_sup
            if conf >= MIN_CONFIDENCE:
                lift = conf / frequent_itemsets.get(con, 1)
                rules.append({
                    'Antecedent': set(ant),
                    'Consequent': set(con),
                    'Support'   : round(sup, 4),
                    'Confidence': round(conf, 4),
                    'Lift'      : round(lift, 4)
                })

print("\n" + "=" * 60)
print(f"ASSOCIATION RULES (top 10 by Confidence)")
print("=" * 60)
rules_df = pd.DataFrame(rules).sort_values('Confidence', ascending=False).head(10)
for _, row in rules_df.iterrows():
    print(f"  {row['Antecedent']}  =>  {row['Consequent']}")
    print(f"    Sup={row['Support']:.4f}  Conf={row['Confidence']:.4f}  Lift={row['Lift']:.4f}")

print("\nConclusion:")
print("FP-Growth algorithm efficiently generated association rules.")
print(f"  Frequent itemsets : {len(frequent_itemsets)}")
print(f"  Association rules : {len(rules)}")
print("Rules reveal patient attribute patterns linked to lens recommendations.")
