"""Export compact aggregates for paper figures (run on server)."""
import json, sys
from collections import defaultdict

F = '/mount-data/scan2know/data/field_cache/fields_train.json'
fs = json.load(open(F))
TAU = 0.20

# ---- 1) confidence histogram: correct vs error fields --------------------
nb = 10
hist = {'bins': [], 'correct': [], 'error': []}
edges = [i / nb for i in range(nb + 1)]
hist['bins'] = [round((edges[i] + edges[i + 1]) / 2, 3) for i in range(nb)]
cnt_c = [0] * nb
cnt_e = [0] * nb
for f in fs:
    b = min(int(f['conf_min'] * nb), nb - 1)
    if f['cer'] > TAU:
        cnt_e[b] += 1
    else:
        cnt_c[b] += 1
tot_c, tot_e = sum(cnt_c), sum(cnt_e)
hist['correct'] = [round(c / tot_c, 4) for c in cnt_c]
hist['error'] = [round(c / tot_e, 4) for c in cnt_e]
hist['cnt_correct'] = cnt_c
hist['cnt_error'] = cnt_e
hist['n_correct'] = tot_c
hist['n_error'] = tot_e
hist['acc'] = [round(cnt_c[i] / (cnt_c[i] + cnt_e[i]), 4) if (cnt_c[i] + cnt_e[i]) else None
               for i in range(nb)]

# ---- 2) per-document AUROC vs saturation --------------------------------
def auc(scores, labels):
    pairs = sorted(zip(scores, labels))
    P = sum(labels); N = len(labels) - P
    if P == 0 or N == 0:
        return None
    rank_sum = 0.0; i = 0; n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg
        i = j + 1
    return (rank_sum - P * (P + 1) / 2) / (P * N)

by = defaultdict(list)
for f in fs:
    by[f['doc']].append(f)

docs = []
for d, g in by.items():
    y = [1 if f['cer'] > TAU else 0 for f in g]
    if 0 < sum(y) < len(y):
        a = auc([1 - f['conf_min'] for f in g], y)
        sat = sum(1 for f in g if f['conf_min'] > 0.99) / len(g)
        docs.append([round(sat, 3), round(a, 3), len(g), round(sum(y) / len(y), 3)])
hist['docs'] = docs

# ---- 3) case study: saturation by degradation level ---------------------
cs = json.load(open('/mount-data/scan2know/results/own_pair_exp.json'))
agg = defaultdict(list)
for r in cs['results']:
    for k, v in r['variants'].items():
        agg[k].append(v['sat_rate'])
cv = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in agg.items()}
hist['case'] = cv

# ---- 4) stratified AUROC (baseline vs adaptive) -------------------------
fu = json.load(open('/mount-data/scan2know/results/fusion_result.json'))
strat = {}
for k in ('pure_conf', 'adaptive'):
    if k in fu and isinstance(fu[k], dict):
        strat[k] = {kk: fu[k][kk] for kk in fu[k] if 'sat' in kk.lower() or 'high' in kk.lower() or 'low' in kk.lower()}
hist['strat_keys'] = list(fu.keys())
hist['strat'] = strat

print(json.dumps(hist))
