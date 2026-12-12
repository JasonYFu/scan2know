#!/usr/bin/env python3
"""Scan2Know — unified ablation on the shared field cache.

Single definition used by detection AND downstream:
    s_conf(f) = 1 - min_t c(t)
    s_disp(f) = min( sigma(f) / 0.3 , 1 )          # bounded, sigma = within-field SD
    sat(D)    = |{f in D : min_t c(t) > 0.99}| / |D|
    w(sat)    = 0.9 - 0.5 * clip((sat-0.60)/0.35, 0, 1)
    s(f)      = w * s_conf + (1-w) * s_disp
"""
import json
import random
from collections import defaultdict

CACHE = "/mount-data/scan2know/data/field_cache/fields_train.json"
OUT = "/mount-data/scan2know/results/fusion_v3.json"
SIG0 = 0.3


def auc_score(scores, labels):
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum, i, n = 0.0, 0, len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def w_deadzone(sat):
    return 0.9 - 0.5 * max(0.0, min((sat - 0.60) / 0.35, 1.0))


def w_linear(sat):
    return 0.9 - 0.5 * min(1.0, sat / 0.95)


def main():
    fields = json.load(open(CACHE, encoding="utf-8"))
    by_doc = defaultdict(list)
    for f in fields:
        by_doc[f["doc"]].append(f)
    sat = {d: sum(1 for f in fs if f["conf_min"] > 0.99) / len(fs)
           for d, fs in by_doc.items()}

    rows = []
    for f in fields:
        rows.append({
            "doc": f["doc"],
            "err": 1 if f["cer"] > 0.20 else 0,
            "conf": 1.0 - f["conf_min"],
            "disp": min(f["disp"] / SIG0, 1.0),
            "sat": sat[f["doc"]],
        })

    n = len(rows)
    labels = [r["err"] for r in rows]
    print("fields=%d docs=%d err_rate=%.4f" % (n, len(by_doc), sum(labels) / n))

    strat = {
        "pure_conf": lambda r: r["conf"],
        "pure_disp": lambda r: r["disp"],
        "fixed50": lambda r: 0.5 * r["conf"] + 0.5 * r["disp"],
        "adaptive": lambda r: w_deadzone(r["sat"]) * r["conf"] + (1 - w_deadzone(r["sat"])) * r["disp"],
        "adaptive_linear": lambda r: w_linear(r["sat"]) * r["conf"] + (1 - w_linear(r["sat"])) * r["disp"],
        "fixed70": lambda r: 0.7 * r["conf"] + 0.3 * r["disp"],
    }
    scores = {k: [fn(r) for r in rows] for k, fn in strat.items()}

    def det(s, b=0.15):
        order = sorted(range(len(s)), key=lambda i: -s[i])
        fl = order[:int(b * len(s))]
        tp = sum(labels[i] for i in fl)
        p = tp / len(fl)
        r = tp / sum(labels)
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    print("\n=== DETECTION (unified sigma-based dispersion) ===")
    res = {}
    base = auc_score(scores["pure_conf"], labels)
    for k, s in scores.items():
        a = auc_score(s, labels)
        p, r, f1 = det(s)
        res[k] = {"auroc": a, "precision_15": p, "recall_15": r, "f1_15": f1}
        print("%-16s AUROC=%.4f (%+.4f)  P=%.3f R=%.3f F1=%.3f"
              % (k, a, a - base, p, r, f1))

    # document-level cluster bootstrap
    random.seed(11)
    di = defaultdict(list)
    for i, r in enumerate(rows):
        di[r["doc"]].append(i)
    uniq = sorted(di)
    keys = list(scores.keys())
    boot = {k: [] for k in keys}
    for _ in range(2000):
        idx = [i for d in (random.choice(uniq) for _ in uniq) for i in di[d]]
        lab = [labels[i] for i in idx]
        if sum(lab) in (0, len(lab)):
            continue
        for k in keys:
            boot[k].append(auc_score([scores[k][i] for i in idx], lab))
    print("\n=== DOC-LEVEL BOOTSTRAP 95%% CI ===")
    for k in keys:
        v = sorted(boot[k])
        res[k]["ci"] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
        print("%-16s %.4f CI=[%.4f, %.4f]" % (k, res[k]["auroc"], *res[k]["ci"]))
    d = sorted(b - a for a, b in zip(boot["pure_conf"], boot["adaptive"]))
    res["delta"] = {"mean": sum(d) / len(d),
                    "ci": [d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]],
                    "p_pos": sum(1 for x in d if x > 0) / len(d)}
    print("delta = %+.4f CI=[%+.4f, %+.4f] P(>0)=%.3f"
          % (res["delta"]["mean"], *res["delta"]["ci"], res["delta"]["p_pos"]))

    for gname, sel in [("high_sat", lambda r: r["sat"] > 0.8),
                       ("low_sat", lambda r: r["sat"] <= 0.8)]:
        idx = [i for i, r in enumerate(rows) if sel(r)]
        lab = [labels[i] for i in idx]
        print("\n%s: fields=%d docs=%d err=%.3f" %
              (gname, len(idx), len({rows[i]['doc'] for i in idx}), sum(lab) / len(lab)))
        for k in ["pure_conf", "pure_disp", "adaptive"]:
            a = auc_score([scores[k][i] for i in idx], lab)
            res.setdefault("groups", {}).setdefault(gname, {})[k] = a
            print("  %-12s %.4f" % (k, a))

    sv = sorted(sat.values())
    res["meta"] = {"n_fields": n, "n_docs": len(by_doc),
                   "err_rate": sum(labels) / n, "sat_median": sv[len(sv) // 2],
                   "docs_sat_gt_0_8": sum(1 for v in sv if v > 0.8)}
    print("\nsat: median=%.3f docs>0.8=%d/%d" %
          (sv[len(sv) // 2], res["meta"]["docs_sat_gt_0_8"], len(sv)))
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
