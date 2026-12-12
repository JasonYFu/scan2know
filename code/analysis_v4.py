#!/usr/bin/env python3
"""Scan2Know — one-cache analysis of all descriptive + calibration claims.

Everything is computed from data/field_cache/fields_train.json so that every
number in the manuscript derives from a single field set and a single CER rule.
"""
import json
import math
from collections import defaultdict

CACHE = "/mount-data/scan2know/data/field_cache/fields_train.json"
OUT = "/mount-data/scan2know/results/analysis_v4.json"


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


def main():
    fields = json.load(open(CACHE, encoding="utf-8"))
    by_doc = defaultdict(list)
    for f in fields:
        by_doc[f["doc"]].append(f)

    lab = [1 if f["cer"] > 0.20 else 0 for f in fields]
    conf_err = [1.0 - f["conf_min"] for f in fields]      # error score
    print("fields=%d docs=%d err=%.4f" % (len(fields), len(by_doc), sum(lab) / len(lab)))
    base = auc_score(conf_err, lab)
    print("raw confidence AUROC = %.4f" % base)
    res = {"n_fields": len(fields), "n_docs": len(by_doc),
           "err_rate": sum(lab) / len(lab), "raw_auroc": base}

    # ---------- (a) per-document heterogeneity ----------
    print("\n=== PER-DOCUMENT AUROC (confidence only) ===")
    per = []
    for d, fs in by_doc.items():
        ys = [1 if f["cer"] > 0.20 else 0 for f in fs]
        if 0 < sum(ys) < len(ys):
            a = auc_score([1.0 - f["conf_min"] for f in fs], ys)
            sat = sum(1 for f in fs if f["conf_min"] > 0.99) / len(fs)
            per.append((d, a, len(fs), sum(ys) / len(fs),
                        sum(f["conf_min"] for f in fs) / len(fs), sat))
    per.sort(key=lambda x: x[1])
    aucs = sorted(p[1] for p in per)
    below = [p for p in per if p[1] < 0.5]
    print("docs with both classes=%d  AUROC min=%.3f median=%.3f max=%.3f"
          % (len(per), aucs[0], aucs[len(aucs) // 2], aucs[-1]))
    print("below-chance docs=%d (%.1f%%)" % (len(below), 100 * len(below) / len(per)))
    if below:
        print("  their mean conf=%.3f  mean sat=%.3f  fields=%d"
              % (sum(p[4] for p in below) / len(below),
                 sum(p[5] for p in below) / len(below),
                 sum(p[2] for p in below)))
    print("  5 worst:", [(p[0], round(p[1], 3), round(p[5], 2)) for p in per[:5]])
    res["per_doc"] = {"n_usable": len(per), "min": aucs[0],
                      "median": aucs[len(aucs) // 2], "max": aucs[-1],
                      "n_below_chance": len(below),
                      "below_mean_sat": (sum(p[5] for p in below) / len(below)) if below else None,
                      "worst": [(p[0], round(p[1], 3)) for p in per[:5]]}

    # ---------- (b) CER-severity stratification ----------
    print("\n=== BY ERROR SEVERITY (confidence only) ===")
    strata = [("correct (cer=0)", lambda f: f["cer"] == 0),
              ("mild (0<cer<=0.20)", lambda f: 0 < f["cer"] <= 0.20),
              ("moderate (0.20<cer<=0.50)", lambda f: 0.20 < f["cer"] <= 0.50),
              ("severe (cer>0.50)", lambda f: f["cer"] > 0.50)]
    res["severity"] = {}
    for name, sel in strata:
        idx = [i for i, f in enumerate(fields) if sel(f)]
        if not idx:
            continue
        ys = [lab[i] for i in idx]
        if 0 < sum(ys) < len(ys):
            a = auc_score([conf_err[i] for i in idx], ys)
            print("  %-26s n=%4d err=%.2f AUROC=%.4f" % (name, len(idx), sum(ys) / len(ys), a))
            res["severity"][name] = {"n": len(idx), "err": sum(ys) / len(ys), "auroc": a}
        else:
            print("  %-26s n=%4d (single-class)" % (name, len(idx)))
            res["severity"][name] = {"n": len(idx), "err": sum(ys) / len(ys)}

    # ---------- (c) per-document calibration strategies ----------
    print("\n=== CALIBRATION STRATEGIES (global AUROC of calibrated error score) ===")
    doc_stats = {}
    for d, fs in by_doc.items():
        cs = [f["conf_min"] for f in fs]
        m = sum(cs) / len(cs)
        sd = math.sqrt(sum((c - m) ** 2 for c in cs) / len(cs)) or 1e-6
        doc_stats[d] = (m, sd, min(cs), max(cs), len(cs))

    def calib(mode):
        out = []
        for f in fields:
            c = f["conf_min"]
            m, sd, lo, hi, n = doc_stats[f["doc"]]
            if mode == "raw":
                v = c
            elif mode == "zscore":
                v = (c - m) / sd
            elif mode == "minmax":
                v = (c - lo) / (hi - lo) if hi - lo > 1e-9 else 0.5
            elif mode == "docmean_sub":
                v = c - m
            elif mode == "percentile":
                cs = sorted(x["conf_min"] for x in by_doc[f["doc"]])
                # rank of c among doc fields
                r = sum(1 for x in cs if x < c) + 0.5 * sum(1 for x in cs if x == c)
                v = r / n
            elif mode == "platt_global":
                # global monotone logistic on c -> ranking identical to raw
                v = 1.0 / (1.0 + math.exp(-12.0 * (c - 0.95)))
            out.append(1.0 - v)
        return out

    res["calibration"] = {}
    for mode in ["raw", "zscore", "minmax", "docmean_sub", "percentile", "platt_global"]:
        a = auc_score(calib(mode), lab)
        res["calibration"][mode] = a
        print("  %-14s AUROC=%.4f (%+.4f)" % (mode, a, a - base))

    # ---------- (d) ECE of raw confidence ----------
    bins = defaultdict(lambda: [0, 0, 0.0])
    for i, f in enumerate(fields):
        c = f["conf_min"]
        b = min(int(c * 10), 9)
        bins[b][0] += 1
        bins[b][1] += (1 - lab[i])            # 1 = correct
        bins[b][2] += c
    ece = 0.0
    print("\n=== ECE (10 bins, min-confidence vs correctness) ===")
    for b in sorted(bins):
        n, ncorrect, csum = bins[b]
        acc = ncorrect / n
        avg = csum / n
        ece += n / len(fields) * abs(acc - avg)
        print("  bin %.1f-%.1f n=%4d conf=%.3f acc=%.3f gap=%+.3f"
              % (b / 10, b / 10 + 0.1, n, avg, acc, acc - avg))
    print("  ECE=%.4f" % ece)
    res["ece"] = ece

    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
