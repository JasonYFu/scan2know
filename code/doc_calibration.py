#!/usr/bin/env python3
"""Document-level confidence calibration for Scan2Know.

Problem: OCR confidence distributions differ across scanned documents (some docs
have globally inflated/deflated confidence). A global threshold therefore fails.
This module tests several document-level calibration strategies and measures
whether they improve AUROC / error-detection recall.

Strategies:
  1. raw              — no calibration (baseline)
  2. doc_zscore       — (x - doc_mean) / doc_std
  3. doc_percentile   — within-document percentile rank
  4. doc_minmax       — (x - doc_min) / (doc_max - doc_min)
  5. doc_center       — x - doc_mean (shift only, keeps global scale)
  6. hybrid_z         — 0.5*raw + 0.5*doc_zscore (rank-blended)

Usage: python doc_calibration.py [records_json]
"""
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, "/mount-data/scan2know/code")
from poc_confidence import auc_score

REC = sys.argv[1] if len(sys.argv) > 1 else "/mount-data/scan2know/results/poc_records.json"


def percentile_ranks(vals):
    """Return within-group percentile rank in [0,1], tie-aware."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs(vals[order[j]] - vals[order[i]]) < 1e-12:
            j += 1
        r = (i + j - 1) / 2.0 / max(n - 1, 1)
        for k in range(i, j):
            ranks[order[k]] = r
        i = j
    return ranks


def calibrate(records, key="conf_min"):
    by_doc = defaultdict(list)
    for i, r in enumerate(records):
        by_doc[r["doc"]].append(i)

    cal = {s: [None] * len(records) for s in
           ["raw", "doc_zscore", "doc_percentile", "doc_minmax", "doc_center", "hybrid_z"]}

    for doc, idxs in by_doc.items():
        vals = [records[i][key] for i in idxs]
        n = len(vals)
        mean = sum(vals) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n) + 1e-9
        vmin, vmax = min(vals), max(vals)
        pct = percentile_ranks(vals)
        for k, i in enumerate(idxs):
            v = vals[k]
            cal["raw"][i] = v
            cal["doc_zscore"][i] = (v - mean) / std
            cal["doc_percentile"][i] = pct[k]
            cal["doc_minmax"][i] = (v - vmin) / (vmax - vmin + 1e-9)
            cal["doc_center"][i] = v - mean
            cal["hybrid_z"][i] = 0.5 * v + 0.5 * (v - mean) / std

    return cal


def detection_at_cutoff(scores, labels, cut, higher_is_error=False):
    """Flag errors: if higher_is_error, score>cut else score<cut."""
    pred = [1 if ((s > cut) if higher_is_error else (s < cut)) else 0
            for s in scores]
    tp = sum(1 for p, l in zip(pred, labels) if p and l)
    fp = sum(1 for p, l in zip(pred, labels) if p and not l)
    fn = sum(1 for p, l in zip(pred, labels) if not p and l)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp + fp


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]
    labels = [1 if r["cer"] <= 0.20 else 0 for r in recs]
    err_labels = [1 - l for l in labels]
    print("records=%d docs=%d meta=%s" %
          (len(recs), len(set(r["doc"] for r in recs)), data["meta"]))

    cal = calibrate(recs)

    print("\n=== Global AUROC by calibration strategy ===")
    results = {}
    for name, scores in cal.items():
        higher_is_error = name in ("doc_zscore", "hybrid_z")  # z can be negative; high z = high conf = correct
        a, np_, nn_ = auc_score(scores, labels)
        results[name] = a
        print("%-16s AUROC=%.4f  (correct=%d error=%d)" % (name, a, np_, nn_))

    print("\n=== Within-document AUROC (mean over docs, n>=10 fields) ===")
    by_doc = defaultdict(list)
    for i, r in enumerate(recs):
        by_doc[r["doc"]].append(i)
    for name in ["raw", "doc_zscore", "doc_percentile", "doc_minmax"]:
        per = []
        for doc, idxs in by_doc.items():
            if len(idxs) < 10:
                continue
            a, _, _ = auc_score([cal[name][i] for i in idxs], [labels[i] for i in idxs])
            if a == a:
                per.append(a)
        if per:
            print("%-16s mean=%.4f median=%.4f min=%.4f (docs=%d)" %
                  (name, sum(per) / len(per), sorted(per)[len(per) // 2], min(per), len(per)))

    print("\n=== Error detection: raw vs calibrated (target ~15% flagged) ===")
    for name in ["raw", "doc_percentile", "doc_minmax"]:
        scores = cal[name]
        # choose cutoff that flags ~15% of all fields
        s_sorted = sorted(scores)
        cut = s_sorted[int(0.15 * len(s_sorted))]
        p, r_, f, nflag = detection_at_cutoff(scores, err_labels, cut)
        print("%-16s cut=%.4f precision=%.3f recall=%.3f f1=%.3f flagged=%d" %
              (name, cut, p, r_, f, nflag))

    print("\n=== Bootstrap CI for best strategy ===")
    best = max(results, key=lambda k: results[k] if results[k] == results[k] else -1)
    scores = cal[best]
    random.seed(123)
    vals = []
    n = len(recs)
    for _ in range(800):
        idx = [random.randrange(n) for _ in range(n)]
        a, _, _ = auc_score([scores[i] for i in idx], [labels[i] for i in idx])
        if a == a:
            vals.append(a)
    vals.sort()
    print("best=%s AUROC=%.4f CI95=[%.4f, %.4f]" %
          (best, results[best], vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]))

    out = "/mount-data/scan2know/results/calibration_result.json"
    json.dump({"n_records": len(recs), "auroc_by_strategy": results,
               "best": best,
               "meta": data["meta"]},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
