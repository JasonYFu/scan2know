#!/usr/bin/env python3
"""Robustness analysis of P0 result: threshold sensitivity, bootstrap CI, error detection."""
import json
import os
import random
import sys

sys.path.insert(0, "/mount-data/scan2know/code")
from poc_confidence import auc_score

REC = "/mount-data/scan2know/results/poc_records.json"


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]
    print("records=%d meta=%s" % (len(recs), data["meta"]))

    print("\n=== CER threshold sensitivity (label: correct if CER<=thr) ===")
    for thr in [0.05, 0.10, 0.20, 0.30, 0.50]:
        labels = [1 if r["cer"] <= thr else 0 for r in recs]
        a, np_, nn_ = auc_score([r["conf_min"] for r in recs], labels)
        print("cer<=%.2f  AUROC(conf_min)=%.4f  correct=%d error=%d" % (thr, a, np_, nn_))

    print("\n=== Error detection at conf_min cutoffs (label: CER>0.20) ===")
    labels = [1 if r["cer"] > 0.20 else 0 for r in recs]
    n_pos = sum(labels)
    for cut in [0.30, 0.50, 0.70, 0.85, 0.95]:
        pred = [1 if r["conf_min"] < cut else 0 for r in recs]
        tp = sum(1 for p, l in zip(pred, labels) if p == 1 and l == 1)
        fp = sum(1 for p, l in zip(pred, labels) if p == 1 and l == 0)
        fn = sum(1 for p, l in zip(pred, labels) if p == 0 and l == 1)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec_ = tp / n_pos if n_pos else 0.0
        f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
        print("conf<%.2f  precision=%.3f recall=%.3f f1=%.3f flagged=%d" %
              (cut, prec, rec_, f1, tp + fp))

    print("\n=== Bootstrap 95% CI for AUROC(conf_min, CER<=0.20) ===")
    labels = [1 if r["cer"] <= 0.20 else 0 for r in recs]
    scores = [r["conf_min"] for r in recs]
    random.seed(42)
    vals = []
    n = len(recs)
    for _ in range(1000):
        idx = [random.randrange(n) for _ in range(n)]
        a, _, _ = auc_score([scores[i] for i in idx], [labels[i] for i in idx])
        if a == a:
            vals.append(a)
    vals.sort()
    print("AUROC=%.4f  CI95=[%.4f, %.4f]  n_boot=%d" %
          (auc_score(scores, labels)[0], vals[int(0.025 * len(vals))],
           vals[int(0.975 * len(vals))], len(vals)))

    print("\n=== Per-document AUROC (conf_min) ===")
    docs = {}
    for r in recs:
        docs.setdefault(r["doc"], []).append(r)
    per = []
    for d, rs in docs.items():
        a, npos, nneg = auc_score([r["conf_min"] for r in rs],
                                  [1 if r["cer"] <= 0.20 else 0 for r in rs])
        if a == a:
            per.append((a, d, len(rs)))
    per.sort()
    for a, d, n_ in per[:5]:
        print("WORST doc=%s n=%d AUROC=%.3f" % (d, n_, a))
    print("median AUROC=%.3f  docs=%d" % (per[len(per) // 2][0], len(per)))


if __name__ == "__main__":
    main()
