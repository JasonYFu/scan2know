#!/usr/bin/env python3
"""Saturation-adaptive confidence-rule fusion (Scan2Know method core v1).

Insight from P0: OCR confidence loses resolution in saturated documents
(saturation rate >0.99 is very high for clean scans). Method:
  - Rule signals use ONLY OCR outputs (no ground truth at inference):
      R1 confusable : OCR text mixes digits with known confusable lookalikes
                      (0/O, 1/l/I, 5/S, 2/Z, 8/B, 9/g ...) adjacent to digits
      R2 dispersion : high within-field confidence spread (mixed sure/unsure
                      characters) indicates partial recognition failure
  - Saturation-adaptive weight: per-document saturation rate decides how much
    to trust confidence vs rules.

Ablations: pure_conf / pure_rule / fixed_blend / sat_adaptive.

Usage: python sat_adaptive_fusion.py [records_json]
"""
import json
import math
import random
import sys
from collections import defaultdict

sys.path.insert(0, "/mount-data/scan2know/code")
from poc_confidence import auc_score

REC = sys.argv[1] if len(sys.argv) > 1 else "/mount-data/scan2know/results/poc_records.json"

CONFUSABLE_DIGIT = set("OoIlLSZzBbGgq")   # letters that look like digits
DIGITS = set("0123456789")


def rule_signals(text, confs):
    """R1 + R2 from OCR output only."""
    t = str(text)
    digits = [i for i, c in enumerate(t) if c in DIGITS]
    # R1: confusable letter adjacent (within 1 char) to a digit
    hit = 0
    for i, c in enumerate(t):
        if c in CONFUSABLE_DIGIT:
            if any(abs(i - d) <= 1 for d in digits):
                hit += 1
    r1 = min(hit / 3.0, 1.0)
    # R2: dispersion — stdev of char confidences within the field
    if len(confs) >= 2:
        m = sum(confs) / len(confs)
        r2 = min(math.sqrt(sum((c - m) ** 2 for c in confs) / len(confs)) / 0.2, 1.0)
    else:
        r2 = 0.0
    return r1, r2


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]

    by_doc = defaultdict(list)
    for r in recs:
        by_doc[r["doc"]].append(r)

    # per-doc saturation (fraction of fields whose min conf > 0.99)
    doc_sat = {}
    for d, rs in by_doc.items():
        doc_sat[d] = sum(1 for r in rs if r["conf_min"] > 0.99) / len(rs)

    labels = []
    s_conf, s_r1, s_r2 = [], [], []
    for r in recs:
        labels.append(1 if r["cer"] <= 0.20 else 0)   # 1=correct
        s_conf.append(1.0 - r["conf_min"])            # error score: high=bad
        # approximate per-field char confs from aggregated stats (min/mean)
        cmin, cmean = r["conf_min"], r["conf_mean"]
        r1, r2 = rule_signals(r["pred_text"], [])
        # dispersion proxy: (mean-min) gap, no raw char confs in records v1
        r2 = min((cmean - cmin) / 0.3, 1.0)
        s_r1.append(r1)
        s_r2.append(r2)

    print("records=%d  doc_sat: min=%.2f median=%.2f max=%.2f  docs_sat>0.8=%d" % (
        len(recs), min(doc_sat.values()), sorted(doc_sat.values())[len(doc_sat)//2],
        max(doc_sat.values()), sum(1 for v in doc_sat.values() if v > 0.8)))

    print("\n=== SINGLE SIGNAL AUROC (error score, high=bad) ===")
    sig = {}
    for name, s in [("conf (1-conf_min)", s_conf), ("rule R1 confusable", s_r1),
                    ("rule R2 dispersion", s_r2)]:
        a, np_, nn_ = auc_score(s, [0 if l else 1 for l in labels])
        sig[name] = a
        print("%-22s AUROC=%.4f" % (name, a))

    def combo(w1, w2, per_doc_w=None):
        out = []
        for i, r in enumerate(recs):
            rule = 0.6 * s_r1[i] + 0.4 * s_r2[i]
            if per_doc_w is not None:
                sat = doc_sat[r["doc"]]
                w = per_doc_w(sat)
                base = w * s_conf[i] + (1 - w) * rule
            else:
                base = w1 * s_conf[i] + w2 * rule
            out.append(base)
        return out

    strategies = {
        "pure_conf": combo(1.0, 0.0),
        "pure_rule": combo(0.0, 1.0),
        "fixed_50/50": combo(0.5, 0.5),
        "fixed_70/30": combo(0.7, 0.3),
        "sat_adaptive": combo(None, None, per_doc_w=lambda sat: 0.9 - 0.5 * max(0.0, min((sat - 0.6) / 0.35, 1.0))),
    }

    print("\n=== FUSION STRATEGY AUROC (error detection) ===")
    err_labels = [0 if l else 1 for l in labels]
    results = {}
    for name, s in strategies.items():
        a, _, _ = auc_score(s, err_labels)
        results[name] = a
        print("%-14s AUROC=%.4f  (%+.4f vs pure_conf)" %
              (name, a, a - sig["conf (1-conf_min)"]))

    print("\n=== DETECTION @15%% flagged ===")
    def det(s):
        order = sorted(range(len(s)), key=lambda i: -s[i])
        flagged = set(order[:int(0.15 * len(s))])
        tp = sum(1 for i in flagged if err_labels[i])
        fp = len(flagged) - tp
        fn = sum(err_labels) - tp
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        return pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0
    for name, s in strategies.items():
        p, r_, f = det(s)
        print("%-14s precision=%.3f recall=%.3f f1=%.3f" % (name, p, r_, f))

    print("\n=== SAT-ADAPTIVE GAIN BY DOCUMENT GROUP ===")
    hi = [i for i, r in enumerate(recs) if doc_sat[r["doc"]] > 0.8]
    lo = [i for i, r in enumerate(recs) if doc_sat[r["doc"]] <= 0.8]
    for gname, idx in [("high-sat docs (n=%d)" % len(hi), hi),
                       ("low-sat docs  (n=%d)" % len(lo), lo)]:
        if not idx:
            continue
        row = []
        for name in ["pure_conf", "sat_adaptive", "pure_rule"]:
            s = [strategies[name][i] for i in idx]
            a, _, _ = auc_score(s, [err_labels[i] for i in idx])
            row.append("%s=%.4f" % (name, a))
        print("%-22s %s" % (gname, "  ".join(row)))

    print("\n=== BOOTSTRAP CI: sat_adaptive vs pure_conf ===")
    best = max(results, key=lambda k: results[k])
    random.seed(7)
    for name in ["pure_conf", best]:
        s = strategies[name]
        vals = []
        n = len(s)
        for _ in range(800):
            idx = [random.randrange(n) for _ in range(n)]
            a, _, _ = auc_score([s[i] for i in idx], [err_labels[i] for i in idx])
            if a == a:
                vals.append(a)
        vals.sort()
        print("%-14s AUROC=%.4f CI95=[%.4f, %.4f]" %
              (name, results[name], vals[int(0.025*len(vals))], vals[int(0.975*len(vals))]))

    out = "/mount-data/scan2know/results/fusion_result.json"
    json.dump({"single_signal": sig, "strategies": results, "best": best,
               "meta": data["meta"]},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
