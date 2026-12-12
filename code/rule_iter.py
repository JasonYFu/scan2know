#!/usr/bin/env python3
"""Iterate rule R1: diagnose low coverage, test stronger field-level rules.

Candidate rules (inference-safe, no GT):
  R1a original  : confusable letter adjacent to a digit
  R1b purity    : field is mostly digits (>=50%) but contains confusable
                  letters -> strong substitution suspect
  R1c anyconf   : field contains any confusable letter at all (weak)
  R3 charset    : field mixes CJK with latin/digit garbage patterns
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/mount-data/scan2know/code")
from poc_confidence import auc_score

REC = "/mount-data/scan2know/results/poc_records.json"

CONF = set("OoIlLSZzBbGgq")
DIG = set("0123456789")
CJK = lambda c: '\u4e00' <= c <= '\u9fff'


def rules(t):
    t = str(t)
    ndig = sum(1 for c in t if c in DIG)
    nconf = sum(1 for c in t if c in CONF)
    adj = 0
    for i, c in enumerate(t):
        if c in CONF:
            if (i > 0 and t[i-1] in DIG) or (i < len(t)-1 and t[i+1] in DIG):
                adj += 1
    r1a = min(adj / 3.0, 1.0)
    r1b = 1.0 if (nconf > 0 and ndig >= max(1, int(0.5 * len(t)))) else 0.0
    r1c = 1.0 if nconf > 0 else 0.0
    ncjk = sum(1 for c in t if CJK(c))
    r3 = 1.0 if (ncjk > 0 and (ndig + nconf) >= max(3, 0.6 * len(t))) else 0.0
    return r1a, r1b, r1c, r3


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]
    err = [1 if r["cer"] > 0.20 else 0 for r in recs]
    s_conf = [1 - r["conf_min"] for r in recs]

    cols = {"R1a_adj": [], "R1b_purity": [], "R1c_any": [], "R3_mixed": []}
    for r in recs:
        a, b, c, d = rules(r["pred_text"])
        cols["R1a_adj"].append(a)
        cols["R1b_purity"].append(b)
        cols["R1c_any"].append(c)
        cols["R3_mixed"].append(d)

    print("=== RULE COVERAGE & PRECISION (label=error, CER>0.2) ===")
    for name, s in cols.items():
        act = sum(1 for v in s if v > 0)
        tp = sum(1 for v, e in zip(s, err) if v > 0 and e)
        print("%-12s coverage=%.3f (%4d)  err-rate-in-rule=%.3f  AUROC=%.4f" %
              (name, act/len(s), act, tp/act if act else 0,
               auc_score(s, err)[0]))

    print("\n=== OR-ESCAPE COMBO: conf OR strong rules (force flag) ===")
    for rule_name in ["R1b_purity", "R3_mixed", "R1b+R3"]:
        if rule_name == "R1b+R3":
            strong = [1.0 if (b > 0 or d > 0) else 0.0 for b, d in zip(cols["R1b_purity"], cols["R3_mixed"])]
        else:
            strong = cols[rule_name]
        s = [max(c, 1.0 if v > 0 else 0.0) for c, v in zip(s_conf, strong)]
        a, _, _ = auc_score(s, err)
        # rank-boost version: push flagged to top
        s2 = [c + (2.0 if v > 0 else 0.0) for c, v in zip(s_conf, strong)]
        a2, _, _ = auc_score(s2, err)
        act = sum(1 for v in strong if v > 0)
        tp = sum(1 for v, e in zip(strong, err) if v > 0 and e)
        print("%-12s cov=%.3f in-rule-prec=%.3f  max-fuse=%.4f  rank-boost=%.4f" %
              (rule_name, act/len(s), tp/act if act else 0, a, a2))

    print("\n=== BLENDED: conf + dispersion + best rule ===")
    s_r2 = [min((r["conf_mean"] - r["conf_min"]) / 0.3, 1.0) for r in recs]
    strong = [1.0 if (b > 0 or d > 0) else 0.0
              for b, d in zip(cols["R1b_purity"], cols["R3_mixed"])]
    by_doc = defaultdict(list)
    for i, r in enumerate(recs):
        by_doc[r["doc"]].append(r)
    doc_sat = {d: sum(1 for r in rs if r["conf_min"] > 0.99) / len(rs) for d, rs in by_doc.items()}
    for w_rule in [0.2, 0.3, 0.4, 0.5]:
        s = []
        for i, r in enumerate(recs):
            sat = doc_sat[r["doc"]]
            w_conf = 0.9 - 0.5 * max(0.0, min((sat - 0.6) / 0.35, 1.0))
            rule = 0.5 * s_r2[i] + 0.5 * strong[i]
            s.append(w_conf * s_conf[i] + (1 - w_conf) * rule)
        a, _, _ = auc_score(s, err)
        print("w_rule=%.1f  AUROC=%.4f" % (w_rule, a))


if __name__ == "__main__":
    main()
