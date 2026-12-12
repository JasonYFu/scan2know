#!/usr/bin/env python3
"""Diagnose per-document AUROC anomalies: why some docs have AUROC<0.5 and why
document-level calibration hurts global AUROC.

Key questions:
  Q1: Are low-AUROC docs caused by distribution shift (confidence saturation)?
  Q2: Does global AUROC rely on between-doc confidence differences?
  Q3: Is a within-doc threshold better than a global threshold?
"""
import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, "/mount-data/scan2know/code")
from poc_confidence import auc_score

REC = "/mount-data/scan2know/results/poc_records.json"


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]
    by_doc = defaultdict(list)
    for r in recs:
        by_doc[r["doc"]].append(r)

    # Per-doc stats
    stats = []
    for doc, rs in by_doc.items():
        labels = [1 if r["cer"] <= 0.20 else 0 for r in rs]
        scores = [r["conf_min"] for r in rs]
        a, np_, nn_ = auc_score(scores, labels)
        if a != a or np_ < 5 or nn_ < 5:
            continue
        confs = sorted(scores)
        stats.append({
            "doc": doc, "n": len(rs), "auroc": a,
            "err_rate": round(1 - sum(labels) / len(labels), 3),
            "conf_mean": round(sum(scores) / len(scores), 4),
            "conf_std": round(math.sqrt(sum((s - sum(scores)/len(scores))**2 for s in scores)/len(scores)), 4),
            "conf_p10": round(confs[int(0.1*len(confs))], 4),
            "conf_p90": round(confs[int(0.9*len(confs))], 4),
            "saturated": round(sum(1 for s in scores if s > 0.99) / len(scores), 3),
        })

    print("=== PER-DOC AUROC DISTRIBUTION ===")
    aus = sorted(s["auroc"] for s in stats)
    print("docs=%d min=%.3f p10=%.3f median=%.3f p90=%.3f max=%.3f" %
          (len(aus), aus[0], aus[int(0.1*len(aus))], aus[len(aus)//2],
           aus[int(0.9*len(aus))], aus[-1]))
    print("docs with AUROC<0.5: %d (%.1f%%)" %
          (sum(1 for a in aus if a < 0.5), 100*sum(1 for a in aus if a < 0.5)/len(aus)))
    print("docs with AUROC<0.65: %d" % sum(1 for a in aus if a < 0.65))

    print("\n=== WORST 8 DOCS ===")
    for s in sorted(stats, key=lambda x: x["auroc"])[:8]:
        print("%-14s AUROC=%.3f n=%3d err=%.2f conf=%.3f±%.3f p10=%.3f p90=%.3f sat=%.2f" %
              (s["doc"], s["auroc"], s["n"], s["err_rate"], s["conf_mean"],
               s["conf_std"], s["conf_p10"], s["conf_p90"], s["saturated"]))

    print("\n=== BEST 5 DOCS ===")
    for s in sorted(stats, key=lambda x: -x["auroc"])[:5]:
        print("%-14s AUROC=%.3f n=%3d err=%.2f conf=%.3f±%.3f p10=%.3f p90=%.3f sat=%.2f" %
              (s["doc"], s["auroc"], s["n"], s["err_rate"], s["conf_mean"],
               s["conf_std"], s["conf_p10"], s["conf_p90"], s["saturated"]))

    print("\n=== Q1: LOW AUROC vs CONFIDENCE SATURATION ===")
    low = [s for s in stats if s["auroc"] < 0.5]
    high = [s for s in stats if s["auroc"] >= 0.7]
    for name, grp in [("low(AUC<0.5)", low), ("high(AUC>=0.7)", high)]:
        if grp:
            print("%-16s n=%3d conf_mean=%.3f conf_std=%.3f saturation=%.3f err_rate=%.3f" %
                  (name, len(grp), sum(s["conf_mean"] for s in grp)/len(grp),
                   sum(s["conf_std"] for s in grp)/len(grp),
                   sum(s["saturated"] for s in grp)/len(grp),
                   sum(s["err_rate"] for s in grp)/len(grp)))

    print("\n=== Q2: BETWEEN-DOC vs WITHIN-DOC SIGNAL ===")
    doc_means = {s["doc"]: s["conf_mean"] for s in stats}
    doc_errs = {s["doc"]: s["err_rate"] for s in stats}
    a, _, _ = auc_score([doc_means[d] for d in doc_means], [1 if doc_errs[d] < 0.16 else 0 for d in doc_means])
    print("AUROC of doc_mean_conf predicting doc_error_rate (low error=correct): %.4f" % a)
    print(" -> if >0.5, global AUROC partly comes from between-doc signal")

    print("\n=== Q3: GLOBAL vs DOC-ADAPTIVE THRESHOLD (flag top15% per group) ===")
    all_scores = sorted(r["conf_min"] for r in recs)
    global_cut = all_scores[int(0.15*len(all_scores))]
    err_labels = [1 if r["cer"] > 0.20 else 0 for r in recs]
    def det(pred):
        tp = sum(1 for p,l in zip(pred, err_labels) if p and l)
        fp = sum(1 for p,l in zip(pred, err_labels) if p and not l)
        fn = sum(1 for p,l in zip(pred, err_labels) if not p and l)
        pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
        return pr, rc, 2*pr*rc/(pr+rc) if pr+rc else 0
    p, r_, f = det([1 if r["conf_min"] < global_cut else 0 for r in recs])
    print("global top15%% cut=%.4f precision=%.3f recall=%.3f f1=%.3f" % (global_cut, p, r_, f))
    adaptive_pred = [0]*len(recs)
    for doc, rs in by_doc.items():
        vals = sorted(r["conf_min"] for r in rs)
        cut = vals[max(0, int(0.15*len(vals))-1)]
        for i, r in enumerate(recs):
            if r["doc"] == doc and r["conf_min"] < cut:
                adaptive_pred[i] = 1
    p, r_, f = det(adaptive_pred)
    print("doc-adaptive top15%%         precision=%.3f recall=%.3f f1=%.3f" % (p, r_, f))

    out = "/mount-data/scan2know/results/doc_anomaly.json"
    json.dump({"per_doc": stats, "n_low_auroc": len(low),
               "global_between_doc_auroc": a},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
