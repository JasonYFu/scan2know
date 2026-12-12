#!/usr/bin/env python3
"""Scan2Know — exact ablation matching the manuscript's equations.

Fixes three inconsistencies between the draft and the implementation:
  (1) dispersion is a bounded normalised mean-min gap, NOT a z-score;
  (2) the saturation->weight map has a dead zone below sat=0.6;
  (3) the "rule branch" is 0.6*R1 + 0.4*R2 and must be ablated with/without R1.

All signals are computed from OCR output only (no ground truth at inference).
"""
import json
import math
import random
from collections import defaultdict

REC = "/mount-data/scan2know/results/poc_records.json"
OUT = "/mount-data/scan2know/results/fusion_v2.json"

CONFUSABLE = set("OoIlLSZzBbGgq")
DIGITS = set("0123456789")
SAT_TAU = 0.99
GAP_SCALE = 0.3


def auc_score(scores, labels):
    """Tie-aware AUROC via Mann-Whitney U. labels: 1 = positive (error)."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def rule_r1(text):
    """Confusable letter adjacent to a digit (lexical heuristic, OCR-only)."""
    t = str(text)
    digits = [i for i, c in enumerate(t) if c in DIGITS]
    if not digits:
        return 0.0
    hit = 0
    for i, c in enumerate(t):
        if c in CONFUSABLE and any(abs(i - d) <= 1 for d in digits):
            hit += 1
    return min(hit / 3.0, 1.0)


def weight_deadzone(sat):
    """Manuscript Eq. (4): 0.9 -> 0.4 over sat in [0.60, 0.95], flat elsewhere."""
    return 0.9 - 0.5 * max(0.0, min((sat - 0.60) / 0.35, 1.0))


def weight_linear(sat):
    """Alternative (the formula originally drafted): 0.9 -> 0.4 over [0, 0.95]."""
    return 0.9 - 0.5 * min(1.0, sat / 0.95)


def main():
    data = json.load(open(REC, encoding="utf-8"))
    recs = data["records"]

    by_doc = defaultdict(list)
    for r in recs:
        by_doc[r["doc"]].append(r)

    # field-level saturation rate: fraction of fields whose weakest token is > 0.99
    sat = {d: sum(1 for r in rs if r["conf_min"] > SAT_TAU) / len(rs)
           for d, rs in by_doc.items()}

    rows = []
    for r in recs:
        s_conf = 1.0 - r["conf_min"]
        s_disp = min((r["conf_mean"] - r["conf_min"]) / GAP_SCALE, 1.0)
        r1 = rule_r1(r["pred_text"])
        rows.append({
            "doc": r["doc"],
            "err": 1 if r["cer"] > 0.20 else 0,
            "cer": r["cer"],
            "conf": s_conf,
            "disp": s_disp,
            "r1": r1,
            "rule_full": 0.6 * r1 + 0.4 * s_disp,
            "sat": sat[r["doc"]],
        })

    n = len(rows)
    err_rate = sum(x["err"] for x in rows) / n
    print("fields=%d docs=%d error_rate=%.4f (CER>0.20)" % (n, len(by_doc), err_rate))

    def blend(field, rule_key, wfn):
        w = wfn(field["sat"])
        return w * field["conf"] + (1 - w) * field[rule_key]

    strategies = {
        "pure_conf": lambda x: x["conf"],
        "pure_dispersion": lambda x: x["disp"],
        "pure_R1": lambda x: x["r1"],
        "fixed50_disp": lambda x: 0.5 * x["conf"] + 0.5 * x["disp"],
        "fixed50_full": lambda x: 0.5 * x["conf"] + 0.5 * x["rule_full"],
        "adaptive_disp": lambda x: blend(x, "disp", weight_deadzone),
        "adaptive_full": lambda x: blend(x, "rule_full", weight_deadzone),
        "adaptive_disp_linear": lambda x: blend(x, "disp", weight_linear),
    }

    scores = {k: [f(x) for x in rows] for k, f in strategies.items()}
    labels = [x["err"] for x in rows]
    docs = [x["doc"] for x in rows]
    doc_index = defaultdict(list)
    for i, d in enumerate(docs):
        doc_index[d].append(i)

    print("\n=== ERROR-DETECTION AUROC ===")
    res = {}
    for k, s in scores.items():
        a = auc_score(s, labels)
        res[k] = {"auroc": a}

    def det(s, budget=0.15):
        order = sorted(range(len(s)), key=lambda i: -s[i])
        flagged = order[:int(budget * len(s))]
        tp = sum(labels[i] for i in flagged)
        p = tp / len(flagged) if flagged else 0.0
        r = tp / sum(labels) if sum(labels) else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f1

    base = res["pure_conf"]["auroc"]
    for k, s in scores.items():
        p, r, f1 = det(s)
        res[k].update({"precision_15": p, "recall_15": r, "f1_15": f1})
        print("%-22s AUROC=%.4f (%+.4f)  P=%.3f R=%.3f F1=%.3f"
              % (k, res[k]["auroc"], res[k]["auroc"] - base, p, r, f1))

    # document-level cluster bootstrap (2000 resamples)
    random.seed(11)
    uniq = sorted(doc_index)
    keys = ["pure_conf", "adaptive_disp", "adaptive_full", "fixed50_full"]
    boot = {k: [] for k in keys}
    for _ in range(2000):
        pick = [random.choice(uniq) for _ in uniq]
        idx = [i for d in pick for i in doc_index[d]]
        lab = [labels[i] for i in idx]
        if sum(lab) == 0 or sum(lab) == len(lab):
            continue
        for k in keys:
            boot[k].append(auc_score([scores[k][i] for i in idx], lab))
    print("\n=== DOCUMENT-LEVEL BOOTSTRAP 95%% CI (2000 resamples) ===")
    for k in keys:
        v = sorted(boot[k])
        lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        res[k]["ci"] = [lo, hi]
        print("%-22s AUROC=%.4f CI=[%.4f, %.4f]" % (k, res[k]["auroc"], lo, hi))

    # paired delta CI (adaptive_disp - pure_conf)
    deltas = sorted(b - a for a, b in zip(boot["pure_conf"], boot["adaptive_disp"]))
    d_lo, d_hi = deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]
    mean_d = sum(deltas) / len(deltas)
    print("delta(adaptive_disp - conf) = %+.4f  CI=[%+.4f, %+.4f]  P(delta>0)=%.3f"
          % (mean_d, d_lo, d_hi, sum(1 for d in deltas if d > 0) / len(deltas)))
    res["delta_adaptive_disp_vs_conf"] = {
        "mean": mean_d, "ci": [d_lo, d_hi],
        "p_positive": sum(1 for d in deltas if d > 0) / len(deltas)}

    # stratification by document saturation (target population = high saturation)
    for tname, thr in [("high-sat", 0.8), ("low-sat", -1.0)]:
        if thr > 0:
            idx = [i for i, x in enumerate(rows) if x["sat"] > thr]
        else:
            idx = [i for i, x in enumerate(rows) if x["sat"] <= 0.8]
        if not idx:
            continue
        lab = [labels[i] for i in idx]
        print("\n=== %s group (fields=%d, docs=%d, err=%.3f) ==="
              % (tname, len(idx), len({docs[i] for i in idx}), sum(lab) / len(lab)))
        for k in ["pure_conf", "pure_dispersion", "adaptive_disp", "adaptive_full"]:
            a = auc_score([scores[k][i] for i in idx], lab)
            res.setdefault("groups", {}).setdefault(tname, {})[k] = a
            print("  %-20s AUROC=%.4f" % (k, a))

    sat_vals = sorted(sat.values())
    print("\nsaturation rate: min=%.3f median=%.3f max=%.3f  docs>0.8=%d/%d"
          % (sat_vals[0], sat_vals[len(sat_vals) // 2], sat_vals[-1],
             sum(1 for v in sat_vals if v > 0.8), len(sat_vals)))
    res["meta"] = {"n_fields": n, "n_docs": len(by_doc), "error_rate": err_rate,
                   "sat_median": sat_vals[len(sat_vals) // 2],
                   "docs_sat_gt_0_8": sum(1 for v in sat_vals if v > 0.8)}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
