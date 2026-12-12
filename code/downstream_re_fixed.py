# -*- coding: utf-8 -*-
"""RE experiment with a FIXED validation set (no per-condition val filtering).

Fix for the P0 auditing finding: the original downstream_re2.py applied
field_keep_mask(val_docs, cond) and rebuilt val_pairs inside the condition
loop, so each strategy was scored on a DIFFERENT validation set (2080 /
1926 / 1938 pairs). The reported +7.5 pair-F1 was therefore confounded by
evaluation-set difficulty: 'full' was tested on all hard pairs while the
filtered strategies discarded them from the test set too.

This script keeps ALL validation fields, builds val_pairs ONCE outside the
loop, and shares it across all three training conditions. Only the TRAINING
documents are filtered per strategy. Everything else (model, seed, epochs,
batch, score definitions imported from downstream_re2) is unchanged.
"""
import os
import sys
import json
import random

sys.path.insert(0, "/mount-data/scan2know/code")
import downstream_re2 as R

RES = R.RES
SEED = R.SEED


def main():
    print("loading splits...", flush=True)
    train_docs = R.load_split("train")
    val_docs = R.load_split("val")
    print("train docs", len(train_docs), "val docs", len(val_docs), flush=True)

    R.error_score_fields(train_docs)
    R.error_score_fields(val_docs)

    # ---- THE FIX -------------------------------------------------------
    # Validation documents keep every field; the evaluation pairs are built
    # exactly once and reused, so all conditions face the same test set.
    for d in val_docs:
        for f in d["fields"]:
            f["keep"] = True
    val_pairs = R.build_pairs(val_docs, random.Random(SEED + 1), "val")
    print("FIXED shared validation pairs:", len(val_pairs), flush=True)
    # ---------------------------------------------------------------------

    conditions = ["full", "conf_clean", "adaptive_v2"]
    device = "cuda:0"
    out = {}
    for cond in conditions:
        outfile = os.path.join(RES, "re_fix_%s.json" % cond)
        if os.path.exists(outfile):
            print("exists, skip", outfile, flush=True)
            out[cond] = json.load(open(outfile))
            continue
        rng = random.Random(SEED)
        # Only the TRAINING split is filtered by the curation strategy.
        R.field_keep_mask(train_docs, cond)
        n_keep = sum(1 for d in train_docs for f in d["fields"] if f["keep"])
        train_pairs = R.build_pairs(train_docs, rng, "train")
        print("[%s] kept %d/%d fields, train pairs %d, shared val pairs %d"
              % (cond, n_keep, sum(len(d["fields"]) for d in train_docs),
                 len(train_pairs), len(val_pairs)), flush=True)
        # run_condition writes re_<condition>.json; "fix_<cond>" -> re_fix_<cond>.json
        res = R.run_condition("fix_" + cond, train_pairs, val_pairs,
                              device, seed=SEED)
        out[cond] = res

    json.dump(out, open(os.path.join(RES, "re_fix_all.json"), "w"), indent=1)
    print("RE_FIX_DONE", json.dumps({k: v["f1"] for k, v in out.items()}),
          flush=True)


if __name__ == "__main__":
    main()
