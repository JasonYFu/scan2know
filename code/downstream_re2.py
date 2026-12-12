# -*- coding: utf-8 -*-
"""RQ2b: Downstream relation extraction (XFUND-zh linking, question->answer pair
classification) under different training-data curation strategies.

Conditions:
  full      : all fields
  conf_clean: drop fields with conf_min < 0.95 (drop pairs touching them)
  adaptive  : same kept-field budget as conf_clean, drop fields with LOWEST
              saturation-adaptive error score (i.e. keep cleanest per our method)

Model: xlm-roberta-base binary classifier, input "Q </s> A", OCR text only.
GPU single T4. Offline HF cache.
"""
import os
import json
import random
import math
import collections

DATA = "/mount-data/scan2know/data"
CACHE = os.path.join(DATA, "field_cache")
RES = "/mount-data/scan2know/results"
os.makedirs(RES, exist_ok=True)

SAT_HIGH = 0.99          # field confidence saturation threshold
CONF_GATE = 0.95         # conf_clean gate
NEG_RATIO = 1.0          # negatives per positive
MAX_PAIRS_DOC = 40       # cap positives per doc
SEED = int(os.environ.get("S2K_SEED", "42"))


def norm_box(b):
    return [float(x) for x in b]


def _normkey(s):
    import unicodedata
    s = unicodedata.normalize("NFKC", s or "")
    return "".join(s.split()).lower()


def load_split(split):
    """Return per-doc field lists; cache entries joined to annotation field ids
    by ordered gt-text matching (cache was built filtering empty/unmatched fields)."""
    ann = json.load(open(os.path.join(DATA, "zh.%s.json" % split), encoding="utf-8"))
    cache = json.load(open(os.path.join(CACHE, "fields_%s.json" % split), encoding="utf-8"))
    by_doc = collections.defaultdict(list)
    for c in cache:
        by_doc[c["doc"]].append(c)
    docs = []
    n_unmatched = 0
    for d in ann["documents"]:
        doc_id = d["id"]
        cfs = by_doc.get(doc_id, [])
        flds = d["document"]
        start = 0
        for c in cfs:
            key = _normkey(c["gt"])
            hit = None
            for fi in range(start, len(flds)):
                f = flds[fi]
                if not f.get("words"):
                    continue
                if _normkey(f.get("text", "")) == key and key:
                    hit = fi
                    break
            if hit is not None:
                c["fid"] = flds[hit]["id"]
                c["linking"] = flds[hit].get("linking", [])
                start = hit + 1
            else:
                c["fid"] = None
                c["linking"] = []
                n_unmatched += 1
        docs.append({"id": doc_id, "fields": cfs})
    if n_unmatched:
        print("WARN %s: %d cache fields unmatched to annotations" % (split, n_unmatched),
              flush=True)
    return docs


def error_score_fields(all_docs):
    """Saturation-adaptive error score per field (higher = more suspicious)."""
    doc_sat = {}
    doc_fields = collections.defaultdict(list)
    for d in all_docs:
        for f in d["fields"]:
            doc_fields[d["id"]].append(f)
    for did, fs in doc_fields.items():
        sat = sum(1 for f in fs if f["conf_min"] > SAT_HIGH) / max(1, len(fs))
        doc_sat[did] = sat
    for d in all_docs:
        sat = doc_sat[d["id"]]
        w = 0.9 - 0.5 * min(1.0, max(0.0, (sat - 0.5) / 0.5))  # 0.9 -> 0.4
        for f in d["fields"]:
            f["err_score"] = w * (1.0 - f["conf_min"]) + (1.0 - w) * min(1.0, f["disp"])
    return doc_sat


def field_keep_mask(all_docs, condition):
    """Mark fields as kept/dropped per condition."""
    if condition == "full":
        for d in all_docs:
            for f in d["fields"]:
                f["keep"] = True
        return
    if condition == "conf_clean":
        for d in all_docs:
            for f in d["fields"]:
                f["keep"] = f["conf_min"] >= CONF_GATE
        return
    if condition == "adaptive_v2":
        # unified score, identical to the detection experiment (fusion_v3.py):
        #   s_disp = min(sigma/0.3, 1);  w = 0.9 - 0.5*clip((sat-0.6)/0.35, 0, 1)
        budget = sum(1 for d in all_docs for f in d["fields"]
                     if f["conf_min"] >= CONF_GATE)
        for d in all_docs:
            fs = d["fields"]
            sat = sum(1 for f in fs if f["conf_min"] > SAT_HIGH) / max(1, len(fs))
            w = 0.9 - 0.5 * min(1.0, max(0.0, (sat - 0.60) / 0.35))
            for f in fs:
                f["err_score"] = (w * (1.0 - f["conf_min"])
                                  + (1.0 - w) * min(1.0, f["disp"] / 0.3))
        ranked = sorted((f for d in all_docs for f in d["fields"]),
                        key=lambda f: f["err_score"], reverse=True)
        dropped = set(id(f) for f in ranked[:len(ranked) - budget])
        for d in all_docs:
            for f in d["fields"]:
                f["keep"] = id(f) not in dropped
        return
    if condition == "adaptive":
        # budget = number of fields conf_clean keeps
        budget = sum(1 for d in all_docs for f in d["fields"]
                     if f["conf_min"] >= CONF_GATE)
        ranked = sorted((f for d in all_docs for f in d["fields"]),
                        key=lambda f: f["err_score"], reverse=True)
        n_drop = len(ranked) - budget
        drop_ids = set(id(f) for f in ranked[:n_drop])
        for d in all_docs:
            for f in d["fields"]:
                f["keep"] = id(f) not in drop_ids
        return
    raise ValueError(condition)


def build_pairs(docs, rng, split):
    """Candidate Q-A pairs: positives from linking, negatives sampled."""
    pairs = []
    for d in docs:
        fs = d["fields"]
        fmap = {f["fid"]: f for f in fs}
        qids = [f["fid"] for f in fs if f["label"] == "QUESTION"]
        aids = [f["fid"] for f in fs if f["label"] == "ANSWER"]
        pos_set = set()
        for f in fs:
            for lk in f["linking"]:
                a, b = tuple(sorted(lk))
                pos_set.add((a, b))
        pos = []
        for a, b in pos_set:
            fa, fb = fmap.get(a), fmap.get(b)
            if fa is None or fb is None:
                continue
            if not (fa["keep"] and fb["keep"]):
                continue
            # orient: question first
            if fa["label"] == "ANSWER" and fb["label"] == "QUESTION":
                fa, fb = fb, fa
            if fa["label"] != "QUESTION" or fb["label"] != "ANSWER":
                continue
            pos.append((fa, fb, 1))
        rng.shuffle(pos)
        pos = pos[:MAX_PAIRS_DOC]
        linked = set(pos_set)
        neg = []
        n_try, max_neg = 0, len(pos)
        while len(neg) < max_neg and n_try < max_neg * 20:
            n_try += 1
            a = rng.choice(qids) if qids else None
            b = rng.choice(aids) if aids else None
            if a is None or b is None:
                break
            if tuple(sorted((a, b))) in linked:
                continue
            fa, fb = fmap[a], fmap[b]
            if not (fa["keep"] and fb["keep"]):
                continue
            neg.append((fa, fb, 0))
        pairs.extend(pos)
        pairs.extend(neg)
    rng.shuffle(pairs)
    return pairs


def run_condition(condition, train_pairs, val_pairs, device, epochs=3,
                  batch=32, seed=SEED):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    random.seed(seed)
    rng_np = np.random.RandomState(seed)

    name = "xlm-roberta-base"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, ignore_mismatched_sizes=True).to(device)

    def enc_batch(batch_pairs):
        texts = ["%s </s> %s" % (fa["text"] or ".", fb["text"] or ".")
                 for fa, fb, _ in batch_pairs]
        labels = [y for _, _, y in batch_pairs]
        enc = tok(texts, padding=True, truncation=True, max_length=96,
                  return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    steps_per_epoch = math.ceil(len(train_pairs) / batch)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    bce = torch.nn.CrossEntropyLoss()

    model.train()
    step = 0
    for ep in range(epochs):
        idx = list(range(len(train_pairs)))
        rng_np.shuffle(idx)
        losses = []
        for i in range(0, len(idx), batch):
            bp = [train_pairs[j] for j in idx[i:i + batch]]
            enc = {k: v.to(device) for k, v in enc_batch(bp).items()}
            loss = bce(model(**enc).logits, enc["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(float(loss))
            step += 1
            if step % 200 == 0:
                print("[%s] ep%d step%d/%d loss %.4f" % (condition, ep, step, total,
                      sum(losses[-50:]) / max(1, len(losses[-50:]))), flush=True)

    # eval
    model.eval()
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for i in range(0, len(val_pairs), 64):
            bp = val_pairs[i:i + 64]
            enc = {k: v.to(device) for k, v in enc_batch(bp).items()}
            pred = model(**enc).logits.argmax(-1).tolist()
            for (fa, fb, y), p in zip(bp, pred):
                if y == 1 and p == 1:
                    tp += 1
                elif y == 0 and p == 1:
                    fp += 1
                elif y == 1 and p == 0:
                    fn += 1
                else:
                    tn += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    res = {
        "condition": condition,
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }
    out = os.path.join(RES, "re_%s.json" % condition)
    json.dump(res, open(out, "w"), indent=1)
    print("RESULT", json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main():
    print("loading splits...", flush=True)
    train_docs = load_split("train")
    val_docs = load_split("val")
    print("train docs", len(train_docs), "val docs", len(val_docs), flush=True)

    doc_sat = error_score_fields(train_docs)
    error_score_fields(val_docs)

    conditions = ["adaptive_v2"]
    device = "cuda:0"
    for cond in conditions:
        out = os.path.join(RES, "re_%s.json" % cond)
        if os.path.exists(out):
            print("exists, skip", out, flush=True)
            continue
        rng = random.Random(SEED)
        field_keep_mask(train_docs, cond)
        field_keep_mask(val_docs, cond)
        n_keep = sum(1 for d in train_docs for f in d["fields"] if f["keep"])
        print("[%s] kept fields %d / %d" % (cond, n_keep,
              sum(len(d["fields"]) for d in train_docs)), flush=True)
        train_pairs = build_pairs(train_docs, rng, "train")
        val_pairs = build_pairs(val_docs, random.Random(SEED + 1), "val")
        print("[%s] pairs train %d val %d" % (cond, len(train_pairs), len(val_pairs)),
              flush=True)
        run_condition(cond, train_pairs, val_pairs, device)

    # aggregate
    agg = {}
    for cond in conditions:
        agg[cond] = json.load(open(os.path.join(RES, "re_%s.json" % cond)))
    json.dump(agg, open(os.path.join(RES, "re_all.json"), "w"), indent=1)
    print("RE_ALL_DONE", json.dumps({k: v["f1"] for k, v in agg.items()}), flush=True)


if __name__ == "__main__":
    main()
