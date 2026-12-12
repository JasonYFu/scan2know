#!/usr/bin/env python3
"""P0 minimal POC: does OCR confidence separate correct from erroneous extracted fields?

Core hypothesis of Scan2Know: if OCR confidence cannot discriminate field-level
extraction errors (AUROC <= 0.65), the knowledge-graph confidence injection idea
has no foundation and must be revised.

Usage: python poc_confidence.py [n_docs] [subset]
"""
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

DATA_DIR = "/mount-data/scan2know/data"
OUT_DIR = "/mount-data/scan2know/results"


def norm_text(t):
    """Normalize text: strip whitespace, map fullwidth to halfwidth."""
    t = re.sub(r"\s+", "", str(t))
    out = []
    for ch in t:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:
            out.append(chr(o - 0xFEE0))
        elif o == 0x3000:
            out.append("")
        else:
            out.append(ch)
    return "".join(out)


def edit_distance(a, b):
    """Levenshtein distance."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gt, pred):
    if not gt:
        return 0.0 if not pred else 1.0
    return min(edit_distance(gt, pred) / len(gt), 1.0)


def box_xyxy(box):
    arr = np.asarray(box, dtype=float)
    if arr.shape == (4, 2):
        return [arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()]
    return [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def auc_score(scores, labels):
    """Mann-Whitney U based AUROC, tie-aware. labels: 1=correct, 0=error."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan"), len(pos), len(neg)
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and abs(pairs[j][0] - pairs[i][0]) < 1e-12:
            j += 1
        r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = r
        i = j
    rank_sum = sum(ranks[k] for k in range(len(pairs)) if pairs[k][1] == 1)
    u = rank_sum - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg)), len(pos), len(neg)


def main():
    n_docs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    label_thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.20

    ann = json.load(open(os.path.join(DATA_DIR, "zh.train.json"), encoding="utf-8"))
    docs = ann["documents"][:n_docs]
    engine = RapidOCR()

    records = []
    t0 = time.time()
    for di, doc in enumerate(docs):
        doc_id = str(doc["id"])
        img_name = doc_id if doc_id.endswith(".jpg") else doc_id + ".jpg"
        img_path = os.path.join(DATA_DIR, "zh_train", img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(DATA_DIR, "zh_train", "zh_train_%s.jpg" % doc_id)
        img = cv2.imread(img_path)
        if img is None:
            print("MISSING", img_path, file=sys.stderr)
            continue
        result, _ = engine(img)
        ocr_items = []
        if result:
            for box, text, score in result:
                ocr_items.append({"box": box_xyxy(box), "text": str(text), "score": float(score)})

        for field in doc.get("document", []):
            words = field.get("words", [])
            if not words:
                continue
            gt_text = norm_text(field.get("text", ""))
            if not gt_text:
                continue

            matched = {}
            for w in words:
                wb = box_xyxy(w["box"])
                best_i, best_s = None, 0.0
                for oi, o in enumerate(ocr_items):
                    s = iou(wb, o["box"])
                    if s > best_s:
                        best_s, best_i = s, oi
                if best_i is not None and best_s >= 0.10:
                    matched[best_i] = max(matched.get(best_i, 0.0), best_s)

            if not matched:
                continue
            hits = [ocr_items[i] for i in sorted(matched, key=lambda i: ocr_items[i]["box"][0])]
            pred_text = norm_text("".join(h["text"] for h in hits))
            e = cer(gt_text, pred_text)
            correct = 1 if e <= label_thr else 0
            scores = [h["score"] for h in hits]
            records.append({
                "doc": doc["id"],
                "field_text": field.get("text", ""),
                "pred_text": pred_text,
                "cer": round(e, 4),
                "correct": correct,
                "n_hits": len(hits),
                "conf_min": round(min(scores), 4),
                "conf_mean": round(float(np.mean(scores)), 4),
                "conf_geo": round(math.exp(float(np.mean(np.log(np.clip(scores, 1e-6, 1))))), 4),
                "conf_worst3": round(float(np.mean(sorted(scores)[:min(3, len(scores))])), 4),
            })
        if (di + 1) % 10 == 0:
            print("processed %d/%d docs, %d fields" % (di + 1, len(docs), len(records)), flush=True)

    elapsed = time.time() - t0
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "poc_records.json")
    json.dump({"meta": {"n_docs": len(docs), "elapsed_s": round(elapsed, 1),
                        "label_thr": label_thr}, "records": records},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== POC RESULT ===")
    print("docs=%d fields=%d elapsed=%.1fs" % (len(docs), len(records), elapsed))
    for key in ["conf_min", "conf_mean", "conf_geo", "conf_worst3"]:
        a, np_, nn_ = auc_score([r[key] for r in records], [r["correct"] for r in records])
        print("AUROC %-12s = %.4f   (correct=%d error=%d)" % (key, a, np_, nn_))
    err_rate = sum(1 - r["correct"] for r in records) / max(len(records), 1)
    print("error field rate = %.3f" % err_rate)
    print("saved", out_path)


if __name__ == "__main__":
    main()
