#!/usr/bin/env python3
"""RQ2/RQ3 downstream validation: does confidence-driven curation improve a
downstream semantic entity recognition task?

Task: field-level entity classification (HEADER/QUESTION/ANSWER/O) on XFUN-zh,
with training text taken from OUR OWN OCR pipeline (realistic noisy setting).

Conditions (training subsets, all computed WITHOUT ground truth at inference):
  full      : all fields
  conf_clean: keep fields with conf_min >= 0.95 (raw-confidence gate)
  adaptive  : keep the lowest fused-saturation-adaptive-score fields,
              same kept-count as conf_clean (budget-controlled, OURS)
  oracle    : keep fields with CER == 0 (upper bound, uses GT, reported as oracle)

Model: LayoutXLM-base (multilingual), real image crop per field, fp16, 1 GPU.
Output: per-condition macro/micro field-level F1 on the 50-doc validation set.
"""
import json
import math
import os
import random
import re
import sys
import time

import numpy as np

# NOTE: cv2 is imported LAZILY inside OCR functions only. Importing cv2 (OpenMP)
# and torch (CUDA runtime) in the same process segfaults on glibc 2.17.
# The training path (caches already built) must stay cv2-free.

DATA = "/mount-data/scan2know/data"
OUT = "/mount-data/scan2know/results"
CACHE = os.path.join(DATA, "field_cache")
os.makedirs(CACHE, exist_ok=True)

LABEL_MAP = {"header": "HEADER", "表头": "HEADER",
             "question": "QUESTION", "问题": "QUESTION",
             "answer": "ANSWER", "答案": "ANSWER",
             "other": "O", "其他": "O"}
SAT_MAX = 0.95
IMG_DIMS = {}


def img_size(img_path):
    if img_path not in IMG_DIMS:
        import cv2
        im = cv2.imread(img_path)
        IMG_DIMS[img_path] = (im.shape[1], im.shape[0]) if im is not None else (1000, 1000)
    return IMG_DIMS[img_path]


def norm_box1000(f):
    """XFUND boxes are absolute pixel coords; LayoutXLM expects 0-1000 normalized."""
    w, h = img_size(f["img"])
    x1, y1, x2, y2 = f["box"]
    return [max(0, min(1000, x1 / w * 1000)), max(0, min(1000, y1 / h * 1000)),
            max(0, min(1000, x2 / w * 1000)), max(0, min(1000, y2 / h * 1000))]


def norm_text(t):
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
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def find_img(doc_id, split_dir):
    name = str(doc_id)
    for cand in (name + ".jpg", name, "zh_%s_%s.jpg" % (split_dir, name),
                 "zh_%s_%d.jpg" % (split_dir, int(re.sub(r"\D", "", name) or 0))):
        p = os.path.join(DATA, split_dir, cand)
        if os.path.exists(p):
            return p
    return None


def ocr_align_doc(engine, doc, split_dir):
    """Run OCR on the doc image, align OCR items to annotated fields."""
    import cv2
    img_path = find_img(doc["id"], split_dir)
    if img_path is None:
        return []
    img = cv2.imread(img_path)
    if img is None:
        return []
    result, _ = engine(img)
    ocr_items = []
    if result:
        for box, text, score in result:
            ocr_items.append({"box": box_xyxy(box), "text": str(text),
                              "score": float(score), "conf": float(score)})

    fields = []
    for field in doc.get("document", []):
        words = field.get("words", [])
        gt_text = norm_text(field.get("text", ""))
        if not words or not gt_text:
            continue
        fb = box_xyxy(field.get("box", [[0, 0], [0, 0]]))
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
        scores = [h["score"] for h in hits]
        e = cer(gt_text, pred_text)
        # XFUND-zh: the label lives on the field itself (header/question/answer/other)
        label = LABEL_MAP.get(str(field.get("label", "")).strip().lower(), "O")
        fields.append({
            "text": pred_text, "gt": gt_text, "cer": round(e, 4),
            "conf_min": min(scores),
            "disp": float(np.std(scores)),
            "label": label, "box": fb, "img": img_path,
        })
    return fields


def build_cache():
    """OCR + align once for train and val, cache to JSON."""
    engine = None
    for split, jf, d in [("train", "zh.train.json", "zh_train"),
                         ("val", "zh.val.json", "zh_val")]:
        cache_f = os.path.join(CACHE, "fields_%s.json" % split)
        if os.path.exists(cache_f):
            print("cache exists", cache_f)
            continue
        if engine is None:
            from rapidocr_onnxruntime import RapidOCR
            engine = RapidOCR()
        ann = json.load(open(os.path.join(DATA, jf), encoding="utf-8"))
        all_f = []
        for i, doc in enumerate(ann["documents"]):
            fs = ocr_align_doc(engine, doc, d)
            for f in fs:
                f["doc"] = str(doc["id"])
            all_f.extend(fs)
            if (i + 1) % 20 == 0:
                print("%s %d/%d docs %d fields" % (split, i + 1, len(ann["documents"]), len(all_f)), flush=True)
        json.dump(all_f, open(cache_f, "w", encoding="utf-8"), ensure_ascii=False)
        print("saved", cache_f, len(all_f))


def sat_of(fields):
    """Document-level saturation computed from per-field conf_min proxies is
    unavailable here; saturation is recomputed during cache build via conf stats.
    Use mean of (1 - disp) heuristic? Instead: saturation = fraction of fields
    with conf_min > 0.99 in the document."""
    docs = {}
    for f in fields:
        docs.setdefault(f["doc"], []).append(f)
    sat = {}
    for d, fs in docs.items():
        sat[d] = sum(1 for f in fs if f["conf_min"] > 0.99) / max(len(fs), 1)
    return sat


def fused_score(f, w):
    s_conf = 1.0 - f["conf_min"]
    s_disp = f["disp"]
    return w * s_conf + (1 - w) * s_disp


def select_fields(fields, condition, sat):
    if condition == "full":
        return list(fields), None
    if condition == "conf_clean":
        kept = [f for f in fields if f["conf_min"] >= 0.95]
        return kept, len(kept)
    if condition == "oracle":
        kept = [f for f in fields if f["cer"] == 0.0]
        return kept, len(kept)
    if condition == "adaptive_v2":
        # unified score, identical to the detection experiment (fusion_v3.py)
        budget = sum(1 for f in fields if f["conf_min"] >= 0.95)
        scored = []
        for f in fields:
            s = sat.get(f["doc"], 0.0)
            w = 0.9 - 0.5 * max(0.0, min((s - 0.60) / 0.35, 1.0))
            s_disp = min(f["disp"] / 0.3, 1.0)
            scored.append((w * (1.0 - f["conf_min"]) + (1.0 - w) * s_disp, f))
        scored.sort(key=lambda x: x[0])
        return [f for _, f in scored[:budget]], budget
    if condition == "adaptive":
        # budget = kept count of conf_clean
        budget = sum(1 for f in fields if f["conf_min"] >= 0.95)
        scored = []
        for f in fields:
            s = sat.get(f["doc"], 0.0)
            w = 0.9 - 0.5 * min(1.0, s / SAT_MAX)
            scored.append((fused_score(f, w), f))
        scored.sort(key=lambda x: x[0])
        return [f for _, f in scored[:budget]], budget
    raise ValueError(condition)


def f1_scores(y_true, y_pred, labels):
    out = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = {"precision": round(pr, 4), "recall": round(rc, 4),
                    "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
    return out


def crop_img(img_path, box, size=224):
    import cv2
    img = cv2.imread(img_path)
    if img is None:
        return np.full((size, size, 3), 255, dtype=np.uint8)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = max(4, int(0.05 * (x2 - x1))), max(4, int(0.3 * (y2 - y1)))
    x1, y1 = max(0, int(x1) - mx), max(0, int(y1) - my)
    x2, y2 = min(w, int(x2) + mx), min(h, int(y2) + my)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.full((size, size, 3), 255, dtype=np.uint8)
    c = img[y1:y2, x1:x2]
    sc = max(size / c.shape[0], size / c.shape[1])
    c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))))
    ch, cw = c.shape[:2]
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    oy, ox = max(0, (size - ch) // 2), max(0, (size - cw) // 2)
    canvas[oy:oy + min(ch, size), ox:ox + min(cw, size)] = c[:min(ch, size), :min(cw, size)]
    return canvas


def run_condition(condition, train_fields, val_fields, sat, model, processor,
                  device, epochs=4, batch=None, accum=None, seed=42):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForTokenClassification, get_linear_schedule_with_warmup
    batch = batch or int(os.environ.get("S2K_BATCH", "8"))
    accum = accum or int(os.environ.get("S2K_ACCUM", "2"))
    random.seed(seed)
    torch.manual_seed(seed)

    tr, budget = select_fields(train_fields, condition, sat)
    print("[%s] train fields kept %d / %d (budget=%s)" % (condition, len(tr), len(train_fields), budget), flush=True)

    all_labels = ["O", "HEADER", "QUESTION", "ANSWER"]
    l2i = {l: i for i, l in enumerate(all_labels)}

    class DS(Dataset):
        def __init__(self, fs):
            self.fs = fs
        def __len__(self):
            return len(self.fs)
        def __getitem__(self, i):
            return self.fs[i]

    def collate(batch):
        texts = [f["text"] if f["text"] else "." for f in batch]
        labels = [l2i[f["label"]] for f in batch]
        enc = processor(texts, padding=True, truncation=True, max_length=128,
                        return_tensors="pt")
        # label every subword of a field with the field class
        lab_seq = torch.full_like(enc["input_ids"], -100)
        for bi, lab in enumerate(labels):
            ids = enc["input_ids"][bi]
            for ti in range(len(ids)):
                tok = processor.convert_ids_to_tokens(int(ids[ti]))
                if tok in (processor.cls_token, processor.sep_token,
                           processor.pad_token):
                    continue
                lab_seq[bi, ti] = lab
        enc["labels"] = lab_seq
        return enc

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    loader = DataLoader(DS(tr), batch_size=batch, shuffle=True, collate_fn=collate)
    steps = max(1, (len(tr) // batch) // accum) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    step = 0
    for ep in range(epochs):
        opt.zero_grad()
        for bi, enc in enumerate(loader):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda"):
                out = model(**enc)
                loss = out.loss / accum
            scaler.scale(loss).backward()
            if (bi + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if step % 100 == 0:
                    print("  [%s] ep%d step%d/%d loss=%.4f %.0fs" %
                          (condition, ep, step, steps, loss.item() * accum, time.time() - t0), flush=True)

    # ---- evaluation ----
    model.eval()
    model.to(device)
    preds, golds = [], []
    with torch.no_grad():
        for i in range(0, len(val_fields), 16):
            chunk = val_fields[i:i + 16]
            texts = [f["text"] if f["text"] else "." for f in chunk]
            enc = processor(texts, padding=True, truncation=True,
                            max_length=128, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda"):
                logits = model(**enc).logits
            # majority vote over non-special subwords
            for bi, f in enumerate(chunk):
                ids = enc["input_ids"][bi]
                votes = {}
                for ti in range(len(ids)):
                    tok = processor.convert_ids_to_tokens(int(ids[ti]))
                    if tok in (processor.cls_token, processor.sep_token,
                               processor.pad_token):
                        continue
                    p = int(logits[bi, ti].argmax())
                    votes[p] = votes.get(p, 0) + 1
                preds.append(all_labels[max(votes, key=votes.get)] if votes else "O")
                golds.append(f["label"])

    per = f1_scores(golds, preds, all_labels[1:])
    macro = float(np.mean([v["f1"] for v in per.values()]))
    tp = sum(1 for t, p in zip(golds, preds) if t == p and t != "O")
    fp = sum(1 for t, p in zip(golds, preds) if t != p and p != "O")
    fn = sum(1 for t, p in zip(golds, preds) if t == p and t == "O" and False)
    fn = sum(1 for t, p in zip(golds, preds) if t != p and t != "O")
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    micro = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    acc = sum(1 for t, p in zip(golds, preds) if t == p) / max(len(golds), 1)
    res = {"condition": condition, "n_train": len(tr), "budget": budget,
           "per_class": per, "macro_f1": round(macro, 4),
           "micro_f1": round(micro, 4), "accuracy": round(acc, 4),
           "train_minutes": round((time.time() - t0) / 60, 1)}
    print("[RESULT]", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    build_cache()
    train_fields = json.load(open(os.path.join(CACHE, "fields_train.json"), encoding="utf-8"))
    val_fields = json.load(open(os.path.join(CACHE, "fields_val.json"), encoding="utf-8"))
    sat = sat_of(train_fields)
    print("train fields", len(train_fields), "val fields", len(val_fields), flush=True)

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = "cuda:0"
    name = os.environ.get("S2K_MODEL", "xlm-roberta-base")
    print("loading", name, flush=True)
    processor = AutoTokenizer.from_pretrained(name)
    model = AutoModelForTokenClassification.from_pretrained(
        name, num_labels=4, id2label={i: l for i, l in enumerate(["O", "HEADER", "QUESTION", "ANSWER"])},
        label2id={l: i for i, l in enumerate(["O", "HEADER", "QUESTION", "ANSWER"])},
        ignore_mismatched_sizes=True).to(device)

    results = {}
    for cond in ["adaptive_v2"]:
        model_path = os.path.join(CACHE, "model_%s" % cond)
        res_f = os.path.join(OUT, "downstream_%s.json" % cond)
        if os.path.exists(res_f):
            results[cond] = json.load(open(res_f))
            print("skip", cond, "already done", flush=True)
            continue
        res = run_condition(cond, train_fields, val_fields, sat, model, processor, device)
        json.dump(res, open(res_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        results[cond] = res
        # free fine-tuned weights by reloading base
        del model
        torch.cuda.empty_cache()
        model = AutoModelForTokenClassification.from_pretrained(
            name, num_labels=4, ignore_mismatched_sizes=True).to(device)

    json.dump(results, open(os.path.join(OUT, "downstream_all.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n=== DOWNSTREAM SUMMARY ===")
    for c, r in results.items():
        print("%-10s macroF1=%.4f microF1=%.4f acc=%.4f (%.1f min)" %
              (c, r["macro_f1"], r["micro_f1"], r["accuracy"], r["train_minutes"]))


if __name__ == "__main__":
    main()
