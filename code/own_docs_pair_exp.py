#!/usr/bin/env python3
"""Paired experiment on own teaching documents: clean digital PDF vs simulated scan.

For each of the 27 PDFs, render a clean page image, then create 3 degraded
variants (light blur, medium noise+blur, heavy noise+blur+contrast) to simulate
scanning. Run RapidOCR on all 4 variants and measure:
  - per-document confidence mean / saturation rate
  - confidence dispersion across documents
  - whether heavy degradation reproduces the saturation anomaly seen in XFUN-zh

This provides the "digital original vs scanned" paired evidence the paper needs.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

PDF_DIR = "/mount-data/scan2know/data/own_pdf"
OUT = "/mount-data/scan2know/results/own_pair_exp.json"
MAX_PAGES = 1


def render(pdf_path, scale=2.0):
    pdf = pdfium.PdfDocument(pdf_path)
    out = []
    for i in range(min(len(pdf), MAX_PAGES)):
        pil = pdf[i].render(scale=scale).to_pil()
        out.append(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
    return out


def degrade(img, level):
    if level == 0:
        return img
    rnd = np.random.RandomState(42 + level)
    out = img.copy()
    if level >= 1:
        out = cv2.GaussianBlur(out, (3, 3), 0.6)
    if level >= 2:
        noise = rnd.normal(0, 12, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if level >= 3:
        noise = rnd.normal(0, 22, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w/2, h/2), 0.6, 1.0)
        out = cv2.warpAffine(out, m, (w, h), borderValue=(255, 255, 255))
        out = cv2.convertScaleAbs(out, alpha=0.82, beta=-10)
    return out


def main():
    pdfs = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf"))
    print("pdfs=%d" % len(pdfs))
    engine = RapidOCR()
    t0 = time.time()
    results = []
    for pi, name in enumerate(pdfs):
        imgs = render(os.path.join(PDF_DIR, name))
        if not imgs:
            continue
        base = imgs[0]
        rec = {"file": name, "variants": {}}
        for level in range(4):
            im = degrade(base, level)
            result, _ = engine(im)
            scores = [float(s) for _, _, s in result] if result else []
            if not scores:
                rec["variants"][str(level)] = None
                continue
            arr = np.asarray(scores)
            rec["variants"][str(level)] = {
                "n_lines": len(scores),
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std()), 4),
                "p10": round(float(np.percentile(arr, 10)), 4),
                "median": round(float(np.median(arr)), 4),
                "sat_rate": round(float((arr > 0.99).mean()), 4),
                "low_rate": round(float((arr < 0.7).mean()), 4),
            }
        results.append(rec)
        if (pi + 1) % 5 == 0:
            print("processed %d/%d" % (pi + 1, len(pdfs)), flush=True)

    print("\n=== PAIRED EXPERIMENT SUMMARY ===")
    print("docs=%d elapsed=%.1fs" % (len(results), time.time() - t0))
    labels = {0: "clean", 1: "light", 2: "medium", 3: "heavy"}
    for lv in range(4):
        vals = [r["variants"][str(lv)] for r in results if r["variants"].get(str(lv))]
        if not vals:
            continue
        means = [v["mean"] for v in vals]
        sats = [v["sat_rate"] for v in vals]
        lows = [v["low_rate"] for v in vals]
        print("%-7s docs=%2d conf_mean=%.3f [%.3f-%.3f] sat=%.3f low_conf=%.3f" %
              (labels[lv], len(vals), sum(means)/len(means), min(means), max(means),
               sum(sats)/len(sats), sum(lows)/len(lows)))

    print("\n=== SATURATION ANOMALY CHECK ===")
    clean_sat = [r["variants"]["0"]["sat_rate"] for r in results if r["variants"].get("0")]
    heavy_sat = [r["variants"]["3"]["sat_rate"] for r in results if r["variants"].get("3")]
    if clean_sat and heavy_sat:
        print("docs with sat>=0.5: clean=%d heavy=%d" %
              (sum(1 for s in clean_sat if s >= 0.5), sum(1 for s in heavy_sat if s >= 0.5)))
        print("mean saturation: clean=%.3f heavy=%.3f (delta=%+.3f)" %
              (sum(clean_sat)/len(clean_sat), sum(heavy_sat)/len(heavy_sat),
               sum(heavy_sat)/len(heavy_sat) - sum(clean_sat)/len(clean_sat)))

    json.dump({"n_docs": len(results), "elapsed_s": round(time.time()-t0, 1),
               "results": results}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
