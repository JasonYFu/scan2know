#!/usr/bin/env python3
"""Scan user's own scanned documents (PDF or images) through OCR and check
whether the document-level confidence dispersion observed in XFUN-zh replicates.

This script is intentionally generic: point it at any directory of scanned
teaching-design documents. It does NOT modify source files.

Usage:
  python own_docs_scan.py <input_dir> [max_docs]
  python own_docs_scan.py /mount-data/scan2know/data/own_teaching 27
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

OUT = "/mount-data/scan2know/results/own_docs_scan.json"


def list_files(d, max_docs):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pdf")
    files = []
    for root, _, names in os.walk(d):
        for n in sorted(names):
            if n.lower().endswith(exts):
                files.append(os.path.join(root, n))
    return files[:max_docs]


def pdf_to_images(path, max_pages=3):
    """Best-effort PDF rendering via pypdfium2 if available, else PyMuPDF."""
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        out = []
        for i in range(min(len(pdf), max_pages)):
            page = pdf[i]
            bitmap = page.render(scale=1.5)
            pil = bitmap.to_pil()
            out.append(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
        return out
    except ImportError:
        pass
    try:
        import fitz
        doc = fitz.open(path)
        out = []
        for i in range(min(len(doc), max_pages)):
            page = doc[i]
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            out.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        return out
    except ImportError:
        return []


def main():
    if len(sys.argv) < 2:
        print("Usage: python own_docs_scan.py <input_dir> [max_docs]")
        return 2
    d = sys.argv[1]
    max_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    files = list_files(d, max_docs)
    if not files:
        print("No image/PDF files found under", d)
        return 1
    engine = RapidOCR()
    t0 = time.time()
    summaries = []
    for fi, f in enumerate(files):
        imgs = []
        if f.lower().endswith(".pdf"):
            imgs = pdf_to_images(f)
        else:
            img = cv2.imread(f)
            if img is not None:
                imgs = [img]
        if not imgs:
            print("SKIP (no render)", os.path.basename(f))
            continue
        all_scores = []
        for img in imgs:
            result, _ = engine(img)
            if result:
                all_scores.extend(float(s) for _, _, s in result)
        if not all_scores:
            print("SKIP (no text)", os.path.basename(f))
            continue
        arr = np.asarray(all_scores)
        summaries.append({
            "file": os.path.basename(f),
            "n_lines": len(all_scores),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "q05": round(float(np.percentile(arr, 5)), 4),
            "q25": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "q75": round(float(np.percentile(arr, 75)), 4),
            "low_conf_ratio": round(float((arr < 0.7).mean()), 4),
        })
        if (fi + 1) % 5 == 0:
            print("processed %d/%d" % (fi + 1, len(files)), flush=True)

    means = [s["mean"] for s in summaries]
    lows = [s["low_conf_ratio"] for s in summaries]
    print("\n=== OWN DOCS CONFIDENCE DISPERSION ===")
    print("docs=%d elapsed=%.1fs" % (len(summaries), time.time() - t0))
    if means:
        print("doc mean confidence: min=%.3f median=%.3f max=%.3f spread=%.3f" %
              (min(means), sorted(means)[len(means) // 2], max(means), max(means) - min(means)))
        print("low-conf(<0.7) ratio: min=%.3f median=%.3f max=%.3f" %
              (min(lows), sorted(lows)[len(lows) // 2], max(lows)))
        print("TOP LOW-CONF DOCS:")
        for s in sorted(summaries, key=lambda x: x["mean"])[:5]:
            print("  %-50s mean=%.3f low=%.3f lines=%d" %
                  (s["file"][:48], s["mean"], s["low_conf_ratio"], s["n_lines"]))
    json.dump({"input_dir": d, "elapsed_s": round(time.time() - t0, 1),
               "docs": summaries}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
