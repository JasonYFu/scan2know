#!/usr/bin/env python3
"""Build OCR-field caches for train/val, then exit."""
import sys
sys.path.insert(0, "/mount-data/scan2know/code")
import downstream_ser as ds

ds.build_cache()
print("CACHE_BUILD_DONE")
