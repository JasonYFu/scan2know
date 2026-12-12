# Licence of the result files

`code/` is MIT (see `LICENSE`). Everything in `results/` — the experiment JSON
files, plus `code/figdata.json` — is released under
**Creative Commons Attribution 4.0 International (CC BY 4.0)**
<https://creativecommons.org/licenses/by/4.0/>.

You may copy, redistribute and build on these numbers, including commercially,
provided you cite the paper:

> Fu Yu, Cao Ting. *Scan2Know: Confidence-Aware Knowledge Curation from Chinese
> Scanned Documents for Auditable Domain LLM Fine-tuning.* Submitted to
> Knowledge-Based Systems, 2026.

## What these files contain

Aggregate and per-document statistics only: AUROC values, ECE, bootstrap
confidence intervals, per-document scores and saturation strata, precision and
F1 at fixed budgets, and the aggregate outcome of the institutional case study
(`own_pair_exp.json`). No document text, no form fields and no personal data
from any corpus appear in `results/`.

## Third-party data

The experiments consume **XFUND-zh** (Microsoft LayoutXLM release), distributed
under **CC BY-NC-SA 4.0**. That dataset is not redistributed here.

`results/poc_records.json` — which does carry short field-level text snippets
from XFUND-zh — is deliberately excluded from this repository. If you run
`code/poc_confidence.py` you will regenerate it locally; the resulting file is a
derivative of XFUND-zh and stays under CC BY-NC-SA 4.0, not CC BY 4.0. It must
carry attribution to the XFUND release and may not be used commercially.

The 27-document teaching-design corpus used in the case study is institutional
and cannot be redistributed.
