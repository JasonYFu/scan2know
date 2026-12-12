# Publication plan (maintainer notes)

Two-phase: **private now, public on acceptance**. Nothing in the KBS / Elsevier
submission requires the code to be on GitHub; the paper's Data availability
statement (Option C) already covers the review period with the anonymised
archive. Public release exists to make the work citable and the numbers
checkable after acceptance.

## Phase 1 — now (private)

```bash
cd repo
git init -b main
git add .
git commit -m "Scan2Know: reference implementation and result files (KBS submission)"
git remote add origin git@github.com:JasonYFu/scan2know.git   # private repo
git push -u origin main
```

Set the repository **private**. Do not add a DOI, do not publish a release.

## Phase 2 — on acceptance

1. Re-check that nothing from the review-only package leaked in:
   `git ls-files | grep -i poc_records` must be empty; `git ls-files` must not
   list any `*.pdf` other than the ones you intend to ship.
2. Tag the frozen version: `git tag -a v1.0-kbs -m "Version of record"` and
   `git push origin v1.0-kbs`.
3. Zenodo: log in with GitHub, enable the repository under *Settings →
   GitHub*, then publish the `v1.0-kbs` archive → DOI (`10.5281/zenodo.XXXXXXX`).
4. Put the DOI into `CITATION.cff` (`doi:` at the top level, plus
   `identifiers:`), commit, and amend the release notes.
5. Update the paper: in *Data availability*, replace "will be deposited in a
   public repository under a persistent DOI" with the real DOI and the repo URL,
   then rebuild the PDF (the source archive must be regenerated as well).
6. Flip the repository to public. GitHub keeps the Zenodo DOI pointing at the
   same tagged snapshot, so the public/private switch does not break it.

## Things that must never go in

* `results/poc_records.json` — 1.9 MB of field text derived from XFUND-zh
  (CC BY-NC-SA 4.0); regenerable with `code/poc_confidence.py`.
* The 27-document institutional corpus and anything scanned from it, including
  de-identified samples (the paper promises these only on reasonable request).
* Server credentials, `~/.ssh` keys, `HF_TOKEN`, absolute home paths of the
  machine the experiments ran on.
* Trained checkpoints (`*.pth`) — 500 MB+ each, and they carry no information
  the scripts do not already contain.
