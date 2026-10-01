# Business Entity Resolution: Amazon ML Challenge 2026 (team git happens)

For every Source 1 business, find all matching Source 2 and Source 3 records. Pipeline:
load → normalize → multi-pass blocking with a learned stage-0 pruner → pair features → two-stage LightGBM
(pair model, then a context model that compares each pair with the other candidates of the same S1 and of the
same S2/S3 record) → isotonic calibration → per-entity decision that maximises expected F0.5.
The method, the numbers behind each choice and what did not work are in `docs/Documentation.md`.

## Setup
Python 3.11 or newer (the submission was produced with Python 3.14.4 on Windows 11, 20 cores, 24 GB RAM).
```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
python -m pytest tests -q
```
Put the unzipped starter kit at `data/raw/student_resource/` (it contains `dataset/` and `utils/`).
No external data, web lookups or pretrained models are used; all libraries are MIT/BSD/Apache licensed.

## Reproduce the final submission
```
bash scripts/run_final.sh v6s2
```
About 12 hours on the machine above (blocking dominates). Steps: build the stage-0 pruner on a 33% slice
of train; train the stage-1 models on the first candidate set (per-S1 cap 100); re-block train and test
with the wider final settings (cap 250, 25 pairs kept per S1 before the top-10 per S1 / top-3 per record cut);
add the empty-address exact-name twins of same-source candidates; refit stage 2 with the sibling-evidence
context on the final train pairs; predict test (the same run also writes `output/test_v6s2_blend`, the average
of the refit stage 2 and the original one). Stage 1 also acts as the last candidate filter
(pairs with probability below 0.01 are dropped), so `candidate_pairs.tsv` lists exactly the pairs stage 2
scored. Outputs: `output/test_v6s2/matching_results.tsv` and `candidate_pairs.tsv`, checked with the official
`utils/validate_submission.py`. `bash scripts/run_final.sh v6` gives the variant without the stage-2 refit.

Single stages can be run on their own, e.g. `python -m ber.normalize --split train`,
`python -m ber.blocking --split test`, `python -m ber.features --split train`,
`python -m ber.pipeline train --split train --tag <name>`, `python -m ber.pipeline predict --split test --tag <name>`.
Every stage caches its output in `data/interim/` and logs time and memory to `experiments/results.jsonl`.

## Layout
- `src/ber/` pipeline code, one module per stage: `io_utils` (load/write), `normalize`, `translit`
  (Indic-script transliteration and phonetic keys), `blocking`, `pruner` (stage-0 candidate pruner),
  `features`, `model` (two-stage model, calibration, context features), `decide`, `evaluate` (metric),
  `split` (folds), `pipeline` (CLI)
- `scripts/` reproduction scripts (`run_final.sh`), packaging and the analysis scripts used in the write-up
- `tests/` metric, decision, blocking, feature, model and synthetic end-to-end tests
- `experiments/LOG.md` every experiment and leaderboard submission with its numbers
