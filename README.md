# Business Entity Resolution: Amazon ML Challenge 2026

For every Source 1 business, find all matching Source 2 and Source 3 records. Pipeline: load → normalize →
multi-pass blocking → pair features → LightGBM → decision layer (threshold / one-to-one / expected-F0.5).
Team context, rules and module contracts: see [AGENTS.md](AGENTS.md).

## Setup
Python 3.11 or newer (lead machine uses 3.14; exact version pinned in the final README).
```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
python -m pytest tests -q
```
Put the unzipped starter kit at `data/raw/student_resource/` (it contains `dataset/` and `utils/`),
or put the dev pack files in `data/interim/`.

## Reproduce the submission end to end
```
python -m ber.io_utils build --split train
python -m ber.io_utils build --split test
python -m ber.pipeline train --split train --tag final
python -m ber.pipeline predict --split test --tag final
```
Outputs land in `output/test_final/` (`matching_results.tsv`, `candidate_pairs.tsv`) and are checked with
the official `utils/validate_submission.py`.

## Layout
- `src/ber/` all pipeline code, one module per stage (see AGENTS.md for owners and contracts)
- `scripts/` one-off analysis scripts
- `tests/` metric, decision and synthetic end-to-end tests
- `experiments/LOG.md` experiment and submission history
