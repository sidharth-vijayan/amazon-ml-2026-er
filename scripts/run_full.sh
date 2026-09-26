#!/usr/bin/env bash
# One-command full experiment (Linux or Git Bash on Windows), from the repo root or anywhere:
#   bash scripts/run_full.sh <tag> [sample]
# Optional: BER_BLOCK_KW='{"top_k": 40, "tfidf_top_k": 5, "name_tfidf_top_k": 5}' to change blocking settings.
# Steps: build records if missing -> mid pack -> normalize+block mid -> train the stage-0 pruner on mid (tag)
#        -> full train (validation F0.5 on fold 0) -> test predict + official validator.
# Logs: data/logs/<tag>.*.log; summary lines are appended to experiments/results.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${1:?usage: run_full.sh <tag> [sample]}
SAMPLE=${2:-0.6}
P=.venv/bin/python; [ -x "$P" ] || P=.venv/Scripts/python
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
mkdir -p data/logs
L=data/logs/$TAG
step() { echo "$(date '+%H:%M:%S') $*" | tee -a "$L.status"; }

step "start tag=$TAG sample=$SAMPLE block_kw=${BER_BLOCK_KW:-default} commit=$(git rev-parse --short HEAD)"
[ -f data/interim/train_records.parquet ] || $P -m ber.io_utils build --split train > "$L.build.log" 2>&1
[ -f data/interim/test_records.parquet ] || $P -m ber.io_utils build --split test >> "$L.build.log" 2>&1
[ -f data/interim/mid_records.parquet ] || $P -m ber.split midpack >> "$L.build.log" 2>&1
step "mid pack: normalize, block, train pruner"
$P scripts/timed.py ber.normalize --split mid > "$L.mid_norm.log" 2>&1 || { step "FAILED mid normalize"; exit 1; }
$P scripts/timed.py ber.blocking --split mid > "$L.mid_block.log" 2>&1 || { step "FAILED mid blocking"; exit 1; }
$P -m ber.pruner train --split mid --tag "$TAG" > "$L.pruner.log" 2>&1 || { step "FAILED pruner"; exit 1; }
export BER_PRUNER_TAG=$TAG
step "full train"
$P scripts/timed.py ber.pipeline train --split train --tag "$TAG" --redo norm --sample "$SAMPLE" > "$L.train.log" 2>&1 \
  || { step "FAILED train"; exit 1; }
step "test predict"
$P scripts/timed.py ber.pipeline predict --split test --tag "$TAG" --redo norm > "$L.predict.log" 2>&1 \
  || { step "FAILED predict"; exit 1; }
step "done"
grep -hE "blocking \(val\)|^best|\[timed\]" "$L.train.log" | tee -a "$L.status"
grep -hE "recipe|validator: |\[timed\]" "$L.predict.log" | tee -a "$L.status"
