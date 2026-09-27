#!/usr/bin/env bash
# Reproduces the final submission end to end (Linux, or Git Bash on Windows), from the repo root or anywhere:
#   bash scripts/run_final.sh [v6s2|v6]
#     v6s2 (default): stage-1 models from runA, stage 2 refit on the v6 candidate pairs with sibling evidence
#     v6:             the runA model as trained (stage 1 and stage 2), scored on the v6 candidate pairs
# About 12 hours on a 20-core / 24 GB laptop (blocking dominates). Needs the starter kit at data/raw/student_resource/.
# Outputs: output/test_<v6s2|v6>/matching_results.tsv and candidate_pairs.tsv, checked by the official validator.
#
# Why two blocking configurations: the stage-1 models (runA) were trained on the v5 candidate set (per-S1 cap 100,
# pruner keep 15). The final candidates use a wider cheap-score cap (250) and keep 25 pairs per S1 before the same
# top-10 per S1 / top-3 per record cut, which raised fold-0 pair recall from 0.954 to 0.959 with fewer pairs.
set -euo pipefail
cd "$(dirname "$0")/.."
FINAL=${1:-v6s2}
P=.venv/bin/python; [ -x "$P" ] || P=.venv/Scripts/python
T="$P scripts/timed.py"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
mkdir -p data/logs
L=data/logs/final_$FINAL
step() { echo "$(date '+%H:%M:%S') $*" | tee -a "$L.status"; }
step "start final=$FINAL commit=$(git rev-parse --short HEAD)"

[ -f data/interim/train_records.parquet ] || $P -m ber.io_utils build --split train
[ -f data/interim/test_records.parquet ] || $P -m ber.io_utils build --split test
[ -f data/interim/mid_records.parquet ] || $P -m ber.split midpack

step "1/4 stage-0 pruner: mid pack blocked with cap 100 and no pruner"
$T ber.normalize --split mid > "$L.mid_norm.log" 2>&1
BER_BLOCK_KW='{"top_k": 100, "tfidf_top_k": 5, "name_tfidf_top_k": 5}' $T ber.blocking --split mid > "$L.mid_block.log" 2>&1
$T ber.pruner train --split mid --tag stage0_v5 > "$L.pruner.log" 2>&1

export BER_PRUNER_TAG=stage0_v5 BER_PRUNER_INLINE=1 BER_PRUNER_K=10 BER_PRUNER_M=3
step "2/4 runA: v5 train candidates (cap 100, keep 15), features, two-stage model (stage-1 learning rate 0.08)"
BER_BLOCK_KW='{"top_k": 100, "tfidf_top_k": 5, "name_tfidf_top_k": 5}' BER_PRUNER_INLINE_KEEP=15 BER_STAGE1_LR=0.08 \
  $T ber.pipeline train --split train --tag runA --redo norm --sample 1.0 > "$L.runA.log" 2>&1

export BER_BLOCK_KW='{"top_k": 250, "tfidf_top_k": 5, "name_tfidf_top_k": 5}' BER_PRUNER_INLINE_KEEP=25
step "3/4 v6 train candidates (cap 250, keep 25) and the final model"
# v6s2's stage 2 also uses the sibling-evidence context (model.sibling_evidence); set for train and predict
[ "$FINAL" = v6s2 ] && export BER_CTX_V2=1
if [ "$FINAL" = v6s2 ]; then
  BER_STAGE1_FROM=runA $T ber.pipeline train --split train --tag v6s2 --redo norm --sample 1.0 > "$L.train.log" 2>&1
else
  mkdir -p data/models/v6 && cp data/models/runA/*.json data/models/runA/stage*.txt data/models/v6/
fi

step "4/4 v6 test candidates, predict with the stage-1 candidate trim (p >= 0.01), validate"
BER_CAND_TRIM=0.01 $T ber.pipeline predict --split test --tag "$FINAL" --redo norm > "$L.predict.log" 2>&1
step "done"
grep -hE "blocking \(val\)|^best|reused model|\[timed\]" "$L.runA.log" "$L.train.log" 2>/dev/null | tee -a "$L.status"
grep -hE "candidate trim|recipe|validator: |\[timed\]" "$L.predict.log" | tee -a "$L.status"
