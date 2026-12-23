#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
RAW="${DATA_ROOT:-data/XES3G5M}"
WORK="${WORK_DIR:-workspace/xes}"
RUN="${RUN_DIR:-runs/xes}"
DEVICE="${DEVICE:-cpu}"
DENSE_DEVICE="${DENSE_DEVICE:-cpu}"
N="${N_CONTEXTS:-120}"
VAL_N="${VAL_CONTEXTS:-120}"
SEED="${SEED:-42}"
DRAWS="${BOOTSTRAP_DRAWS:-2000}"
mkdir -p "$WORK" "$RUN"
run() { "$PYTHON" -m ktrag.cli "$@"; }
offline() {
  : "${DENSE_MODEL:?Set DENSE_MODEL to a multilingual sentence-transformer repo}"
  : "${DENSE_REVISION:?Set DENSE_REVISION to its exact 40-character commit SHA}"
  run retrieval-eval --data "$WORK" --checkpoint "$WORK/dkt.pt" --out "$RUN/validation_sensitivity.json" \
    --split val --sample-n "$VAL_N" --sensitivity --device "$DEVICE" --seed "$SEED" --draws "$DRAWS"
  local bench=()
  if [[ -n "${BENCHMARK_FILE:-}" ]]; then bench=(--benchmark-file "$BENCHMARK_FILE"); fi
  run kt-eval --data "$WORK" --checkpoint "$WORK/dkt.pt" --out "$RUN/kt_calibration.json" \
    --device "$DEVICE" "${bench[@]}"
  run retrieval-eval --data "$WORK" --checkpoint "$WORK/dkt.pt" --out "$RUN/full_retrieval.json" \
    --device "$DEVICE" --dense-device "$DENSE_DEVICE" --seed "$SEED" --draws "$DRAWS"
}
generate() {
  : "${GEN_API_KEY:?Set GEN_API_KEY}" "${GEN_BASE_URL:?Set GEN_BASE_URL}" \
    "${GEN_MODEL:?Set GEN_MODEL}" "${GEN_FAMILY:?Set GEN_FAMILY}"
  : "${DENSE_MODEL:?Set DENSE_MODEL}" "${DENSE_REVISION:?Set DENSE_REVISION}"
  run run --data "$WORK" --scenarios "$WORK/scenarios.jsonl" --out "$RUN/generated.jsonl" \
    --backend openai_compatible --seed "$SEED" --dense-device "$DENSE_DEVICE" --resume
}
judge() {
  : "${JUDGE_API_KEY:?Set JUDGE_API_KEY}" "${JUDGE_BASE_URL:?Set JUDGE_BASE_URL}" \
    "${JUDGE_MODEL:?Set JUDGE_MODEL}" "${JUDGE_FAMILY:?Set JUDGE_FAMILY}"
  : "${JUDGE2_API_KEY:?Set JUDGE2_API_KEY}" "${JUDGE2_BASE_URL:?Set JUDGE2_BASE_URL}" \
    "${JUDGE2_MODEL:?Set JUDGE2_MODEL}" "${JUDGE2_FAMILY:?Set JUDGE2_FAMILY}"
  "$PYTHON" - <<'PY'
import os
from ktrag.judge import canonical_family,known_family
roles=("GEN","JUDGE","JUDGE2")
families=[canonical_family(os.environ[r+"_FAMILY"]) for r in roles]
if len(set(families))!=3:raise SystemExit("Generator and both judges must be three distinct model families")
for r,f in zip(roles,families):
    known=known_family(os.environ[r+"_MODEL"])
    if known and known!=f:raise SystemExit("Family/model mismatch for "+r)
PY
  run judge --run "$RUN/generated.jsonl" --answers "$WORK/answer_key_EVAL_ONLY.json" \
    --out "$RUN/judge1.jsonl" --role JUDGE --seed "$SEED" --resume
  run judge --run "$RUN/generated.jsonl" --answers "$WORK/answer_key_EVAL_ONLY.json" \
    --out "$RUN/judge2.jsonl" --role JUDGE2 --seed "$SEED" --resume --max-tokens 32768
  run relevance --run "$RUN/generated.jsonl" --out "$RUN/relevance.jsonl" \
    --role JUDGE --seed "$SEED" --resume
}
report() {
  run auto-eval --data "$WORK" --scenarios "$WORK/scenarios.jsonl" \
    --labels "$WORK/eval_labels_PRIVATE.jsonl" --run "$RUN/generated.jsonl" \
    --judge-file "$RUN/judge1.jsonl" --judge2-file "$RUN/judge2.jsonl" \
    --relevance-file "$RUN/relevance.jsonl" --checkpoint "$WORK/dkt.pt" \
    --out "$RUN/metrics.json" --seed "$SEED" --draws "$DRAWS"
  run export --metrics "$RUN/metrics.json" --full-retrieval "$RUN/full_retrieval.json" \
    --sensitivity "$RUN/validation_sensitivity.json" --kt-metrics "$RUN/kt_calibration.json" --out "$RUN/paper_tables.tex"
}
case "${1:-help}" in
  prepare) run prepare --data "$RAW" --out "$WORK" ;;
  train) run train --data "$WORK" --out "$WORK/dkt.pt" --epochs "${EPOCHS:-8}" --device "$DEVICE" --seed "$SEED" ;;
  scenarios) run scenarios --data "$WORK" --checkpoint "$WORK/dkt.pt" --out "$WORK/scenarios.jsonl" \
    --n "$N" --device "$DEVICE" --seed "$SEED" ;;
  offline) offline ;;
  generate) generate ;;
  judge) judge ;;
  report) report ;;
  all)
    bash "$0" prepare; bash "$0" train; bash "$0" scenarios
    offline; generate; judge; report ;;
  *) echo "Usage: bash scripts/real_pipeline.sh {prepare|train|scenarios|offline|generate|judge|report|all}"; exit 2 ;;
esac
