#!/usr/bin/env bash
# Official MM-UAV Evaluation Toolkit wrapper.
#
# Usage:
#   scripts/run_eval.sh <result_dir>
#
# The MM-UAV-Evaluation-ToolKit is still pinned to a Python 3.7 env upstream,
# so this wrapper only dispatches into it when the external repo is present.
# If the toolkit is missing it exits 0 with a clear message so the ANIMA
# evaluation can fall back to the in-repo compute_metrics() implementation.

set -euo pipefail

RESULT_DIR="${1:-/mnt/artifacts-datai/exports/project_borzoi/results}"
TOOLKIT_DIR="${BORZOI_EVAL_TOOLKIT:-$HOME/repos/MM-UAV-Evaluation-ToolKit}"

if [[ ! -d "$TOOLKIT_DIR" ]]; then
  echo "[borzoi-eval] official toolkit not found at $TOOLKIT_DIR"
  echo "[borzoi-eval] falling back to python -m anima_borzoi.cli --print-summary"
  exit 0
fi

echo "[borzoi-eval] using toolkit: $TOOLKIT_DIR"
echo "[borzoi-eval] result dir: $RESULT_DIR"
pushd "$TOOLKIT_DIR" >/dev/null
python eval.py --result_dir "$RESULT_DIR" || {
  echo "[borzoi-eval] official toolkit returned non-zero"
  popd >/dev/null
  exit 1
}
popd >/dev/null
