#!/bin/bash
# usage: run.sh <topics|full|embedding> [extra arguments of grounding_ablation.py]
set -uo pipefail
cd /home/agent/workspace
export PYTHONPATH=backend:backend/src
export THIRD_OPENAI_API_KEY="$(cat ~/.sg-keys/THIRD_OPENAI_API_KEY)" MODAL_TOKEN_ID="$(cat ~/.sg-keys/MODAL_TOKEN_ID)" MODAL_TOKEN_SECRET="$(cat ~/.sg-keys/MODAL_TOKEN_SECRET)"
backend/.venv/bin/python -u backend/tests/tutor/rqa/grounding_ablation.py "$@" \
  --approved-paid-run --key-env THIRD_OPENAI_API_KEY
echo "exit $?"
