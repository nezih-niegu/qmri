#!/usr/bin/env bash
# Reproduce every result, figure and the visual-abstract video.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
for step in exp_two_spin exp_ghz exp_axon_mri exp_terminals brain_map visual_abstract; do
  echo "== $step"
  python "src/$step.py"
done
