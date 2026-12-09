#!/bin/bash
set -e
for cell in "acm han" "acm hdmi"; do
  set -- $cell
  echo "=== $1/$2 ==="
  python3 run.py --dataset "$1" --backbone "$2" --seed 0 --ratio 0.1 --out runs_seed0
done
