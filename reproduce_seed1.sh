#!/bin/bash
# Reproduce the seed-1 reference table on the bundled ACM data.
set -e
for cell in "acm han" "acm hdmi"; do
  set -- $cell
  echo "=== $1/$2 ==="
  python3 run.py --dataset "$1" --backbone "$2" --seed 1 --ratio 0.1 --out runs_seed1
done

# DBLP and Amazon: place their processed data under data/processed/<name>/,
# then run the same command with --dataset dblp|amazon.
