#!/usr/bin/env bash
# The planned main grid, with Nanda et al.'s settings (40,000 full-batch steps each).
# Meant for a GPU, e.g. Colab: bash scripts/main_experiments.sh
#
#   power   p = 7, 11, 13   a^k mod p, the main task
#   product p = 7           a*k mod p, control: same inputs, different rule
#   add     p = 113         (a+b) mod p, reproduction of Nanda et al. (2023)
#
# Three seeds each, so differences between runs can be told apart from noise.
set -euo pipefail

for seed in 0 1 2; do
  for p in 7 11 13; do
    python -m fermat_mi.train --task power --p "$p" --n-digits 4 --seed "$seed"
  done
  python -m fermat_mi.train --task product --p 7 --n-digits 4 --seed "$seed"
  python -m fermat_mi.train --task add --p 113 --seed "$seed"
done
