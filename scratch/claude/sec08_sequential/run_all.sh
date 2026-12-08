#!/bin/sh
# Regenerates all tables and figures for section 08 (about 1-2 minutes, single process).
cd "$(dirname "$0")"
for s in s00_sims a01_momentum a02_overshoot a03_outcome_rd a04_coupling a04b_gain_width_check a05_streaks a06_autocorr a06b_stimulus_acf a07_circular a07b_circular_checks a08_blockstart a09_overshoot_check figs; do
  python3 $s.py > /dev/null || exit 1
done
echo done
