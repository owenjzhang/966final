#!/bin/sh
# regenerate section 11 (order matters)
cd "$(dirname "$0")"
for s in a1_pairs a2_ceiling a2b_decomp a3_crowd_scores a4_trial_resolved a5_ideal a5b_io_check a6_position a7_fixes f1_overlay f2_agreement f3_ceiling f4_trial_resolved f5_scores; do python3 -W ignore $s.py > tables/log_$s.txt || exit 1; done
