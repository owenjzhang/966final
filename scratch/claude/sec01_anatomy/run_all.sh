#!/bin/sh
# Regenerates all section-1 outputs (logs/, tables/, figs/). ~10 s.
cd "$(dirname "$0")"
python3 a1_raw_audit.py > logs/a1_raw_audit.txt 2>&1
python3 a2_integrity.py 2>&1 | grep -v Warning > logs/a2_integrity.txt
python3 a3_sequences.py 2>&1 | grep -v Warning > logs/a3_sequences.txt
python3 a4_edge_dip.py > logs/a4_edge_dip.txt 2>&1
python3 f_figures.py > logs/f_figures.txt 2>&1
