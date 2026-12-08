set -e
cd "$(dirname "$0")"
python3 a1_compute.py
python3 a2_analyse.py > work/a2_log.txt
python3 a2b_extra.py > work/a2b_log.txt
python3 a2c_wrongway.py > work/a2c_log.txt
python3 a3_figs.py
