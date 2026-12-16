#!/usr/bin/env bash
# Task 3: real samples, blind (the measured twist angle is read only afterwards), and the IPT vs QMC solver bias.
# dI/dV channel, flat-band columns only (|nu| <= 3.9 under the authors' calibration), |bias| <= 60 mV.
set -euo pipefail
WORKERS=${WORKERS:-8}
python -m cascade_hunters.hunt.task3 features --out explore/qmc_features.json
python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res  --channel didv --emax 60 --workers "$WORKERS" --out explore/wong2020_fig1c_low_res
python -m cascade_hunters.hunt.explore wong2020 fig1c_high_res --channel didv --emax 60 --workers "$WORKERS" --out explore/wong2020_fig1c_high_res
python -m cascade_hunters.hunt.explore oh2021 fig1c --channel didv --workers "$WORKERS" --out explore/oh2021_fig1c
python -m cascade_hunters.hunt.explore oh2021 fig1d --channel didv --workers "$WORKERS" --out explore/oh2021_fig1d
python -m cascade_hunters.hunt.task3 blind --n 8 --workers "$WORKERS" --out explore/qmc_blind.json
