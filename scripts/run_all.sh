#!/usr/bin/env bash
# End-to-end reproduction of the Cascade Hunter submission (task 2) and the task-3 fits.
# Needs the dataset (huggingface.co/datasets/omniscale-ai/cascade-hunters, downloaded on first use, or
# CASCADE_HUNTERS_DATA=/path/to/local/copy). Set WORKERS to your number of cores.
set -euo pipefail
WORKERS=${WORKERS:-8}
N_BENCH=${N_BENCH:-100}          # fresh-seed maps per level for validation and calibration (3 levels)

# 0. Blocking checks (fail fast if an assumption of the architecture does not hold on this data)
python -m cascade_hunters.hunt.checks g0 --split test --out results/g0_test.json   # current channel noise-free?
python -m cascade_hunters.hunt.checks g1 --n 3 --out results/g1.json                # operator == generator
python -m cascade_hunters.hunt.checks g2 --n 3 --out results/g2.json                # recovery of known params
python -m cascade_hunters.hunt.checks g3 --pairs w0w1 --n 1 --out results/g3_w0w1.json   # identifiability

# 1. Optional learned proposer (needs torch); skip to run with the physics proposer only
if python -c "import torch" 2>/dev/null && [ "${TRAIN_CNN:-0}" = "1" ]; then
  python -m cascade_hunters.hunt.cnn train --n 200000 --epochs 6 --workers "$WORKERS" --out models/cnn.pt
  CNN="--cnn models/cnn.pt"
else
  CNN=""
fi

# 2. Fresh-seed bench, paired with the baseline; calibrate on one half, evaluate on the other
python -m cascade_hunters.hunt.bench --n "$N_BENCH" --seed 101 --workers "$WORKERS" --out bench/run1 $CNN
python -m cascade_hunters.hunt.bench --calibrate bench/run1 --split_half --save models/calibration.json

# 3. Dev split (has answers) as a sanity check, then the test submission
python -m cascade_hunters.hunt.predict --split dev --out submissions/hunter_dev.csv --workers "$WORKERS" \
       --calibration models/calibration.json $CNN
python -m cascade_hunters.score submissions/hunter_dev.csv
python -m cascade_hunters.hunt.predict --split test --out submissions/hunter_test.csv --workers "$WORKERS" \
       --calibration models/calibration.json $CNN

# 4. Task 3: real samples (fit blind, compare with the measured twist angle afterwards)
python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res --out explore/wong2020_fig1c_low_res
python -m cascade_hunters.hunt.explore oh2021 fig1c --channel didv --out explore/oh2021_fig1c
