#!/bin/bash
# runs everything
# usage: bash run_all.sh
set -e
cd "$(dirname "$0")/src"

echo "1/5: harmonizing raw data"
python3 01_harmonize_data.py

echo
echo "2/5: training + validating pooled cross experiment model"
python3 02_train_pooled_model.py

echo
echo "3/5: standalone per-dataset models (Dolphin, Jo Tanks, Streams)"
python3 03_standalone_models.py

echo
echo "4/5: carp/warming elapsed time model + cross species test"
python3 04_carp_warming_time_model.py

echo
echo "5/5: two panel diagnostic plots (observed | predicted with CI)"
python3 05_diagnostic_plots.py

echo
echo "Done. check ../output/ and ../figures/"
