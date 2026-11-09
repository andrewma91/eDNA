#!/bin/bash
# runs everything
# usage: bash run_all.sh
set -e
cd "$(dirname "$0")/src"

echo "harmonizing raw data"
python3 harmonize_data.py

echo
echo "training + validating pooled cross experiment model"
python3 trainPooledModel.py
echo
echo "standalone per-dataset models (Dolphin, Jo Tanks, Streams)"
python3 standalone_models.py
echo
echo "carp/warming elapsed time model + cross species test"
python3 carp_warming.py
echo
echo "two panel diagnostic plots (observed | predicted with CI)"
python3 plots.py
echo
python3 savemodels.py
echo; echo "raw vs normalized"
python3 raw_vs_normalized.py
echo; echo "pooled figs"
python3 pooled_figures.py
echo; echo "dolphin detection rule sensitivity"
python3 dolphin_sensitivity.py
echo; echo "workflow figure"
python3 workflow_figure.py
echo; echo "Done. results: ../output/   figures: ../figures/   saved models: ../output/models/"
