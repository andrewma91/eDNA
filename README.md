# to do - update output folder

# eDNA [NAME]
Predicting environmental DNA (eDNA) decay and time passed since release, using data from four independent eDNA decay experiments.

## What this repo does

Four published eDNA decay datasets (different species, labs, temperatures, and measured covariates) are harmonized into a common format, then modeled two ways:
### ADD TWO WAYS
---
## Repo structure

```
data/                       raw data, as downloaded from each paper's supplement
  dolphin/                  Brandão-Dias et al., Scientific Reports
  carp_warming/             Snyder et al., Dryad
  jo_tanks/                 Jo et al. 2019, Ecology and Evolution
  streams/                  Brandão-Dias et al., Environmental DNA
src/                        all analysis code, run in order (provided in run_all.sh)
  01_harmonize_data.py
  02_train_pooled_model.py
  03_standalone_models.py
  04_carp_warming_time_model.py
  05_diagnostic_plots.py
output/                     created automatically. All results (CSVs, trained model) land here
figures/                    created automatically. All plots land here
run_all.sh                  runs all 5 steps in order
requirements.txt
```

## How to run this

```bash
git clone https://github.com/andrewma91/edna
cd edna
pip install -r requirements.txt
bash run_all.sh
```

(If pip complains about an "externally managed environment," use `pip install -r requirements.txt --break-system-packages` instead.)

### Running steps individually

Each script in `src/` can also be run on its own. For example:
```bash
cd src
python3 harmonize_data.py
```
Scripts must be run in numbered order the first time, since later scripts read the output of earlier ones (ex. `trainPooledModel.py` reads `output/pooled_4of4.csv`, produced by `harmonize_data.py`).

## What each script does

 - update + add limitations

## Data sources

| Dataset | Citation | Repository |
|---|---|---|
| Dolphin | Brandão-Dias et al., *Scientific Reports* | Nature supplementary materials |
| Carp/Warming | Snyder et al. | Dryad (doi: 10.5061/dryad.2bvq83c2d) |
| Jo Tanks | Jo, Murakami, Yamamoto, Masuda, Minamoto (2019), *Ecology and Evolution* 9(3):1135-1146 | Wiley supplementary materials |
| Streams | Brandão-Dias et al., *Environmental DNA* | Dryad (doi: 10.5061/dryad.nvx0k6f32) |
