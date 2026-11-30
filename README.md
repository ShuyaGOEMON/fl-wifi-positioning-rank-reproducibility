# fl-wifi-positioning-rank-reproducibility

Training code for the manuscript "Cross-Dataset Reproducibility of Federated Learning Method Rankings in Non-IID Wi-Fi Fingerprint Positioning" (submitted to IEEE Access).

The code simulates federated learning with [Flower](https://flower.ai/) and PyTorch for seven methods (FedAvg, FedAvgM, FedProx, SCAFFOLD, FedAdagrad, FedAdam, and FedYogi) on two Wi-Fi fingerprint datasets, UJIIndoorLoc and SAH1 of the Tampere campus database.

## Contents

| Path | Content |
| --- | --- |
| `src/uji/{Method}_tune.py` | Hyperparameter tuning by Bayesian optimization (Optuna, TPE) on UJIIndoorLoc |
| `src/uji/{Method}_main.py` | Main runs on UJIIndoorLoc (ten seeds, with the tuned hyperparameters written in the script) |
| `src/sah1/{Method}_tune.py`, `{Method}_main.py` | The same two steps on SAH1 |
| `src/sah1/SCAFFOLD_tune_E16.py`, `SCAFFOLD_main_E16.py` | Additional SCAFFOLD runs on SAH1 with 16 local epochs (Appendix C) |

Each script is self-contained and imports no other file in this repository.

The analysis and plotting code and the result files are not included. The per-run metric values are provided as supplementary material of the manuscript.

## Environment

The experiments were run on Linux with Python 3.12.3, PyTorch 2.9.1 (CUDA 12.6), Flower 1.22.0, and Optuna 4.6.0. `requirements.txt` lists all the packages with their versions. PyTorch is the CUDA 12.6 build, so the PyTorch package index must be given:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

## Data

The datasets are not included. Download them and place the files as follows.

| Dataset | Source | Files to place |
| --- | --- | --- |
| UJIIndoorLoc | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | `data/uji/trainingData.csv` |
| SAH1 (Tampere campus database) | [Zenodo, doi:10.5281/zenodo.5174851](https://doi.org/10.5281/zenodo.5174851) | `data/tampere/SAH1/SAH1_training_rss.csv`, `data/tampere/SAH1/SAH1_training_coordinates.csv` |

## Running

Run a script directly from any directory:

```bash
python3 src/uji/FedAvg_tune.py   # tuning
python3 src/uji/FedAvg_main.py   # main runs
```

The scripts `*_main.py` already contain the hyperparameter values used in the manuscript, so the main runs can be reproduced without running the tuning. The scripts `*_tune.py` have the settings (search space, number of trials, and sampler) of the accepted run of each method; the preliminary runs listed in Appendix B of the manuscript used other search spaces.

A script may keep running after it has written its results, because background processes of Ray remain. In that case, stop it with Ctrl+C.

## Outputs

- The scripts write CSV files (and, for the main runs on SAH1, a JSON file describing the run) to `results/`. The tuning scripts for UJIIndoorLoc write `{Method}_tune_uji_BayesianOptimization.csv` to the repository root instead.
- The SCAFFOLD scripts create a temporary directory `scaffold_client_cvs*` in the current directory.

## Differences from the code used in the experiments

The code is the one used for the experiments, with the following changes made for publication. None of them changes the computation.

- The scripts and the output files were renamed, and the comments and messages were translated from Japanese into English.
- The 14 scripts in `src/uji/` read the original `trainingData.csv`. The experiments read a copy of this file from which four columns (`SPACEID`, `RELATIVEPOSITION`, `PHONEID`, and `TIMESTAMP`) had been removed. The scripts select columns by name and do not use these four columns.

## License

MIT License. See `LICENSE`.
