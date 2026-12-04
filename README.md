# fl-wifi-positioning-rank-reproducibility

Training code and per-run results for the manuscript "Comparing Federated Learning Methods for Non-IID Wi-Fi Fingerprint Positioning: Final Error, Convergence, and Stability on Two Datasets" (submitted to IEEE Access).

The code simulates federated learning with [Flower](https://flower.ai/) and PyTorch for seven methods (FedAvg, FedAvgM, FedProx, SCAFFOLD, FedAdagrad, FedAdam, and FedYogi) on two Wi-Fi fingerprint datasets, UJIIndoorLoc and SAH1 of the Tampere campus database.

## Contents

| Path | Content |
| --- | --- |
| `src/uji/{Method}_tune.py` | Hyperparameter tuning by Bayesian optimization (Optuna, TPE) on UJIIndoorLoc |
| `src/uji/{Method}_main.py` | Main runs on UJIIndoorLoc (ten seeds, with the tuned hyperparameters written in the script) |
| `src/sah1/{Method}_tune.py`, `{Method}_main.py` | The same two steps on SAH1 |
| `src/sah1/SCAFFOLD_tune_E16.py`, `SCAFFOLD_main_E16.py` | Additional SCAFFOLD runs on SAH1 with 16 local epochs (Appendix C) |
| `reported_results/run_metrics.csv` | Metric values of every run in the main setting of the manuscript (140 runs) |
| `reported_results/sah1_clients.csv` | Assignment of the SAH1 samples to the 18 clients |

Each script is self-contained and imports no other file in this repository.

The analysis and plotting code is not included. The files that the scripts write to `results/` are not included either; the per-run metric values reported in the manuscript are provided in `reported_results/` (see "Reported results").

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

## Reported results

`reported_results/` holds the values behind the results of the manuscript. These files are not outputs of a run of this repository; the scripts write to `results/`, which is not tracked.

### `run_metrics.csv`

One row per run in the main setting: 2 datasets × 7 methods × 10 seeds = 140 rows. The SCAFFOLD runs on SAH1 with 16 local epochs (Appendix C) are not included. Values are not rounded.

| Column | Content |
| --- | --- |
| `dataset` | `UJIIndoorLoc` or `Tampere SAH1` |
| `method` | One of the seven methods |
| `seed` | Training seed (2025, 2125, ..., 2925) |
| `in_main_analysis` | `False` for seed 2325 on UJIIndoorLoc, which the main analysis excludes for all seven methods (Section III-E); `True` otherwise (133 rows) |
| `final_test_rmse_m` | Test RMSE after round 100 [m] |
| `aulc_val_rmse_m` | Area under the validation RMSE learning curve (AULC): mean of the validation RMSE over rounds 1-100 [m] |
| `masd_val_rmse_m` | Mean absolute successive difference of the validation RMSE over rounds 21-100 [m] |
| `final_test_accuracy_pct` | Test classification accuracy after round 100 [%] |
| `aulc_val_accuracy_pct` | AULC of the validation accuracy: mean of the validation accuracy over rounds 1-100 [%] |
| `masd_val_accuracy_pp` | Mean absolute successive difference of the validation accuracy over rounds 21-100 [percentage points] |

The metrics are defined in Sections III-E and III-F of the manuscript. Rerunning the scripts does not reproduce these values exactly, because the runs are not bitwise deterministic.

### `sah1_clients.csv`

One row per sample of the SAH1 training subset (9,291 rows). The assignment is the same for all methods and seeds, and the scripts in `src/sah1/` generate it.

| Column | Content |
| --- | --- |
| `row_index_0based` | Row number, starting at 0, in `SAH1_training_rss.csv` and `SAH1_training_coordinates.csv` (no header; the two files have the same row order) |
| `client_id` | Client index (0-17) |

## Differences from the code used in the experiments

The code is the one used for the experiments, with the following changes made for publication. None of them changes the computation.

- The scripts and the output files were renamed, and the comments and messages were translated from Japanese into English.
- The 14 scripts in `src/uji/` read the original `trainingData.csv`. The experiments read a copy of this file from which four columns (`SPACEID`, `RELATIVEPOSITION`, `PHONEID`, and `TIMESTAMP`) had been removed. The scripts select columns by name and do not use these four columns.

## License

MIT License. See `LICENSE`.