# Remaining Useful Life Prediction of Aircraft Turbofan Engines

Code, notebooks, results website and local demo tool for the study on machine-learning-based remaining useful life (RUL) prediction of aircraft turbofan engines on NASA C-MAPSS and N-CMAPSS. The same work is the CENG499 graduation project (Hasan Kalyoncu University, Computer Engineering) and a journal manuscript in preparation.

**Authors:** Hasan Canbaz, Esmanur Erbalcı, Shahaboddin Daneshvar (supervisor)

What the study covers:

- C-MAPSS FD001 to FD004: 11 models (linear regression, RF, XGBoost, LightGBM, GRNN, SVR, MLP, LSTM, CNN1D, CNN-LSTM, Transformer), engine-wise cross-validation, Optuna tuning, 5 seeds, bootstrap intervals, Friedman/Nemenyi and Wilcoxon tests
- Error analysis by RUL range and per engine
- Split-conformal (Mondrian) prediction intervals for XGBoost and LSTM
- Feature attributions (TreeSHAP for XGBoost, expected gradients for LSTM)
- N-CMAPSS: healthy-baseline residual features on all nine subsets, with oracle variants
- Zero-shot transfer from C-MAPSS (FD002 + FD004) to N-CMAPSS, classical and deep models

## Repository layout

| Path | Content |
|---|---|
| `src/` | Python modules imported by the notebooks (final versions) |
| `notebooks/` | Colab notebooks: `01_data_download`, `02_classical_models` (CPU), `03_deep_learning` (GPU) |
| `rul-site/` | Static results website (Vite + React + TypeScript); data in `rul-site/public/data/`, exported XGBoost and LightGBM models in `rul-site/public/models/` |
| `app/` | Local Streamlit tool that runs the saved seed-0 models on one engine (no training) |
| `data/` | Empty; place the NASA files here (see below) |

Modules in `src/`:

| Module | Responsibility |
|---|---|
| `cmapss.py` | C-MAPSS loading, piecewise-linear RUL label (cap 125), RMSE, MAE, NASA score |
| `features.py` | Operating-condition clustering and normalisation, rolling-window features |
| `pipeline.py` | Model-ready C-MAPSS datasets for the classical models |
| `feature_selection.py` | Mutual-information filter, redundancy removal and wrapper selection |
| `extra_models.py` | GRNN, kernel SVR and MLP |
| `sequences.py` | Sliding-window sequences for the deep models |
| `dl.py` | LSTM, CNN1D, CNN-LSTM, Transformer and the training loop |
| `ncmapss.py` | N-CMAPSS loading (W and X_s as inputs) |
| `residuals.py` | Healthy-baseline residuals |
| `transfer.py` | Shared representation and helpers for zero-shot transfer |

## Data

Both datasets are public and are not stored in this repository. Download them from the NASA Prognostics Center of Excellence data repository:

- C-MAPSS: `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`
- N-CMAPSS: `https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip` (about 14 GB of HDF5 files after extraction)

Unzip them anywhere under one folder. The loaders search that folder recursively for `train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt` and `N-CMAPSS_DS*.h5`. Notebook `01_data_download` performs the download in Colab, checks row and engine counts against the published values and writes a SHA-256 manifest of every file.

In Colab the project folder is `MyDrive/bitirme` and the data folder `MyDrive/bitirme/veri` (the notebooks use these paths). Elsewhere set the environment variable:

```bash
export RUL_DATA_DIR=/path/to/data
```

## Environment

The experiments ran on Google Colab (Python 3.13; notebook `02` on a high-RAM CPU runtime, notebook `03` on a T4 GPU). Pinned versions are in `requirements.txt`:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Open the notebooks in Colab, mount Google Drive and run the sections in the order below. Each step writes files with the numbered prefix shown into `results/` (metrics as CSV, predictions as Parquet, Optuna studies as SQLite) and `figures/`; a step whose output files already exist is skipped. Section headings in the notebooks carry the same step numbers. Outputs were cleared before publication, and the notebooks also keep the earlier versions of revised modules (`%%writefile` cells) because earlier results were produced with them; the versions in `src/` are the final ones.

| Step | Notebook | Output prefix | Content |
|---|---|---|---|
| 1 | 01, 02 | 00, 01, 02 | Reproduction of the conference baseline, preprocessing ablation (C0 to C3), engine-wise against sample-wise cross-validation |
| 2 | 02 | 03 | Tuning and final training of the classical models on C-MAPSS |
| 3 | 03 | 04, 09 to 12 | Tuning and final training of LSTM, CNN1D, CNN-LSTM and Transformer; learning-rate sensitivity of the Transformer |
| 4 | 02 | 13 to 15 | Feature selection, GRNN, SVR and MLP |
| 5 | 02 | 16, 17, 19 | Error analysis, engine curves, statistical tests and bootstrap intervals |
| 6 | 02 | 05 to 08, 18 | N-CMAPSS residual features, all nine subsets, oracle variants |
| 7 | 02, 03 | 20 to 27 | Zero-shot transfer, classical and deep, with statistics |
| 8 | 02, 03 | 28 to 31 | Local tool export, conformal intervals, SHAP |
| 9 | 02, 03 | 32, site data | Figures and website data export |

Trained models, saved predictions and Optuna databases are too large for this repository. They will be published as a release archive together with the manuscript; until then they are available from the authors on request.

## Results website

```bash
cd rul-site
npm install
npm run dev      # development server
npm run build    # static build into dist/
```

The engine explorer shows predictions computed once in Colab with the seed-0 models and stored in `rul-site/public/data/cmapss_FD00x.json`; summary numbers are in `rul-site/src/data/summary.ts`.

The Analyze section runs the seed-0 XGBoost and LightGBM models in the browser, on a sample engine or on a C-MAPSS file chosen by the user (the file is not uploaded). The trees and the preprocessing parameters are exported from `app/models` into `rul-site/public/models/` (about 5 MB in total; one subset is downloaded at a time), and the JavaScript port reproduces the Python predictions exactly on every cycle of the 707 test engines:

```bash
pip install -r requirements.txt
python rul-site/scripts/export_models.py app rul-site/public /tmp/rul_reference
cd rul-site
node --experimental-strip-types scripts/check_infer.ts ../app/data /tmp/rul_reference   # expected difference: 0
```

## Local prediction tool

```bash
cd app
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt   # CPU build of PyTorch is enough
streamlit run app.py
```

The tool needs the four joblib bundles and the deep-model weights in `app/models/` (see `app/models/README.md`) and the C-MAPSS test and RUL files in `app/data/`.

## Citation

The manuscript is in preparation. Until it is published, please cite the conference paper this work extends:

H. Canbaz and S. Daneshvar, "Comprehensive comparison of machine learning methods for remaining useful life prediction of turbofan engines: An experimental analysis on all C-MAPSS subsets," in *Proc. 5th Int. Conf. on Computer Engineering, Technologies and Applications (CETA 2026)*, ACM, 2026, pp. 21-26.

## License

Code is released under the MIT License (see `LICENSE`). The C-MAPSS and N-CMAPSS datasets belong to NASA and are subject to their own terms.
