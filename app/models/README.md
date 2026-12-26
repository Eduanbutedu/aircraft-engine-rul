# app/models

The tool expects these files. Only `best_params_dl_v2.json` is committed; the model files (about 175 MB) are not:

| File | Content |
|---|---|
| `cmapss_FD00x_classical.joblib` (4 files) | Condition model, normalisation statistics, scaler, feature list, XGBoost, LightGBM and RF (seed 0) |
| `dl_v2_FD00x_LSTM_seed0.pt`, `dl_v2_FD00x_CNN1D_seed0.pt` (8 files) | PyTorch weights of the deep models (seed 0) |
| `best_params_dl_v2.json` | Architecture settings needed to rebuild the deep models |

They are produced by step 8 of the experiment order ("local tool export" in notebook 02) and are part of the release archive `models_and_results_v1.0.zip` (folder `models/app/`; the deep-model weights are in `models/`).
