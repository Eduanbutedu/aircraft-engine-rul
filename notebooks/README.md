# notebooks

| Notebook | Runtime | Content |
|---|---|---|
| `01_data_download.ipynb` | any | Download of C-MAPSS and N-CMAPSS, SHA-256 manifest, row and engine count checks, step 1 (CETA baseline and preprocessing ablation) |
| `02_classical_models.ipynb` | CPU, high RAM | Classical models, feature selection, statistics, N-CMAPSS residuals, transfer, conformal, SHAP, figures |
| `03_deep_learning.ipynb` | NVIDIA L4 GPU (C-MAPSS), T4 GPU (transfer) | LSTM, CNN1D, CNN-LSTM, Transformer, deep transfer, LSTM attributions, website data |
| `04_flight_number_input.ipynb` | CPU, high RAM | Flight number as an input on N-CMAPSS, planned tests |
| `05_preprocessing_cv.ipynb` | CPU, high RAM | Preprocessing C0 to C3 compared by cross-validation on the training engines |
| `06_devonly_transfer_and_search_seeds.ipynb` | T4 GPU | Zero-shot transfer with the normalisation fitted on the development engines only; FD002 LSTM searches with other sampler seeds |

Section headings carry the step numbers of the main README. Outputs were cleared; the result files are in the release archive.
