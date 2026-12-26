// Numbers from results/ (checked 15 Dec 2026). Nothing here is computed by the site.

export const SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004'] as const
export type Subset = (typeof SUBSETS)[number]

export const SUBSET_INFO: Record<Subset, { conditions: string; faults: string; testEngines: number }> = {
  FD001: { conditions: 'One operating condition', faults: 'one fault mode (HPC)', testEngines: 100 },
  FD002: { conditions: 'Six operating conditions', faults: 'one fault mode (HPC)', testEngines: 259 },
  FD003: { conditions: 'One operating condition', faults: 'two fault modes (HPC, fan)', testEngines: 100 },
  FD004: { conditions: 'Six operating conditions', faults: 'two fault modes (HPC, fan)', testEngines: 248 },
}

// Validated on the #0b0c0f card surface (dataviz palette check: lightness band, chroma, CVD separation)
export const MODEL_COLORS: Record<string, string> = {
  XGBoost: '#3d8bfd',
  LSTM: '#e8641f',
  CNN1D: '#12a585',
  RF: '#9a6cdc',
  LightGBM: '#b98f12',
  'CNN-LSTM': '#5b606b',
  Transformer: '#5b606b',
  SVR: '#5b606b',
  MLP: '#5b606b',
  GRNN: '#5b606b',
  LR: '#5b606b',
}

export const SITE_MODELS = ['XGBoost', 'LightGBM', 'RF', 'LSTM', 'CNN1D'] as const
export type SiteModel = (typeof SITE_MODELS)[number]

// Mondrian 90% conformal half-widths (cycles) by predicted-RUL group, mean of five seeds.
export const HALF_WIDTH_BINS = [25, 50, 75, 100, Infinity]
export const HALF_WIDTHS: Record<'XGBoost' | 'LSTM', Record<Subset, number[]>> = {
  XGBoost: {
    FD001: [5.9, 11.8, 21.7, 31.4, 19.6],
    FD002: [7.2, 14.9, 26.6, 36.1, 21.9],
    FD003: [6.0, 11.6, 23.0, 31.9, 17.9],
    FD004: [9.5, 16.7, 25.6, 35.1, 19.0],
  },
  LSTM: {
    FD001: [7.8, 14.7, 23.8, 32.5, 22.7],
    FD002: [7.5, 15.6, 30.0, 37.3, 24.8],
    FD003: [7.0, 14.1, 26.4, 33.9, 19.6],
    FD004: [10.5, 18.3, 28.4, 35.5, 20.6],
  },
}
export const COVERAGE_90: Record<'XGBoost' | 'LSTM', Record<Subset, number>> = {
  XGBoost: { FD001: 0.886, FD002: 0.92, FD003: 0.876, FD004: 0.884 },
  LSTM: { FD001: 0.91, FD002: 0.91, FD003: 0.884, FD004: 0.89 },
}

export const FEATURED: Record<Subset, number[]> = {
  FD001: [49, 81],
  FD002: [65, 80],
  FD003: [24, 94, 16],
  FD004: [102, 135],
}

// Test RMSE pooled over five seeds with engine-level bootstrap 95% CI (19_bootstrap_ci.csv)
export type CI = [number, number, number]
export const BOOTSTRAP: Record<Subset, Record<string, CI>> = {
  FD001: {
    XGBoost: [12.66, 10.71, 14.51], LightGBM: [13.07, 11.1, 14.91], RF: [13.26, 11.32, 15.12],
    CNN1D: [14.15, 12.09, 16.06], LSTM: [14.31, 12.14, 16.47], 'CNN-LSTM': [15.05, 12.68, 17.31],
    GRNN: [15.71, 13.14, 18.11], SVR: [15.93, 13.33, 18.28], Transformer: [16.25, 13.68, 18.64],
    MLP: [16.53, 13.83, 18.97], LR: [17.37, 15.09, 19.64],
  },
  FD002: {
    XGBoost: [13.35, 11.85, 14.93], LightGBM: [13.57, 12.06, 15.11], RF: [13.73, 12.1, 15.43],
    LSTM: [14.29, 12.63, 15.92], CNN1D: [14.95, 13.44, 16.47], 'CNN-LSTM': [15.21, 13.67, 16.75],
    Transformer: [15.29, 13.72, 16.87], SVR: [15.34, 13.72, 16.89], MLP: [15.44, 14.03, 16.9],
    GRNN: [17.1, 15.39, 18.86], LR: [19.37, 17.87, 20.86],
  },
  FD003: {
    LSTM: [13.35, 11.05, 15.77], CNN1D: [13.35, 10.73, 15.94], RF: [13.95, 11.22, 16.85],
    XGBoost: [13.98, 11.24, 16.84], LightGBM: [14.09, 11.35, 16.88], 'CNN-LSTM': [15.48, 12.9, 18.37],
    Transformer: [17.25, 14.36, 20.07], MLP: [17.34, 14.14, 20.48], SVR: [17.59, 14.72, 20.46],
    GRNN: [18.71, 15.04, 22.54], LR: [19.09, 16.81, 21.29],
  },
  FD004: {
    XGBoost: [14.01, 12.05, 15.95], LightGBM: [14.28, 12.29, 16.27], RF: [14.69, 12.74, 16.63],
    LSTM: [14.73, 12.96, 16.46], CNN1D: [15.19, 13.54, 16.83], Transformer: [15.71, 13.76, 17.66],
    'CNN-LSTM': [16.22, 14.39, 18.01], MLP: [17.76, 15.49, 20.05], SVR: [17.8, 15.7, 20.02],
    GRNN: [19.86, 17.82, 21.96], LR: [22.39, 20.58, 24.33],
  },
}

// Wilcoxon vs XGBoost, Holm-adjusted: models NOT significantly different from XGBoost
export const NOT_SIGNIFICANT: Record<Subset, string[]> = {
  FD001: ['LightGBM', 'RF', 'LSTM', 'CNN1D', 'CNN-LSTM', 'GRNN'],
  FD002: ['LightGBM', 'RF'],
  FD003: ['LightGBM', 'RF', 'LSTM', 'CNN1D', 'CNN-LSTM', 'MLP'],
  FD004: [],
}

// SHAP sensor shares, test engines, seed 0 (31_shap_sensor_importance.csv)
export const SENSORS = ['T24', 'T30', 'T50', 'P30', 'Nf', 'Nc', 'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'htBleed', 'W31', 'W32'] as const
export const SHAP_SHARE: Record<'XGBoost' | 'LSTM', Record<Subset, Record<string, number>>> = {
  XGBoost: {
    FD001: { T50: .1183, T30: .1167, Ps30: .1076, Nc: .0851, NRc: .0739, phi: .0724, htBleed: .0706, T24: .0626, BPR: .0594, Nf: .0518, P30: .0487, NRf: .0479, W31: .0463, W32: .0386 },
    FD002: { Ps30: .2356, T50: .1512, BPR: .1234, htBleed: .0948, T24: .0685, T30: .063, Nc: .0513, NRc: .049, NRf: .0441, Nf: .0332, phi: .0274, P30: .0265, W32: .0187, W31: .0133 },
    FD003: { T30: .1857, Ps30: .1625, Nc: .1322, phi: .0837, htBleed: .0803, T50: .0727, NRc: .0672, P30: .0534, NRf: .0515, Nf: .0445, T24: .0205, BPR: .0191, W32: .0161, W31: .0107 },
    FD004: { Ps30: .1994, T30: .1449, NRc: .1204, Nc: .1099, htBleed: .1073, T50: .0886, NRf: .0451, BPR: .0431, Nf: .0381, phi: .0301, T24: .029, P30: .0216, W32: .0129, W31: .0097 },
  },
  LSTM: {
    FD001: { NRc: .1581, T24: .1102, phi: .0876, Nf: .0857, T50: .0829, Ps30: .0807, Nc: .0762, NRf: .0679, htBleed: .0614, BPR: .0452, P30: .0421, W32: .0362, W31: .0335, T30: .0321 },
    FD002: { Ps30: .1442, BPR: .1345, Nc: .1166, T24: .1068, T50: .0854, P30: .0744, T30: .071, htBleed: .053, phi: .0402, NRc: .0375, W32: .0353, W31: .035, Nf: .0347, NRf: .0314 },
    FD003: { phi: .1454, NRc: .1165, NRf: .0957, Nf: .077, P30: .0756, Nc: .0717, W31: .0716, T24: .0712, BPR: .0653, Ps30: .063, T30: .0462, T50: .0458, W32: .0324, htBleed: .0227 },
    FD004: { Nc: .1473, BPR: .1382, T50: .1134, Ps30: .0881, W32: .0783, T30: .071, phi: .0703, NRc: .0629, P30: .049, NRf: .0489, T24: .039, htBleed: .0366, Nf: .0324, W31: .0247 },
  },
}
export const SHAP_AGREEMENT: Record<Subset, number> = { FD001: 0.34, FD002: 0.71, FD003: -0.04, FD004: 0.43 }

// LSTM attribution share per window position (lag 29 ... lag 0), test engines
export const LSTM_TIME: Record<Subset, number[]> = {
  FD001: [.0290, .0334, .0357, .0371, .0362, .0353, .0327, .0312, .0293, .0256, .0228, .0208, .0183, .0160, .0153, .0149, .0153, .0164, .0173, .0193, .0230, .0286, .0329, .0391, .0457, .0519, .0584, .0656, .0709, .0822],
  FD002: [.0402, .0431, .0409, .0393, .0364, .0338, .0311, .0263, .0249, .0226, .0193, .0168, .0149, .0126, .0113, .0110, .0122, .0152, .0186, .0233, .0289, .0329, .0382, .0419, .0484, .0535, .0593, .0670, .0709, .0656],
  FD003: [.0284, .0355, .0364, .0363, .0340, .0309, .0292, .0271, .0256, .0238, .0219, .0193, .0174, .0150, .0136, .0119, .0115, .0124, .0156, .0197, .0247, .0305, .0375, .0449, .0509, .0575, .0636, .0699, .0727, .0822],
  FD004: [.0318, .0354, .0363, .0367, .0359, .0346, .0325, .0291, .0274, .0240, .0217, .0196, .0178, .0167, .0155, .0147, .0154, .0165, .0191, .0221, .0259, .0293, .0351, .0396, .0451, .0512, .0569, .0619, .0685, .0835],
}

// N-CMAPSS: best tree model, test RMSE per flight, raw vs residual features (five-seed mean)
export const NCMAPSS: { subset: string; raw: number; residual: number }[] = [
  { subset: 'DS01', raw: 13.69, residual: 9.08 },
  { subset: 'DS02', raw: 15.43, residual: 6.6 },
  { subset: 'DS03', raw: 11.66, residual: 9.95 },
  { subset: 'DS04', raw: 24.96, residual: 13.58 },
  { subset: 'DS05', raw: 14.69, residual: 8.35 },
  { subset: 'DS06', raw: 12.77, residual: 9.08 },
  { subset: 'DS07', raw: 15.18, residual: 12.73 },
  { subset: 'DS08a', raw: 16.15, residual: 13.0 },
  { subset: 'DS08c', raw: 12.86, residual: 7.87 },
]

// DS02 oracle, RF, test RMSE per flight
export const ORACLE = [
  { label: 'Raw sensors', value: 16.83, measurable: true },
  { label: 'Raw + virtual sensors (not measurable)', value: 13.31, measurable: false },
  { label: 'Residual features', value: 6.6, measurable: true },
  { label: 'True health parameters (oracle)', value: 4.93, measurable: false },
]

// Zero-shot transfer C-MAPSS (FD002+FD004) -> N-CMAPSS, 39 pooled test engines, median per-engine error.
// planned: target scaling uses the first 15 flights of all engines, test engines included.
// devOnly: scaling learned from the development engines only. better, late and p belong to devOnly
// (p: Wilcoxon against the constant model, Holm-adjusted).
export const TRANSFER = [
  { model: 'LSTM', planned: 0.19, devOnly: 0.217, better: 24, late: 0.1751, p: 0.131 },
  { model: 'RF', planned: 0.209, devOnly: 0.245, better: 24, late: 0.2952, p: 0.259 },
  { model: 'LightGBM', planned: 0.242, devOnly: 0.272, better: 14, late: 0.378, p: 0.043 },
  { model: 'XGBoost', planned: 0.254, devOnly: 0.275, better: 11, late: 0.399, p: 0.021 },
  { model: 'CNN1D', planned: 0.341, devOnly: 0.361, better: 7, late: 0.623, p: 0.000002 },
  { model: 'Ridge', planned: 0.263, devOnly: 0.39, better: 9, late: 0.109, p: 0.00005 },
]
export const TRANSFER_CONSTANT = 0.253
// tree ensembles and LSTM trained on the target (with the planned scaling)
export const TRANSFER_INDOMAIN = { min: 0.06, max: 0.077 }
