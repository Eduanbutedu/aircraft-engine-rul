// In-browser RUL inference: the C3 preprocessing and the XGBoost and LightGBM models of the paper (seed 0),
// exported from app/models by scripts/export_models.py. Reproduces the Python predictions; see
// scripts/check_infer.ts for the comparison over every cycle of the 707 test engines.
// Self-contained on purpose (no imports), so the check script can run it in Node.

export type ModelMeta = {
  subset: string
  window: number
  rulCap: number
  sensors: string[]
  columns: string[]
  centers: number[][] | null
  normMean: number[][]
  normStd: number[][]
  scaleMin: number[]
  scale: number[]
  xgb: { base: number; trees: number }
  lgb: { trees: number }
  sections: Record<string, { offset: number; length: number; type: string }>
}

type Forest = { feat: Int8Array; left: Int16Array; right: Int16Array; val: Float32Array | Float64Array; roots: Int32Array }
export type Bundle = { meta: ModelMeta; xgb: Forest; lgb: Forest }

/** One C-MAPSS row: unit, cycle, 3 settings, 21 sensors. */
export type Row = number[]
export type Prediction = { cycle: number[]; condition: number[]; XGBoost: number[]; LightGBM: number[]; ms: number }

const SENSOR_COL = (name: string) => 4 + Number(name.slice(1)) // s1 is column 5 (index 5); unit=0, cycle=1, set1..3=2..4

export function makeBundle(meta: ModelMeta, buf: ArrayBuffer): Bundle {
  const view = (key: string) => {
    const s = meta.sections[key]
    switch (s.type) {
      case 'float64': return new Float64Array(buf, s.offset, s.length)
      case 'float32': return new Float32Array(buf, s.offset, s.length)
      case 'int32': return new Int32Array(buf, s.offset, s.length)
      case 'int16': return new Int16Array(buf, s.offset, s.length)
      case 'int8': return new Int8Array(buf, s.offset, s.length)
      default: throw new Error(`unknown section type ${s.type}`)
    }
  }
  const forest = (p: string) => ({
    feat: view(`${p}_feat`) as Int8Array, left: view(`${p}_left`) as Int16Array, right: view(`${p}_right`) as Int16Array,
    val: view(`${p}_val`) as Float32Array | Float64Array, roots: view(`${p}_roots`) as Int32Array,
  })
  return { meta, xgb: forest('xgb'), lgb: forest('lgb') }
}

/** Parse a C-MAPSS text file (26 whitespace-separated columns, no header). */
export function parseCmapss(text: string): Row[] {
  const rows: Row[] = []
  for (const line of text.split(/\r?\n/)) {
    const t = line.trim()
    if (!t) continue
    const v = t.split(/[\s,;]+/).map(Number)
    if (v.length < 26 || v.slice(0, 26).some((x) => !Number.isFinite(x))) throw new Error(`Line ${rows.length + 1}: expected 26 numeric columns`)
    rows.push(v.slice(0, 26))
  }
  return rows
}

// pandas rolling sum (window, min_periods=1): Kahan-compensated add and remove, as in pandas/_libs/window/aggregations.pyx
function rollingSum(values: Float64Array, w: number): Float64Array {
  const n = values.length
  const out = new Float64Array(n)
  let sum = 0, cAdd = 0, cRem = 0, nobs = 0, same = 0, prev = values[0]
  const add = (v: number) => {
    nobs++
    const y = v - cAdd, t = sum + y
    cAdd = t - sum - y
    sum = t
    if (v === prev) same++; else same = 1
    prev = v
  }
  const remove = (v: number) => {
    nobs--
    const y = -v - cRem, t = sum + y
    cRem = t - sum - y
    sum = t
  }
  for (let i = 0; i < n; i++) {
    const s = Math.max(0, i - w + 1)
    if (i === 0) add(values[0])
    else {
      for (let j = Math.max(0, i - w); j < s; j++) remove(values[j])
      add(values[i])
    }
    out[i] = same >= nobs ? prev * nobs : sum
  }
  return out
}

function walk(f: Forest, root: number, x: Float64Array | Float32Array, strictLess: boolean) {
  let k = 0
  for (;;) {
    const g = f.feat[root + k]
    if (g < 0) return f.val[root + k]
    const v = x[g], thr = f.val[root + k]
    k = (strictLess ? v < thr : v <= thr) ? f.left[root + k] : f.right[root + k]
  }
}

/** Predicted RUL at every cycle of one engine (rows of a single unit). */
export function predictEngine(b: Bundle, rows: Row[]): Prediction {
  const t0 = performance.now()
  const m = b.meta
  const r = [...rows].sort((a, c) => a[1] - c[1])
  const n = r.length, W = m.window

  // 1. operating condition: nearest KMeans centre on the three settings
  const condition = r.map((row) => {
    if (!m.centers) return 0
    let best = 0, bd = Infinity
    m.centers.forEach((c, k) => {
      const d = (row[2] - c[0]) ** 2 + (row[3] - c[1]) ** 2 + (row[4] - c[2]) ** 2
      if (d < bd) { bd = d; best = k }
    })
    return best
  })

  // 2. per-condition z-score of the 14 sensors
  const z = m.sensors.map((name, j) => {
    const col = SENSOR_COL(name)
    const a = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      const c = condition[i]
      let sd = m.normStd[c][j]
      if (!(sd > 1e-8)) sd = 1
      a[i] = (r[i][col] - m.normMean[c][j]) / sd
    }
    return a
  })

  // 3. rolling mean, std and slope over the last W cycles (features.add_window_features)
  const t = Float64Array.from(r, (row) => row[1])
  const ones = new Float64Array(n).fill(1)
  const N = rollingSum(ones, W), St = rollingSum(t, W), Stt = rollingSum(t.map((v) => v * v), W)
  const feats = new Map<string, Float64Array>()
  m.sensors.forEach((name, j) => {
    const x = z[j]
    const Sx = rollingSum(x, W), Sxx = rollingSum(x.map((v) => v * v), W)
    const Stx = rollingSum(x.map((v, i) => t[i] * v), W)
    const mean = new Float64Array(n), std = new Float64Array(n), slope = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      mean[i] = Sx[i] / N[i]
      std[i] = Math.sqrt(Math.max(Sxx[i] / N[i] - mean[i] * mean[i], 0))
      const den = N[i] * Stt[i] - St[i] * St[i]
      slope[i] = den > 0 ? (N[i] * Stx[i] - St[i] * Sx[i]) / den : 0
    }
    feats.set(name, x).set(`${name}_mean`, mean).set(`${name}_std`, std).set(`${name}_slope`, slope)
  })

  // 4. MinMax scaling, then the two forests
  const cols = m.columns.map((c) => feats.get(c)!)
  const X = new Float64Array(cols.length), X32 = new Float32Array(cols.length)
  const XGBoost: number[] = [], LightGBM: number[] = []
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < cols.length; k++) {
      X[k] = cols[k][i] * m.scale[k] + m.scaleMin[k]
      X32[k] = X[k]
    }
    // XGBoost: float32 inputs and thresholds, x < threshold goes left, float32 accumulation
    let acc = Math.fround(m.xgb.base)
    for (let k = 0; k < b.xgb.roots.length; k++) acc = Math.fround(acc + walk(b.xgb, b.xgb.roots[k], X32, true))
    XGBoost.push(acc)
    // LightGBM: float64, x <= threshold goes left
    let s = 0
    for (let k = 0; k < b.lgb.roots.length; k++) s += walk(b.lgb, b.lgb.roots[k], X, false)
    LightGBM.push(s)
  }
  return { cycle: r.map((row) => row[1]), condition, XGBoost, LightGBM, ms: performance.now() - t0 }
}

/** Load one subset's models from public/models/. */
export async function loadBundle(subset: string, base = import.meta.env?.BASE_URL ?? '/'): Promise<Bundle> {
  const [meta, buf] = await Promise.all([
    fetch(`${base}models/${subset}.json`).then((r) => { if (!r.ok) throw new Error(`model ${subset}: ${r.status}`); return r.json() as Promise<ModelMeta> }),
    fetch(`${base}models/${subset}.bin`).then((r) => { if (!r.ok) throw new Error(`model ${subset}: ${r.status}`); return r.arrayBuffer() }),
  ])
  return makeBundle(meta, buf)
}
