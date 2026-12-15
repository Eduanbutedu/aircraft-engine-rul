import { useRef, useState, type PointerEvent } from 'react'
import { line } from 'd3-shape'
import { scaleLinear } from 'd3-scale'
import { FEATURED, MODEL_COLORS, SUBSETS, SUBSET_INFO, type Subset } from '../data/summary'
import { useSize } from '../lib/data'
import { Card, GRID, HeroNumber, INK, Segmented, TipRow, useTip } from '../lib/chart'
import { loadBundle, parseCmapss, predictEngine, type Bundle, type Prediction, type Row } from '../lib/infer'

const MODELS = ['XGBoost', 'LightGBM'] as const
const LATE = 10
const MAX_BYTES = 30 * 1024 * 1024
const H = 300

const bundles = new Map<Subset, Promise<Bundle>>()
function getBundle(s: Subset) {
  if (!bundles.has(s)) bundles.set(s, loadBundle(s).catch((e) => { bundles.delete(s); throw e }))
  return bundles.get(s)!
}

type Result = { subset: Subset; unit: number; pred: Prediction; truthLast: number | null; cap: number; loadMs: number | null; label: string }

function trueCurve(r: Result) {
  if (r.truthLast == null) return null
  const last = r.pred.cycle[r.pred.cycle.length - 1]
  return r.pred.cycle.map((c) => Math.min(r.truthLast! + last - c, r.cap))
}

function Chart({ r }: { r: Result }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const [hover, setHover] = useState<number | null>(null)
  const w = Math.max(300, width), narrow = w < 520
  const m = { top: 12, right: narrow ? 14 : 84, bottom: 26, left: 34 }
  const cyc = r.pred.cycle, last = cyc.length - 1, truth = trueCurve(r)
  const top = Math.max(150, ...r.pred.XGBoost, ...r.pred.LightGBM)
  const x = scaleLinear().domain(last > 0 ? [cyc[0], cyc[last]] : [cyc[0] - 1, cyc[0] + 1]).range([m.left, w - m.right])
  const y = scaleLinear().domain([0, top]).nice().range([H - m.bottom, m.top])
  const step = (w - m.left - m.right) / Math.max(1, last)
  const mk = line<number>().x((_, i) => x(cyc[i])).y((v) => y(v))
  const ends = MODELS.map((k) => ({ k, v: r.pred[k][last], ly: y(r.pred[k][last]) })).sort((a, b) => a.ly - b.ly)
  if (ends[1].ly - ends[0].ly < 15) ends[1].ly = ends[0].ly + 15

  const onMove = (ev: PointerEvent<SVGRectElement>) => {
    const box = (ev.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
    const i = Math.max(0, Math.min(last, Math.round(((ev.clientX - box.left - m.left) / (w - m.left - m.right)) * last)))
    setHover(i)
    tip.show(ev.clientX, ev.clientY, (
      <>
        <div className="tip-title">cycle {cyc[i]}</div>
        {truth && <TipRow color={INK} label="True" value={truth[i]} />}
        {MODELS.map((k) => <TipRow key={k} color={MODEL_COLORS[k]} label={k} value={r.pred[k][i].toFixed(1)} />)}
      </>
    ))
  }
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={H} role="img" aria-label={`Predicted remaining life at every cycle of engine ${r.unit}`}>
          {y.ticks(4).map((t) => (
            <g key={t}>
              <line x1={m.left} x2={w - m.right} y1={y(t)} y2={y(t)} stroke={GRID} />
              <text className="ax" x={m.left - 8} y={y(t) + 4} textAnchor="end">{t}</text>
            </g>
          ))}
          {x.ticks(Math.max(3, Math.floor(w / 120))).map((t) => <text key={t} className="ax" x={x(t)} y={H - 6} textAnchor="middle">{t}</text>)}
          {truth && (
            <g>
              {cyc.map((c, i) => (
                <line key={c} x1={x(c)} x2={x(c)} y1={y(0)} y2={y(truth[i])} stroke={INK} strokeWidth={Math.max(0.6, Math.min(1.4, step * 0.55))}
                  strokeOpacity={(0.14 + 0.5 * (i / Math.max(1, last)) ** 2).toFixed(2)} />
              ))}
            </g>
          )}
          {MODELS.map((k) => (
            <path key={k} className="draw" d={mk(r.pred[k]) ?? ''} pathLength={1} fill="none" stroke={MODEL_COLORS[k]} strokeWidth="2" strokeLinejoin="round" />
          ))}
          {ends.map(({ k, v, ly }) => (
            <g key={k}>
              <circle cx={x(cyc[last])} cy={y(v)} r="4.5" fill={MODEL_COLORS[k]} stroke="#0e1014" strokeWidth="2" />
              {!narrow && <text className="lab" x={x(cyc[last]) + 10} y={ly + 4}>{k}</text>}
            </g>
          ))}
          {hover != null && <line x1={x(cyc[hover])} x2={x(cyc[hover])} y1={m.top} y2={H - m.bottom} stroke="#ffffff45" />}
          <rect x={m.left} y={0} width={Math.max(0, w - m.left - m.right)} height={H} fill="transparent"
            onPointerMove={onMove} onPointerLeave={() => { setHover(null); tip.hide() }} />
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

export default function Analyze() {
  const [source, setSource] = useState<'Sample engine' | 'Your file'>('Sample engine')
  const [subset, setSubset] = useState<Subset>('FD003')
  const [unit, setUnit] = useState(16)
  const [file, setFile] = useState<{ name: string; rows: Row[]; units: number[] } | null>(null)
  const [fileUnit, setFileUnit] = useState<number | null>(null)
  const [known, setKnown] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  const pickSubset = (s: Subset) => { setSubset(s); setUnit(FEATURED[s][0]) }

  async function readFile(f: File | undefined) {
    setError(null)
    if (!f) return
    if (f.size > MAX_BYTES) { setError('The file is larger than 30 MB.'); return }
    try {
      const rows = parseCmapss(await f.text())
      if (!rows.length) throw new Error('The file has no data rows.')
      const units = [...new Set(rows.map((r) => r[0]))].sort((a, b) => a - b)
      setFile({ name: f.name, rows, units })
      setFileUnit(units[0])
    } catch (e) {
      setFile(null)
      setError(e instanceof Error ? e.message : 'The file could not be read.')
    }
  }

  async function run() {
    setBusy(true); setError(null)
    try {
      const t0 = performance.now()
      const fresh = !bundles.has(subset)
      let rows: Row[], u: number, truthLast: number | null, label: string
      if (source === 'Sample engine') {
        const [text, truth] = await Promise.all([
          fetch(`${import.meta.env.BASE_URL}samples/${subset}.txt`).then((r) => r.text()),
          fetch(`${import.meta.env.BASE_URL}samples/truth.json`).then((r) => r.json() as Promise<Record<string, Record<string, number>>>),
        ])
        u = unit
        rows = parseCmapss(text).filter((r) => r[0] === u)
        truthLast = truth[subset][String(u)] ?? null
        label = `${subset} test engine ${u}`
      } else {
        if (!file || fileUnit == null) throw new Error('Choose a file first.')
        u = fileUnit
        rows = file.rows.filter((r) => r[0] === u)
        const k = known.trim() === '' ? null : Number(known)
        if (k != null && !(Number.isFinite(k) && k >= 0)) throw new Error('The true remaining life must be a number of cycles, 0 or more.')
        truthLast = k
        label = `${file.name}, engine ${u}`
      }
      const bundle = await getBundle(subset)
      const loadMs = fresh ? performance.now() - t0 : null
      const pred = predictEngine(bundle, rows)
      setResult({ subset, unit: u, pred, truthLast, cap: bundle.meta.rulCap, loadMs, label })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  const r = result
  const last = r ? r.pred.cycle.length - 1 : 0
  const truthNow = r && r.truthLast != null ? Math.min(r.truthLast, r.cap) : null
  const xgb = r ? r.pred.XGBoost[last] : null
  const delta = xgb != null && truthNow != null ? xgb - truthNow : null

  return (
    <section id="analyze" className="section">
      <div className="wrap">
        <div className="section-head">
          <p className="eyebrow">Analyze</p>
          <h2 className="h2">Run the models on an engine record</h2>
          <p className="lead">
            The XGBoost and LightGBM models of the study run here, in your browser, with the same preprocessing as in the
            paper. Pick a sample engine or load a C-MAPSS file of your own. The file is read on your computer and is not
            uploaded anywhere.
          </p>
        </div>
        <div className="grid-explorer reverse">
          <Card title="Input" desc="C-MAPSS format: unit, cycle, 3 settings, 21 sensors"
            right={<Segmented label="Data source" value={source} options={['Sample engine', 'Your file'] as const} onChange={(v) => { setSource(v); setError(null) }} />}>
            <div className="form">
              <div className="form-row">
                <span className="form-label">Models trained on</span>
                <Segmented label="Subset" value={subset} options={SUBSETS} onChange={pickSubset} />
              </div>
              <p className="note tight">{SUBSET_INFO[subset].conditions}, {SUBSET_INFO[subset].faults}.</p>
              {source === 'Sample engine' ? (
                <div className="form-row">
                  <span className="form-label">Test engine</span>
                  <div className="pills">
                    {FEATURED[subset].map((u) => <button key={u} type="button" className="pill" aria-pressed={u === unit} onClick={() => setUnit(u)}>{u}</button>)}
                  </div>
                  <a className="small-link" href={`${import.meta.env.BASE_URL}samples/${subset}.txt`} download={`sample_${subset}.txt`}>Download this sample file</a>
                </div>
              ) : (
                <>
                  <label className={`drop${drag ? ' over' : ''}`}
                    onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
                    onDrop={(e) => { e.preventDefault(); setDrag(false); void readFile(e.dataTransfer.files[0]) }}>
                    <input ref={input} type="file" accept=".txt,.csv,text/plain" onChange={(e) => void readFile(e.target.files?.[0])} />
                    <span>{file ? file.name : 'Drop a .txt file here or choose one'}</span>
                    <small>{file ? `${file.rows.length} rows, ${file.units.length} engine${file.units.length > 1 ? 's' : ''}` : 'For example test_FD003.txt from NASA, up to 30 MB'}</small>
                  </label>
                  {file && (
                    <div className="form-row">
                      <label className="field">Engine
                        <select value={fileUnit ?? ''} onChange={(e) => setFileUnit(Number(e.target.value))}>
                          {file.units.map((u) => <option key={u} value={u}>{u}</option>)}
                        </select>
                      </label>
                      <label className="field">True RUL at the last cycle (optional)
                        <input className="num-input" inputMode="numeric" value={known} onChange={(e) => setKnown(e.target.value)} placeholder="unknown" />
                      </label>
                    </div>
                  )}
                </>
              )}
              <button type="button" className="btn primary run" onClick={run} disabled={busy || (source === 'Your file' && !file)}>
                {busy ? 'Running...' : 'Run the models'}
              </button>
              {error && <p className="late" role="alert">{error}</p>}
            </div>
          </Card>

          <div className="card result" aria-live="polite">
            {!r ? (
              <div className="empty">
                <p className="card-title">No result yet</p>
                <p className="note">Choose an engine and press Run. The first run downloads the model of the subset (under 2 MB).</p>
              </div>
            ) : (
              <>
                <div className="card-head">
                  <div>
                    <h3 className="card-title">{r.label}</h3>
                    <p className="card-desc">{r.subset} models, {r.pred.cycle.length} cycles</p>
                  </div>
                </div>
                <HeroNumber
                  value={xgb!.toFixed(0)}
                  label={<>cycles left, XGBoost{truthNow != null && <> (true {truthNow})</>}</>}
                  chip={delta == null ? `LightGBM ${r.pred.LightGBM[last].toFixed(0)}` : Math.abs(delta) <= LATE ? `within ${LATE} cycles` : `${delta > 0 ? '+' : ''}${delta.toFixed(0)} ${delta > 0 ? 'late' : 'early'}`}
                  tone={delta == null ? 'neutral' : delta > LATE ? 'bad' : 'good'}
                />
                <p className="timing">
                  {r.loadMs != null && <>Model loaded in <b>{Math.round(r.loadMs)} ms</b>, </>}prediction for all {r.pred.cycle.length} cycles in <b>{r.pred.ms < 1 ? '<1' : Math.round(r.pred.ms)} ms</b>, in your browser
                </p>
                <Chart key={`${r.label}-${r.pred.cycle.length}`} r={r} />
                <div className="legend">
                  {r.truthLast != null && <span><i style={{ background: INK }} />True RUL (capped at {r.cap})</span>}
                  {MODELS.map((k) => <span key={k}><i style={{ background: MODEL_COLORS[k] }} />{k} {r.pred[k][last].toFixed(1)}</span>)}
                </div>
              </>
            )}
          </div>
        </div>
        <p className="callout">
          The results above are computed in JavaScript from the exported trees and match the Python models exactly on every
          cycle of the 707 test engines (scripts/check_infer.ts). The deep models and the random forest are not included here:
          the LSTM needs a neural network runtime and the random forest is too large for a web page.
        </p>
      </div>
    </section>
  )
}
