import { useEffect, useMemo, useState } from 'react'
import { area, line } from 'd3-shape'
import { scaleLinear } from 'd3-scale'
import { fmt, halfWidth, usePlayback, useSize, useSubset, type Engine } from '../lib/data'
import { COVERAGE_90, FEATURED, MODEL_COLORS, SITE_MODELS, SUBSETS, SUBSET_INFO, type SiteModel, type Subset } from '../data/summary'

type Band = 'XGBoost' | 'LSTM' | 'off'
const M = { top: 16, right: 16, bottom: 34, left: 44 }

function Chart({ engine, subset, models, band, index }: { engine: Engine; subset: Subset; models: SiteModel[]; band: Band; index: number }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const h = 380
  const w = Math.max(320, width)
  const cyc = engine.cycle
  const x = scaleLinear().domain([cyc[0], cyc[cyc.length - 1]]).range([M.left, w - M.right])
  const y = scaleLinear().domain([0, 150]).range([h - M.bottom, M.top])
  const upto = (arr: (number | null)[]) => arr.slice(0, index + 1)

  const mk = line<number | null>().defined((v) => v != null).x((_, j) => x(cyc[j])).y((v) => y(v as number))
  const bandPath = useMemo(() => {
    if (band === 'off') return ''
    const p = engine.pred[band]
    const pts = p.map((v, j) => (v == null ? null : { j, lo: Math.max(0, v - halfWidth(band, subset, v)), hi: v + halfWidth(band, subset, v) }))
      .filter((d): d is { j: number; lo: number; hi: number } => d != null && d.j <= index)
    return area<{ j: number; lo: number; hi: number }>().x((d) => x(cyc[d.j])).y0((d) => y(d.lo)).y1((d) => y(Math.min(150, d.hi)))(pts) ?? ''
  }, [band, engine, subset, index, x, y, cyc])

  const ticksX = x.ticks(Math.max(3, Math.floor(w / 110)))
  return (
    <div ref={ref}>
      <svg width="100%" height={h} role="img" aria-label={`Engine ${engine.unit}: predicted and true remaining life by cycle`}>
        <g className="grid">
          {[0, 25, 50, 75, 100, 125, 150].map((t) => <line key={t} x1={M.left} x2={w - M.right} y1={y(t)} y2={y(t)} />)}
        </g>
        <g className="axis">
          {[0, 25, 50, 75, 100, 125, 150].map((t) => <text key={t} x={M.left - 8} y={y(t) + 4} textAnchor="end">{t}</text>)}
          {ticksX.map((t) => <text key={t} x={x(t)} y={h - M.bottom + 18} textAnchor="middle">{t}</text>)}
        </g>
        <text className="axis-title" x={M.left} y={M.top - 4}>Remaining useful life (cycles)</text>
        <text className="axis-title" x={w - M.right} y={h - 4} textAnchor="end">Cycle</text>
        {bandPath && <path d={bandPath} fill={MODEL_COLORS[band as string]} opacity=".16" />}
        <path d={mk(upto(engine.true)) ?? ''} fill="none" stroke="var(--truth)" strokeWidth="2" strokeDasharray="6 5" />
        {models.map((m) => (
          <path key={m} d={mk(upto(engine.pred[m])) ?? ''} fill="none" stroke={MODEL_COLORS[m]} strokeWidth={m === 'XGBoost' || m === 'LSTM' ? 2.2 : 1.6} opacity={m === 'XGBoost' || m === 'LSTM' ? 1 : .85} />
        ))}
        <line x1={x(cyc[index])} x2={x(cyc[index])} y1={M.top} y2={h - M.bottom} stroke="var(--dim)" strokeWidth="1" />
        {models.map((m) => {
          const v = engine.pred[m][index]
          return v == null ? null : <circle key={m} cx={x(cyc[index])} cy={y(v)} r="3.5" fill={MODEL_COLORS[m]} />
        })}
      </svg>
    </div>
  )
}

export default function Explorer() {
  const [subset, setSubset] = useState<Subset>('FD003')
  const [unit, setUnit] = useState(16)
  const [models, setModels] = useState<SiteModel[]>([...SITE_MODELS])
  const [band, setBand] = useState<Band>('XGBoost')
  const { data, error } = useSubset(subset)
  const engine = useMemo(() => data?.engines.find((e) => e.unit === unit) ?? data?.engines[0], [data, unit])
  const n = engine?.cycle.length ?? 0
  const pb = usePlayback(n, 40, { startAtEnd: true })

  useEffect(() => { if (data && !data.engines.some((e) => e.unit === unit)) setUnit(FEATURED[subset][0]) }, [data, subset, unit])
  const pickSubset = (s: Subset) => { setSubset(s); setUnit(FEATURED[s][0]) }
  const toggle = (m: SiteModel) => setModels((cur) => (cur.includes(m) ? cur.filter((x) => x !== m) : [...SITE_MODELS.filter((x) => x === m || cur.includes(x))]))

  const i = Math.min(pb.index, Math.max(0, n - 1))
  const truth = engine?.true[i] ?? 0
  const bandPred = band !== 'off' && engine ? engine.pred[band][i] : null
  const hw = band !== 'off' && bandPred != null ? halfWidth(band, subset, bandPred) : null

  return (
    <section id="explorer">
      <div className="wrap">
        <div className="section-head">
          <h2>Engine explorer</h2>
          <p className="lead">
            Play back any of the 707 test engines over its record. The dashed white line is the true remaining life,
            the coloured lines are the model predictions at each cycle, and the shaded band is the 90% prediction interval.
          </p>
        </div>

        <div className="controls">
          <div className="segmented" role="group" aria-label="Subset">
            {SUBSETS.map((s) => <button key={s} aria-pressed={s === subset} onClick={() => pickSubset(s)}>{s}</button>)}
          </div>
          <label className="field">Engine
            <select value={engine?.unit ?? unit} onChange={(e) => setUnit(Number(e.target.value))}>
              {data?.engines.map((e) => <option key={e.unit} value={e.unit}>{e.unit}</option>)}
            </select>
          </label>
          <div className="field" role="group" aria-label="Featured engines">Featured
            {FEATURED[subset].map((u) => <button key={u} className="chip" aria-pressed={u === engine?.unit} onClick={() => setUnit(u)}>{u}</button>)}
          </div>
          <div className="field">Interval
            <div className="segmented" role="group" aria-label="Prediction interval">
              {(['XGBoost', 'LSTM', 'off'] as Band[]).map((b) => <button key={b} aria-pressed={b === band} onClick={() => setBand(b)}>{b === 'off' ? 'Off' : b}</button>)}
            </div>
          </div>
        </div>
        <p className="note">{SUBSET_INFO[subset].conditions}, {SUBSET_INFO[subset].faults}, {SUBSET_INFO[subset].testEngines} test engines.</p>

        {error && <p className="late">{error}. Reload the page and try again.</p>}
        <div className="explorer-grid">
          <div className="panel">
            {engine ? <Chart engine={engine} subset={subset} models={models} band={band} index={i} /> : <div style={{ height: 380 }} className="note">Loading data...</div>}
            <div className="scrub">
              <button className="btn" onClick={pb.playing ? pb.pause : pb.play}>{pb.playing ? 'Pause' : i >= n - 1 && n > 0 ? 'Replay' : 'Play'}</button>
              <input type="range" min={0} max={Math.max(0, n - 1)} value={i} aria-label="Cycle" onChange={(e) => { pb.pause(); pb.setIndex(Number(e.target.value)) }} />
              <span className="num note" style={{ margin: 0 }}>{engine ? `${engine.cycle[i]} / ${engine.cycle[n - 1]}` : ''}</span>
            </div>
            <div className="legend">
              <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="#fff" strokeWidth="2" strokeDasharray="5 4" /></svg>True</span>
              {SITE_MODELS.map((m) => (
                <button key={m} className="chip" aria-pressed={models.includes(m)} onClick={() => toggle(m)} style={{ borderColor: models.includes(m) ? MODEL_COLORS[m] : undefined }}>
                  <span className="swatch" style={{ background: MODEL_COLORS[m], display: 'inline-block', marginRight: 6 }} />{m}
                </button>
              ))}
            </div>
          </div>

          <aside className="panel" aria-live="polite">
            <div className="note" style={{ marginBottom: 4 }}>True remaining life at cycle {engine?.cycle[i] ?? '-'}</div>
            <div className="big-readout">{engine ? truth : '-'}</div>
            <div className="readout" style={{ marginTop: 16 }}>
              {SITE_MODELS.map((m) => {
                const v = engine?.pred[m][i]
                const d = v == null ? null : v - truth
                return (
                  <div className="readout-row" key={m} style={{ opacity: models.includes(m) ? 1 : .4 }}>
                    <span className="swatch" style={{ background: MODEL_COLORS[m] }} />
                    <span>{m}</span>
                    <span className="num">{fmt(v, 1)}</span>
                    <span className={`num ${d != null && d > 10 ? 'late' : 'early'}`} style={{ minWidth: 54, textAlign: 'right' }}>
                      {d == null ? 'window' : `${d > 0 ? '+' : ''}${d.toFixed(1)}`}
                    </span>
                  </div>
                )
              })}
            </div>
            {hw != null && bandPred != null && (
              <p className="note" style={{ marginTop: 14 }}>
                {band} 90% interval: <span className="num">[{Math.max(0, bandPred - hw).toFixed(0)}, {(bandPred + hw).toFixed(0)}]</span>{' '}
                {truth >= bandPred - hw && truth <= bandPred + hw ? 'covers the true value.' : 'misses the true value.'}
                {' '}Coverage at the last cycle of the test engines in this subset: {(COVERAGE_90[band as "XGBoost" | "LSTM"][subset] * 100).toFixed(1)}%.
              </p>
            )}
            <p className="note" style={{ marginTop: 10 }}>
              Amber marks a prediction more than 10 cycles late: the model sees more remaining life than there is, the unsafe
              direction for maintenance. The deep models use a 30-cycle window and give no prediction before cycle 30.
            </p>
          </aside>
        </div>
      </div>
    </section>
  )
}
