import { useMemo, useState, type PointerEvent } from 'react'
import { area, line } from 'd3-shape'
import { scaleLinear } from 'd3-scale'
import { fmt, halfWidth, usePlayback, useSize, useSubset, type Engine } from '../lib/data'
import { Card, GRID, HeroNumber, INK, Segmented, TipRow, useInView, useTip } from '../lib/chart'
import { COVERAGE_90, FEATURED, MODEL_COLORS, SITE_MODELS, SUBSETS, SUBSET_INFO, type SiteModel, type Subset } from '../data/summary'

type Band = 'XGBoost' | 'LSTM' | 'Off'
const H = 340
const M = { top: 12, right: 78, bottom: 26, left: 34 }
const LATE = 10

function Chart({ engine, subset, models, band, index }: { engine: Engine; subset: Subset; models: SiteModel[]; band: Band; index: number }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const [hover, setHover] = useState<number | null>(null)
  const w = Math.max(300, width)
  const narrow = w < 520
  const m = { ...M, right: narrow ? 14 : M.right }
  const cyc = engine.cycle
  const last = cyc.length - 1
  const x = scaleLinear().domain([cyc[0], cyc[last]]).range([m.left, w - m.right])
  const y = scaleLinear().domain([0, 150]).range([H - m.bottom, m.top])
  const step = (w - m.left - m.right) / Math.max(1, last)
  const comb = Math.max(0.6, Math.min(1.4, step * 0.55))

  const mk = line<number | null>().defined((v) => v != null).x((_, j) => x(cyc[j])).y((v) => y(v as number))
  const upto = (arr: (number | null)[]) => arr.slice(0, index + 1)
  const bandPath = (() => {
    if (band === 'Off') return ''
    const pts = engine.pred[band].flatMap((v, j) => (v == null || j > index ? [] : [{ j, lo: Math.max(0, v - halfWidth(band, subset, v)), hi: Math.min(150, v + halfWidth(band, subset, v)) }]))
    return area<{ j: number; lo: number; hi: number }>().x((d) => x(cyc[d.j])).y0((d) => y(d.lo)).y1((d) => y(d.hi))(pts) ?? ''
  })()

  // direct labels at the current point, pushed apart so they never overlap
  const ends = models.flatMap((k) => { const v = engine.pred[k][index]; return v == null ? [] : [{ k, v, ly: y(v) }] }).sort((a, b) => a.ly - b.ly)
  for (let i = 1; i < ends.length; i++) if (ends[i].ly - ends[i - 1].ly < 15) ends[i].ly = ends[i - 1].ly + 15

  const onMove = (ev: PointerEvent<SVGRectElement>) => {
    const r = (ev.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
    const i = Math.max(0, Math.min(index, Math.round(((ev.clientX - r.left - m.left) / (w - m.left - m.right)) * last)))
    setHover(i)
    tip.show(ev.clientX, ev.clientY, (
      <>
        <div className="tip-title">cycle {cyc[i]}</div>
        <TipRow color={INK} label="True" value={engine.true[i]} />
        {models.map((k) => <TipRow key={k} color={MODEL_COLORS[k]} label={k} value={engine.pred[k][i] == null ? 'window' : fmt(engine.pred[k][i], 1)} />)}
      </>
    ))
  }

  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={H} role="img" aria-label={`Engine ${engine.unit}: true remaining life as hairlines, model predictions as lines, by cycle`}>
          {[0, 50, 100, 150].map((t) => (
            <g key={t}>
              <line x1={m.left} x2={w - m.right} y1={y(t)} y2={y(t)} stroke={GRID} />
              <text className="ax" x={m.left - 8} y={y(t) + 4} textAnchor="end">{t}</text>
            </g>
          ))}
          {x.ticks(Math.max(3, Math.floor(w / 120))).map((t) => <text key={t} className="ax" x={x(t)} y={H - 6} textAnchor="middle">{t}</text>)}
          {/* the true remaining life: one hairline per cycle, brighter toward the present */}
          <g className="comb">
            {cyc.slice(0, index + 1).map((c, i) => (
              <line key={c} x1={x(c)} x2={x(c)} y1={y(0)} y2={y(engine.true[i])} stroke={INK} strokeWidth={comb}
                strokeOpacity={(0.14 + 0.5 * (i / Math.max(1, index)) ** 2).toFixed(2)} />
            ))}
          </g>
          {bandPath && <path d={bandPath} fill={MODEL_COLORS[band]} opacity=".14" />}
          {models.map((k) => (
            <path key={k} d={mk(upto(engine.pred[k])) ?? ''} fill="none" stroke={MODEL_COLORS[k]} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
          ))}
          {ends.map(({ k, v, ly }) => (
            <g key={k}>
              <circle cx={x(cyc[index])} cy={y(v)} r="4.5" fill={MODEL_COLORS[k]} stroke="#0e1014" strokeWidth="2" />
              {!narrow && <text className="lab" x={x(cyc[index]) + 10} y={ly + 4}>{k}</text>}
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

export default function Explorer() {
  const [subset, setSubset] = useState<Subset>('FD003')
  const [unit, setUnit] = useState(16)
  const [models, setModels] = useState<SiteModel[]>(['XGBoost', 'LSTM', 'CNN1D'])
  const [band, setBand] = useState<Band>('Off')
  const { data, error } = useSubset(subset)
  const engine = useMemo(() => data?.engines.find((e) => e.unit === unit) ?? data?.engines[0], [data, unit])
  const n = engine?.cycle.length ?? 0
  const pb = usePlayback(n, 40, { startAtEnd: true })
  const view = useInView<HTMLElement>()

  const pickSubset = (s: Subset) => { setSubset(s); setUnit(FEATURED[s][0]) }
  const toggle = (m: SiteModel) => setModels((cur) => (cur.includes(m) ? cur.filter((x) => x !== m) : SITE_MODELS.filter((x) => x === m || cur.includes(x))))

  const i = Math.min(pb.index, Math.max(0, n - 1))
  const truth = engine?.true[i] ?? 0
  const lead = models[0]
  const leadPred = engine && lead ? engine.pred[lead][i] : null
  const leadDelta = leadPred == null ? null : leadPred - truth
  const bandPred = band !== 'Off' && engine ? engine.pred[band][i] : null
  const hw = band !== 'Off' && bandPred != null ? halfWidth(band, subset, bandPred) : null

  return (
    <section id="explorer" className="section" ref={view.ref}>
      <div className="wrap">
        <div className="section-head">
          <p className="eyebrow">Engine explorer</p>
          <h2 className="h2">Play back any of the 707 test engines</h2>
          <p className="lead">
            The hairlines are the true remaining life at each cycle, the coloured lines what each model predicted at that
            cycle. The explorer opens on the hardest case in the study.
          </p>
        </div>

        <div className={`grid-explorer${view.on ? ' on' : ''}`}>
          <Card
            title={`${subset}, engine ${engine?.unit ?? unit}`}
            desc={`${SUBSET_INFO[subset].conditions}, ${SUBSET_INFO[subset].faults}. Seed-0 models.`}
            right={<Segmented label="Subset" value={subset} options={SUBSETS} onChange={pickSubset} />}
          >
            <HeroNumber
              value={engine ? truth : '-'}
              label={<>cycles left at cycle {engine?.cycle[i] ?? '-'}</>}
              chip={leadDelta == null ? (lead ? `${lead}: no prediction yet` : undefined)
                : Math.abs(leadDelta) <= LATE ? `${lead} within ${LATE}`
                : `${lead} ${leadDelta > 0 ? '+' : ''}${leadDelta.toFixed(0)} ${leadDelta > 0 ? 'late' : 'early'}`}
              tone={leadDelta != null && leadDelta > LATE ? 'bad' : leadDelta == null ? 'neutral' : 'good'}
            />
            <div className="toolbar">
              <label className="field">Engine
                <select value={engine?.unit ?? unit} onChange={(e) => setUnit(Number(e.target.value))}>
                  {data?.engines.map((e) => <option key={e.unit} value={e.unit}>{e.unit}</option>)}
                </select>
              </label>
              <div className="field" role="group" aria-label="Featured engines">Featured
                {FEATURED[subset].map((u) => <button key={u} type="button" className="pill" aria-pressed={u === engine?.unit} onClick={() => setUnit(u)}>{u}</button>)}
              </div>
              <div className="field">90% interval
                <Segmented label="Prediction interval" value={band} options={['XGBoost', 'LSTM', 'Off'] as const} onChange={setBand} />
              </div>
            </div>
            {error && <p className="late">{error}. Reload the page and try again.</p>}
            {engine ? <Chart engine={engine} subset={subset} models={models} band={band} index={i} /> : <div className="loading" style={{ height: H }}>Loading data...</div>}
            <div className="scrub">
              <button type="button" className="btn small" onClick={pb.playing ? pb.pause : pb.play}>{pb.playing ? 'Pause' : i >= n - 1 && n > 0 ? 'Replay' : 'Play'}</button>
              <input type="range" min={0} max={Math.max(0, n - 1)} value={i} aria-label="Cycle" onChange={(e) => { pb.pause(); pb.setIndex(Number(e.target.value)) }} />
              <span className="num">{engine ? `${engine.cycle[i]} / ${engine.cycle[n - 1]}` : ''}</span>
            </div>
            <div className="legend">
              <span><i style={{ background: INK }} />True RUL (label)</span>
              {SITE_MODELS.map((m) => (
                <button key={m} type="button" className="pill model" aria-pressed={models.includes(m)} onClick={() => toggle(m)}>
                  <i style={{ background: models.includes(m) ? MODEL_COLORS[m] : 'transparent', borderColor: MODEL_COLORS[m] }} />{m}
                </button>
              ))}
            </div>
          </Card>

          <aside className="card side" aria-live="polite">
            <p className="card-desc">Readout at cycle {engine?.cycle[i] ?? '-'}</p>
            <div className="readout">
              <div className="readout-row head"><span /><span>Model</span><span>Predicted</span><span>Error</span></div>
              <div className="readout-row"><i style={{ background: INK }} /><span>True</span><span className="num">{engine ? truth : '-'}</span><span /></div>
              {SITE_MODELS.map((m) => {
                const v = engine?.pred[m][i]
                const d = v == null ? null : v - truth
                return (
                  <div className="readout-row" key={m} style={{ opacity: models.includes(m) ? 1 : 0.45 }}>
                    <i style={{ background: MODEL_COLORS[m] }} />
                    <span>{m}</span>
                    <span className="num">{fmt(v, 1)}</span>
                    <span className={`num ${d != null && d > LATE ? 'late' : 'ok'}`}>{d == null ? 'window' : `${d > 0 ? '+' : ''}${d.toFixed(1)}`}</span>
                  </div>
                )
              })}
            </div>
            {hw != null && bandPred != null && (
              <p className="note">
                {band} 90% interval <span className="num">[{Math.max(0, bandPred - hw).toFixed(0)}, {(bandPred + hw).toFixed(0)}]</span>{' '}
                {truth >= bandPred - hw && truth <= bandPred + hw ? 'covers the true value.' : 'misses the true value.'} Coverage on
                this subset: {(COVERAGE_90[band as 'XGBoost' | 'LSTM'][subset] * 100).toFixed(1)}%.
              </p>
            )}
            <p className="note">
              Orange marks a prediction more than {LATE} cycles late: the model sees more life than there is, the unsafe direction
              for maintenance. The deep models need a 30-cycle window and say nothing before cycle 30.
            </p>
            {subset === 'FD003' && engine?.unit === 16 && (
              <p className="note">
                Engine 16 is 126 cycles long and the label says wear starts at cycle 57, yet the sensors show no wear at all.
                No model can predict a degradation it cannot see.
              </p>
            )}
          </aside>
        </div>
      </div>
    </section>
  )
}
