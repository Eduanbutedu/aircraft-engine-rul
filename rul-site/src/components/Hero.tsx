import { useEffect, useMemo } from 'react'
import { line } from 'd3-shape'
import { scaleLinear } from 'd3-scale'
import { fmt, prefersReducedMotion, usePlayback, useSize, useSubset } from '../lib/data'
import { MODEL_COLORS } from '../data/summary'

const SUBSET = 'FD001'
const UNIT = 49
const LANES = ['T30', 'T50', 'Ps30', 'phi'] as const

function Gauge({ pred, truth, cap }: { pred: number | null; truth: number; cap: number }) {
  const r = 84, c = 2 * Math.PI * r, sweep = 0.75
  const frac = (v: number) => Math.max(0, Math.min(1, v / cap)) * sweep
  const angle = (v: number) => -225 + frac(v) * 360
  const tick = (v: number, len: number) => {
    const a = (angle(v) * Math.PI) / 180
    return { x1: 100 + (r - len) * Math.cos(a), y1: 100 + (r - len) * Math.sin(a), x2: 100 + (r + 8) * Math.cos(a), y2: 100 + (r + 8) * Math.sin(a) }
  }
  const late = pred != null && pred - truth > 10
  return (
    <svg viewBox="0 0 200 200" width="100%" role="img" aria-label={`Predicted ${fmt(pred)} cycles, true ${truth} cycles`}>
      <circle cx="100" cy="100" r={r} fill="none" stroke="var(--rule)" strokeWidth="10"
        strokeDasharray={`${c * sweep} ${c}`} transform="rotate(135 100 100)" strokeLinecap="round" />
      {pred != null && (
        <circle cx="100" cy="100" r={r} fill="none" stroke={MODEL_COLORS.XGBoost} strokeWidth="10"
          strokeDasharray={`${c * frac(pred)} ${c}`} transform="rotate(135 100 100)" strokeLinecap="round" />
      )}
      <line {...tick(truth, 18)} stroke="var(--truth)" strokeWidth="2.5" />
      {[0, 25, 50, 75, 100, 125].map((v) => {
        const a = (angle(v) * Math.PI) / 180
        return <text key={v} x={100 + (r - 24) * Math.cos(a)} y={100 + (r - 24) * Math.sin(a) + 4} textAnchor="middle" className="gauge-label" style={{ fontSize: 10, fontFamily: 'var(--mono)' }}>{v}</text>
      })}
      <text x="100" y="104" textAnchor="middle" style={{ fontFamily: 'var(--mono)', fontSize: 40 }} fill={late ? 'var(--amber)' : 'var(--ink)'}>{fmt(pred)}</text>
      <text x="100" y="126" textAnchor="middle" className="gauge-label">predicted, cycles</text>
      <text x="100" y="168" textAnchor="middle" className="gauge-label">true <tspan fill="var(--ink)" style={{ fontFamily: 'var(--mono)' }}>{truth}</tspan></text>
    </svg>
  )
}

export default function Hero() {
  const { data } = useSubset(SUBSET)
  const engine = useMemo(() => data?.engines.find((e) => e.unit === UNIT), [data])
  const n = engine?.cycle.length ?? 0
  const pb = usePlayback(n, 55, { autoplay: true })
  const { ref, width } = useSize<HTMLDivElement>()

  // Hold the final frame, then replay
  useEffect(() => {
    if (!pb.playing && n > 0 && pb.index === n - 1 && !prefersReducedMotion()) {
      const t = setTimeout(pb.play, 3000)
      return () => clearTimeout(t)
    }
  }, [pb.playing, pb.index, n]) // eslint-disable-line react-hooks/exhaustive-deps

  const h = 230, laneH = h / LANES.length
  const x = scaleLinear().domain([0, Math.max(1, n - 1)]).range([12, Math.max(100, width) - 12])
  const lanes = useMemo(() => {
    if (!engine) return []
    return LANES.map((s, k) => {
      const raw = engine.sensors[s]
      const v = raw.map((_, j) => { const a = raw.slice(Math.max(0, j - 9), j + 1); return a.reduce((p, q) => p + q, 0) / a.length })
      const lo = Math.min(...v), hi = Math.max(...v)
      const y = scaleLinear().domain([lo, hi]).range([(k + 1) * laneH - 10, k * laneH + 14])
      return { s, y, v }
    })
  }, [engine, laneH])

  const i = pb.index
  return (
    <section className="hero" id="top">
      <div className="wrap hero-grid">
        <div>
          <h1>Reading how much life an engine has left from its sensors</h1>
          <p className="lead">
            We compared 11 models with equal tuning budgets on NASA's C-MAPSS and N-CMAPSS turbofan simulations.
            Every result uses engine-wise validation and is repeated with five random seeds.
          </p>
          <div className="hero-facts">
            <div><b>11</b>models, 5 families</div>
            <div><b>707</b>test engines</div>
            <div><b>9</b>N-CMAPSS subsets</div>
          </div>
        </div>

        <div className="instrument" aria-label="Prediction over the recorded life of FD001 test engine 49">
          <div className="instrument-top">
            <span>FD001, test engine {UNIT}</span>
            <span className="num">cycle {engine ? engine.cycle[i] : '-'} / {engine ? engine.cycle[n - 1] : '-'}</span>
          </div>
          <div className="instrument-body">
            <div className="gauge-wrap">{engine && <Gauge pred={engine.pred.XGBoost[i]} truth={engine.true[i]} cap={data!.cap} />}</div>
            <div ref={ref} className="scope">
              <svg width="100%" height={h} role="img" aria-label="Condition-normalised values of four sensors">
                {LANES.map((s, k) => (
                  <g key={s}>
                    <line x1="0" x2="100%" y1={(k + 1) * laneH} y2={(k + 1) * laneH} stroke="var(--rule)" strokeDasharray="2 4" />
                    <text x="12" y={k * laneH + 14} fill="var(--faint)" style={{ fontSize: 11 }}>{s}</text>
                  </g>
                ))}
                {width > 0 && lanes.map(({ s, y, v }) => {
                  const d = line<number>().x((_, j) => x(j)).y((val) => y(val))(v.slice(0, i + 1)) ?? ''
                  return (
                    <g key={s}>
                      <path d={d} fill="none" stroke="#8fd3ff" strokeWidth="1.3" opacity=".85" />
                      <circle cx={x(i)} cy={y(v[i])} r="3" fill="#cfefff" />
                    </g>
                  )
                })}
              </svg>
            </div>
          </div>
          <p className="note" style={{ margin: '12px 0 0' }}>
            The ring is the XGBoost prediction at that cycle, the white tick the true remaining life (label capped at 125). On the
            right, a 10-cycle moving average of four sensors: as the sensors show degradation, the prediction falls.
          </p>
        </div>
      </div>
    </section>
  )
}
