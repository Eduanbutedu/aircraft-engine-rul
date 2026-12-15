import { useState } from 'react'
import { scaleLinear } from 'd3-scale'
import { area, line } from 'd3-shape'
import { LSTM_TIME, MODEL_COLORS, SENSORS, SHAP_AGREEMENT, SHAP_SHARE, SUBSETS, type Subset } from '../data/summary'
import { useSize } from '../lib/data'

function Mirror({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const w = Math.max(320, width), rowH = 22, top = 26, mid = w / 2
  const order = [...SENSORS].sort((a, b) => SHAP_SHARE.XGBoost[subset][b] - SHAP_SHARE.XGBoost[subset][a])
  const s = scaleLinear().domain([0, 0.25]).range([0, mid - 44])
  const h = top + order.length * rowH + 8
  return (
    <div ref={ref}>
      <svg width="100%" height={h} role="img" aria-label={`${subset}: share of each sensor in the XGBoost and LSTM predictions`}>
        <text x={mid - 34} y={14} textAnchor="end" className="axis-title" fill={MODEL_COLORS.XGBoost}>XGBoost</text>
        <text x={mid + 34} y={14} className="axis-title">LSTM</text>
        {order.map((sensor, k) => {
          const y = top + k * rowH
          const a = SHAP_SHARE.XGBoost[subset][sensor], b = SHAP_SHARE.LSTM[subset][sensor]
          return (
            <g key={sensor}>
              <rect x={mid - 30 - s(a)} y={y} width={s(a)} height={rowH - 7} fill={MODEL_COLORS.XGBoost} rx="2" />
              <rect x={mid + 30} y={y} width={s(b)} height={rowH - 7} fill={MODEL_COLORS.LSTM} rx="2" />
              <text x={mid} y={y + 12} textAnchor="middle" style={{ fontSize: 11 }} fill="var(--dim)">{sensor}</text>
              <text x={mid - 34 - s(a)} y={y + 12} textAnchor="end" className="num" style={{ fontSize: 10 }} fill="var(--faint)">{(a * 100).toFixed(0)}</text>
              <text x={mid + 34 + s(b)} y={y + 12} className="num" style={{ fontSize: 10 }} fill="var(--faint)">{(b * 100).toFixed(0)}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function TimeProfile({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const w = Math.max(300, width), h = 260, m = { t: 18, r: 12, b: 34, l: 40 }
  const v = LSTM_TIME[subset]
  const x = scaleLinear().domain([29, 0]).range([m.l, w - m.r])
  const y = scaleLinear().domain([0, 0.09]).range([h - m.b, m.t])
  const pts = v.map((val, k) => ({ lag: 29 - k, val }))
  const d = line<{ lag: number; val: number }>().x((p) => x(p.lag)).y((p) => y(p.val))(pts) ?? ''
  const fill = area<{ lag: number; val: number }>().x((p) => x(p.lag)).y0(y(0)).y1((p) => y(p.val))(pts) ?? ''
  return (
    <div ref={ref}>
      <svg width="100%" height={h} role="img" aria-label="LSTM attribution by position in the input window">
        {[0, 0.03, 0.06, 0.09].map((t) => (
          <g key={t} className="axis"><line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} /><text x={m.l - 6} y={y(t) + 4} textAnchor="end">{(t * 100).toFixed(0)}%</text></g>
        ))}
        {[29, 20, 10, 0].map((t) => <g key={t} className="axis"><text x={x(t)} y={h - m.b + 16} textAnchor="middle">{t === 0 ? 'last' : `-${t}`}</text></g>)}
        <path d={fill} fill={MODEL_COLORS.LSTM} opacity=".1" />
        <path d={d} fill="none" stroke={MODEL_COLORS.LSTM} strokeWidth="2" />
        <line x1={m.l} x2={w - m.r} y1={y(1 / 30)} y2={y(1 / 30)} stroke="var(--dim)" strokeDasharray="4 4" />
        <text x={w - m.r} y={y(1 / 30) - 6} textAnchor="end" style={{ fontSize: 11 }} fill="var(--dim)">uniform</text>
        <text x={w - m.r} y={h - 4} textAnchor="end" className="axis-title">Cycle in the window</text>
      </svg>
    </div>
  )
}

export default function Shap() {
  const [subset, setSubset] = useState<Subset>('FD002')
  return (
    <section id="explainability">
      <div className="wrap">
        <div className="section-head">
          <h2>What do the models look at?</h2>
          <p className="lead">
            SHAP splits each prediction among the sensors: exact TreeSHAP for XGBoost, expected gradients for the LSTM;
            the same test engines and seed 0 for both models.
          </p>
        </div>
        <div className="controls">
          <div className="segmented" role="group" aria-label="Subset">
            {SUBSETS.map((s) => <button key={s} aria-pressed={s === subset} onClick={() => setSubset(s)}>{s}</button>)}
          </div>
          <span className="note" style={{ margin: 0 }}>
            Spearman correlation between the sensor rankings of the two models: <span className="num" style={{ color: 'var(--ink)' }}>{SHAP_AGREEMENT[subset].toFixed(2)}</span>
          </span>
        </div>
        <div className="two-col">
          <div className="panel">
            <h3>Sensor shares (%)</h3>
            <Mirror subset={subset} />
          </div>
          <div className="panel">
            <h3>Where in the window the LSTM looks</h3>
            <TimeProfile subset={subset} />
            <p className="note" style={{ marginTop: 10 }}>
              Half of the attribution falls on the last 10 cycles, but there is a second peak at the start of the window. One
              possible reading (not tested): the LSTM compares the start and the end of the window to read the trend, just as
              XGBoost relies most on the window means and slopes of the sensors.
            </p>
          </div>
        </div>
        <p className="callout" style={{ marginTop: 28 }}>
          SHAP does not show physical causes. The C-MAPSS sensors are strongly correlated channels that follow the same
          degradation, so two models with similar accuracy can spread the attribution over different sensors. On the
          single-condition FD003, the rankings of the two models are almost unrelated.
        </p>
      </div>
    </section>
  )
}
