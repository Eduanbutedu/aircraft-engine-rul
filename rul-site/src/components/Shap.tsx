import { useState } from 'react'
import { scaleLinear } from 'd3-scale'
import { LSTM_TIME, MODEL_COLORS, SENSORS, SHAP_AGREEMENT, SHAP_SHARE, SUBSETS, type Subset } from '../data/summary'
import { useSize } from '../lib/data'
import { Card, GRID, HeroNumber, Legend, Segmented, TipRow, useInView, useTip } from '../lib/chart'
import { colPath } from '../lib/paths'

const AGREEMENT_NOTE: Record<Subset, { text: string; tone: 'good' | 'bad' | 'neutral' }> = {
  FD001: { text: 'weak agreement', tone: 'neutral' },
  FD002: { text: 'highest of the four subsets', tone: 'good' },
  FD003: { text: 'almost unrelated', tone: 'bad' },
  FD004: { text: 'moderate agreement', tone: 'neutral' },
}

function Pairs({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const w = Math.max(300, width), h = 240, m = { l: 34, r: 4, t: 12, b: 28 }
  const count = w < 420 ? 6 : w < 600 ? 9 : 14
  const keys = [...SENSORS].sort((a, b) => SHAP_SHARE.XGBoost[subset][b] - SHAP_SHARE.XGBoost[subset][a]).slice(0, count)
  const band = (w - m.l - m.r) / keys.length
  const bw = Math.max(4, Math.min(10, band * 0.22))
  const y = scaleLinear().domain([0, 0.25]).range([h - m.b, m.t])
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={h} role="img" aria-label={`${subset}: share of each sensor in the XGBoost and LSTM predictions`}>
          {[0, 0.1, 0.2].map((t) => (
            <g key={t}>
              <line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} stroke={GRID} />
              <text className="ax" x={m.l - 6} y={y(t) + 4} textAnchor="end">{t * 100}%</text>
            </g>
          ))}
          {keys.map((k, i) => {
            const cx = m.l + band * i + band / 2
            const a = SHAP_SHARE.XGBoost[subset][k], b = SHAP_SHARE.LSTM[subset][k]
            return (
              <g key={k} onPointerMove={(e) => tip.show(e.clientX, e.clientY, (
                <><div className="tip-title">{k}</div><TipRow color={MODEL_COLORS.XGBoost} label="XGBoost" value={`${(a * 100).toFixed(1)}%`} /><TipRow color={MODEL_COLORS.LSTM} label="LSTM" value={`${(b * 100).toFixed(1)}%`} /></>
              ))} onPointerLeave={tip.hide}>
                <rect x={cx - band / 2} y={m.t} width={band} height={h - m.t - m.b} fill="transparent" />
                <path className="grow" style={{ transitionDelay: `${i * 0.04}s` }} d={colPath(cx - bw - 1, y(0), y(a), bw)} fill={MODEL_COLORS.XGBoost} />
                <path className="grow" style={{ transitionDelay: `${i * 0.04 + 0.05}s` }} d={colPath(cx + 1, y(0), y(b), bw)} fill={MODEL_COLORS.LSTM} />
                <text className="ax" x={cx} y={h - 8} textAnchor="middle" style={{ fill: '#a2a6b2' }}>{k}</text>
              </g>
            )
          })}
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

function Window({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const w = Math.max(280, width), h = 240, m = { l: 34, r: 4, t: 12, b: 28 }
  const v = LSTM_TIME[subset]
  const band = (w - m.l - m.r) / v.length
  const bw = Math.max(2, Math.min(6, band * 0.45))
  const y = scaleLinear().domain([0, 0.09]).range([h - m.b, m.t])
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={h} role="img" aria-label="LSTM attribution by position in the 30-cycle input window">
          {[0, 0.03, 0.06, 0.09].map((t) => (
            <g key={t}>
              <line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} stroke={GRID} />
              <text className="ax" x={m.l - 6} y={y(t) + 4} textAnchor="end">{(t * 100).toFixed(0)}%</text>
            </g>
          ))}
          {v.map((val, k) => {
            const cx = m.l + band * k + band / 2, lag = 29 - k, recent = k >= v.length - 10
            return (
              <g key={k} onPointerMove={(e) => tip.show(e.clientX, e.clientY, (
                <><div className="tip-title">{lag === 0 ? 'last cycle' : `${lag} cycles before the last`}</div><TipRow color={MODEL_COLORS.LSTM} label="Share" value={`${(val * 100).toFixed(1)}%`} /></>
              ))} onPointerLeave={tip.hide}>
                <rect x={cx - band / 2} y={m.t} width={band} height={h - m.t - m.b} fill="transparent" />
                <path className="grow" style={{ transitionDelay: `${k * 0.02}s` }} d={colPath(cx - bw / 2, y(0), y(val), bw)} fill={MODEL_COLORS.LSTM} opacity={recent ? 1 : 0.45} />
              </g>
            )
          })}
          <line x1={m.l} x2={w - m.r} y1={y(1 / 30)} y2={y(1 / 30)} stroke="#a2a6b2" strokeDasharray="3 4" />
          <text className="ax" x={m.l + band * 15} y={y(1 / 30) - 6} textAnchor="middle" style={{ fill: '#a2a6b2' }}>uniform</text>
          {[29, 20, 10, 0].map((lag) => (
            <text key={lag} className="ax" x={m.l + band * (29 - lag) + band / 2} y={h - 8} textAnchor="middle">{lag === 0 ? 'last' : `-${lag}`}</text>
          ))}
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

export default function Shap() {
  const [subset, setSubset] = useState<Subset>('FD002')
  const view = useInView<HTMLElement>()
  const last10 = LSTM_TIME[subset].slice(-10).reduce((a, b) => a + b, 0) / LSTM_TIME[subset].reduce((a, b) => a + b, 0)
  const note = AGREEMENT_NOTE[subset]
  return (
    <section id="explainability" className="section" ref={view.ref}>
      <div className="wrap">
        <div className="section-head row">
          <div>
            <p className="eyebrow">Explainability</p>
            <h2 className="h2">What do the models look at?</h2>
            <p className="lead">
              SHAP splits each prediction among the sensors: exact TreeSHAP for XGBoost, expected gradients for the LSTM, on the
              same test engines.
            </p>
          </div>
          <Segmented label="Subset" value={subset} options={SUBSETS} onChange={setSubset} />
        </div>
        <div className={`grid-2 wide-left${view.on ? ' on' : ''}`}>
          <Card title={`Sensor shares, ${subset}`} desc="Share of the prediction per sensor, sorted by XGBoost">
            <HeroNumber value={SHAP_AGREEMENT[subset].toFixed(2)} label="rank agreement (Spearman)" chip={note.text} tone={note.tone} />
            <Pairs subset={subset} />
            <Legend items={[{ color: MODEL_COLORS.XGBoost, label: 'XGBoost' }, { color: MODEL_COLORS.LSTM, label: 'LSTM' }]} />
          </Card>
          <Card title="Where in the window the LSTM looks" desc="Attribution per cycle of the 30-cycle input">
            <HeroNumber value={`${Math.round(last10 * 100)}%`} label="on the last 10 cycles" chip="second peak at the start" tone="neutral" />
            <Window subset={subset} />
            <p className="note">
              One possible reading, not tested: the LSTM compares the start and the end of the window to read the trend, much as
              XGBoost relies on window means and slopes.
            </p>
          </Card>
        </div>
        <p className="callout">
          SHAP does not show physical causes. The C-MAPSS sensors are strongly correlated channels that follow the same wear,
          so two models with similar accuracy can spread the attribution over different sensors.
        </p>
      </div>
    </section>
  )
}
