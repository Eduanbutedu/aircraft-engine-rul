import { useState } from 'react'
import { scaleLinear } from 'd3-scale'
import { BOOTSTRAP, MODEL_COLORS, NOT_SIGNIFICANT, SUBSETS, type Subset } from '../data/summary'
import { useSize } from '../lib/data'
import { Card, GRID, HeroNumber, INK, Legend, MUTED, Segmented, TipRow, useInView, useTip } from '../lib/chart'
import { barPath } from '../lib/paths'

const MODELS = Object.keys(BOOTSTRAP.FD001)
const sameAsBest = (s: Subset) => new Set(['XGBoost', ...NOT_SIGNIFICANT[s]])

function Bars({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const rows = Object.entries(BOOTSTRAP[subset]).sort((a, b) => a[1][0] - b[1][0])
  const tied = sameAsBest(subset)
  const w = Math.max(300, width), row = 26, lw = 104, h = rows.length * row + 22
  const x = scaleLinear().domain([0, 25]).range([lw, w - 52])
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={h} role="img" aria-label={`${subset}: test RMSE of each model with its 95% bootstrap interval`}>
          {[0, 5, 10, 15, 20, 25].map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={0} y2={rows.length * row} stroke={GRID} />
              <text className="ax" x={x(t)} y={h - 4} textAnchor="middle">{t}</text>
            </g>
          ))}
          {rows.map(([k, [v, lo, hi]], i) => {
            const cy = i * row + row / 2
            const on = tied.has(k)
            return (
              <g key={k} onPointerMove={(e) => tip.show(e.clientX, e.clientY, (
                <><div className="tip-title">{k}</div><TipRow label="RMSE" value={v.toFixed(2)} /><TipRow label="95% interval" value={`${lo.toFixed(2)} to ${hi.toFixed(2)}`} /></>
              ))} onPointerLeave={tip.hide}>
                <rect x={0} y={cy - row / 2} width={w} height={row} fill="transparent" />
                <circle cx={6} cy={cy} r={3.5} fill={MODEL_COLORS[k]} />
                <text className="lab" x={16} y={cy + 4} style={{ fill: on ? INK : '#8b8f9a' }}>{k}</text>
                <path className="growx" style={{ transitionDelay: `${i * 0.04}s` }} d={barPath(x(0), x(v), cy - 3, 6)} fill={on ? INK : '#3d414b'} />
                <line x1={x(lo)} x2={x(hi)} y1={cy} y2={cy} stroke={on ? INK : MUTED} />
                <line x1={x(lo)} x2={x(lo)} y1={cy - 5} y2={cy + 5} stroke={MUTED} />
                <line x1={x(hi)} x2={x(hi)} y1={cy - 5} y2={cy + 5} stroke={MUTED} />
                <text className="val" x={x(hi) + 8} y={cy + 4} style={{ fill: on ? INK : '#8b8f9a' }}>{v.toFixed(2)}</text>
              </g>
            )
          })}
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

/** Which models are in the best group on each subset. */
function Matrix() {
  const order = [...MODELS].sort((a, b) => SUBSETS.reduce((s, d) => s + BOOTSTRAP[d][a][0], 0) - SUBSETS.reduce((s, d) => s + BOOTSTRAP[d][b][0], 0))
  return (
    <table className="matrix">
      <thead><tr><th scope="col">Model</th>{SUBSETS.map((s) => <th key={s} scope="col">{s}</th>)}</tr></thead>
      <tbody>
        {order.map((m) => (
          <tr key={m}>
            <th scope="row"><i style={{ background: MODEL_COLORS[m] }} />{m}</th>
            {SUBSETS.map((s) => {
              const on = sameAsBest(s).has(m)
              return <td key={s} aria-label={on ? 'best group' : 'worse'}><span className={on ? 'dot on' : 'dot'} /></td>
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function Comparison() {
  const [subset, setSubset] = useState<Subset>('FD002')
  const view = useInView<HTMLElement>()
  const rows = Object.entries(BOOTSTRAP[subset]).sort((a, b) => a[1][0] - b[1][0])
  const [best, [bestV]] = rows[0]
  const ties = NOT_SIGNIFICANT[subset]
  const chip = ties.length === 0 ? 'XGBoost significantly best' : ties.length <= 2 ? `${ties.join(', ')} tie with XGBoost` : `${ties.length} models tie with XGBoost`
  return (
    <section id="comparison" className="section" ref={view.ref}>
      <div className="wrap">
        <div className="section-head">
          <p className="eyebrow">Comparison</p>
          <h2 className="h2">Eleven models, the same rules</h2>
          <p className="lead">
            Every model had the same tuning budget (30 Optuna trials, engine-wise 3-fold validation) and was tested with five
            seeds. No single model wins everywhere.
          </p>
        </div>
        <div className={`grid-2${view.on ? ' on' : ''}`}>
          <Card title={`Test RMSE, ${subset}`} desc="Five seeds pooled, 95% engine-level bootstrap interval"
            right={<Segmented label="Subset" value={subset} options={SUBSETS} onChange={setSubset} />}>
            <HeroNumber value={bestV.toFixed(2)} label={`${best}, lowest error`} chip={chip} tone={ties.length ? 'good' : 'neutral'} />
            <Bars subset={subset} />
            <Legend items={[{ color: INK, label: 'Not different from XGBoost (Wilcoxon, Holm)' }, { color: '#3d414b', label: 'Significantly worse' }]} />
          </Card>
          <Card title="The best group on each subset" desc="Filled: not significantly worse than XGBoost">
            <Matrix />
            <p className="note">
              Tree ensembles are in the best group on all four subsets. On the large multi-condition FD002 and FD004, XGBoost is
              significantly better than the deep models; on FD001 and FD003 the best tree and deep models cannot be told apart.
            </p>
          </Card>
        </div>
      </div>
    </section>
  )
}
