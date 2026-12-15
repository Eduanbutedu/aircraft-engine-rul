import { scaleLinear } from 'd3-scale'
import { BOOTSTRAP, MODEL_COLORS, NOT_SIGNIFICANT, SUBSETS, type Subset } from '../data/summary'
import { useSize } from '../lib/data'

function SubsetPanel({ subset }: { subset: Subset }) {
  const { ref, width } = useSize<HTMLDivElement>()
  const rows = Object.entries(BOOTSTRAP[subset]).sort((a, b) => a[1][0] - b[1][0])
  const rowH = 26, top = 8, labelW = 92, h = top + rows.length * rowH + 28
  const w = Math.max(220, width)
  const x = scaleLinear().domain([10, 25]).range([labelW, w - 10])
  const ref0 = BOOTSTRAP[subset].XGBoost
  const same = new Set(['XGBoost', ...NOT_SIGNIFICANT[subset]])
  return (
    <div className="panel" ref={ref}>
      <h3>{subset}</h3>
      <svg width="100%" height={h} role="img" aria-label={`${subset}: test RMSE of each model with its 95% bootstrap interval`}>
        <rect x={x(ref0[1])} width={x(ref0[2]) - x(ref0[1])} y={top - 4} height={rows.length * rowH} fill={MODEL_COLORS.XGBoost} opacity=".08" />
        {[10, 15, 20, 25].map((t) => (
          <g key={t} className="axis">
            <line x1={x(t)} x2={x(t)} y1={top - 4} y2={top + rows.length * rowH} />
            <text x={x(t)} y={h - 8} textAnchor="middle">{t}</text>
          </g>
        ))}
        {rows.map(([m, [v, lo, hi]], k) => {
          const cy = top + k * rowH + rowH / 2
          const col = MODEL_COLORS[m] ?? '#7d8c9b'
          return (
            <g key={m}>
              <text x={labelW - 10} y={cy + 4} textAnchor="end" style={{ fontSize: 12 }} fill={same.has(m) ? 'var(--ink)' : 'var(--faint)'}>{m}</text>
              <line x1={x(lo)} x2={x(hi)} y1={cy} y2={cy} stroke={col} strokeWidth="1.5" opacity=".7" />
              <circle cx={x(v)} cy={cy} r="4.5" fill={col}><title>{`${m}: ${v.toFixed(2)} [${lo.toFixed(2)}, ${hi.toFixed(2)}]`}</title></circle>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export default function Comparison() {
  return (
    <section id="comparison">
      <div className="wrap">
        <div className="section-head">
          <h2>Eleven models, the same rules</h2>
          <p className="lead">
            Every model was tuned with the same budget (30 Optuna trials, engine-wise 3-fold validation) and tested with five
            seeds. The dot is the test RMSE, the line the 95% interval from an engine-level bootstrap.
          </p>
        </div>
        <div className="four-col">
          {SUBSETS.map((s) => <SubsetPanel key={s} subset={s} />)}
        </div>
        <div className="two-col" style={{ marginTop: 28 }}>
          <p className="note">
            The blue band is the XGBoost interval. Models in white could not be distinguished from XGBoost statistically
            (engine-wise Wilcoxon test, Holm correction); models in grey are significantly worse.
          </p>
          <p className="callout">
            Tree ensembles are in the best group on all four subsets. On the large multi-condition FD002 and FD004, XGBoost is
            significantly better than the deep models; on the single-condition FD001 and FD003, the difference between the best
            tree and deep models is not significant.
          </p>
        </div>
      </div>
    </section>
  )
}
