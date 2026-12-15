import { scaleLinear } from 'd3-scale'
import { MODEL_COLORS, NCMAPSS, ORACLE, TRANSFER, TRANSFER_CONSTANT, TRANSFER_INDOMAIN } from '../data/summary'
import { useSize } from '../lib/data'

function Dumbbell() {
  const { ref, width } = useSize<HTMLDivElement>()
  const w = Math.max(300, width), rowH = 28, top = 10, lw = 60
  const h = top + NCMAPSS.length * rowH + 30
  const x = scaleLinear().domain([0, 26]).range([lw, w - 16])
  return (
    <div ref={ref}>
      <svg width="100%" height={h} role="img" aria-label="Test RMSE with raw and residual features on the N-CMAPSS subsets">
        {[0, 5, 10, 15, 20, 25].map((t) => (
          <g key={t} className="axis"><line x1={x(t)} x2={x(t)} y1={top - 4} y2={top + NCMAPSS.length * rowH} /><text x={x(t)} y={h - 10} textAnchor="middle">{t}</text></g>
        ))}
        {NCMAPSS.map((r, k) => {
          const cy = top + k * rowH + rowH / 2
          return (
            <g key={r.subset}>
              <text x={lw - 10} y={cy + 4} textAnchor="end" style={{ fontSize: 12 }} fill="var(--dim)">{r.subset}</text>
              <line x1={x(r.residual)} x2={x(r.raw)} y1={cy} y2={cy} stroke="var(--dim)" strokeWidth="1.5" />
              <circle cx={x(r.raw)} cy={cy} r="4.5" fill="var(--night)" stroke="var(--dim)" strokeWidth="1.5" />
              <circle cx={x(r.residual)} cy={cy} r="5" fill="#8fd3ff" />
              <text x={x(r.raw) + 10} y={cy + 4} className="num" style={{ fontSize: 10 }} fill="var(--faint)">-{(100 * (1 - r.residual / r.raw)).toFixed(0)}%</text>
            </g>
          )
        })}
      </svg>
      <div className="legend">
        <span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="none" stroke="#8aa0b4" strokeWidth="1.5" /></svg>Raw sensors</span>
        <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="#8fd3ff" /></svg>Residual features</span>
        <span>Test RMSE per flight; best tree model</span>
      </div>
    </div>
  )
}

function Oracle() {
  const max = 18
  return (
    <div>
      {ORACLE.map((o) => (
        <div key={o.label} style={{ display: 'grid', gridTemplateColumns: '1fr 56px', gap: 12, alignItems: 'center', marginBottom: 12 }}>
          <div>
            <div style={{ fontSize: 13, color: o.measurable ? 'var(--ink)' : 'var(--dim)', marginBottom: 4 }}>{o.label}</div>
            <div style={{ height: 10, borderRadius: 2, width: `${(o.value / max) * 100}%`, background: o.measurable ? '#8fd3ff' : 'transparent', border: o.measurable ? 0 : '1px dashed var(--dim)' }} />
          </div>
          <span className="num" style={{ textAlign: 'right' }}>{o.value.toFixed(2)}</span>
        </div>
      ))}
      <p className="note">DS02, RF, test RMSE per flight. Dashed bars use information that cannot be measured on a real engine.</p>
    </div>
  )
}

function Transfer() {
  const { ref, width } = useSize<HTMLDivElement>()
  const w = Math.max(300, width), rowH = 34, top = 24, lw = 86
  const h = top + TRANSFER.length * rowH + 30
  const x = scaleLinear().domain([0, 0.36]).range([lw, w - 60])
  const col = (m: string) => MODEL_COLORS[m] ?? '#7d8c9b'
  return (
    <div ref={ref}>
      <svg width="100%" height={h} role="img" aria-label="Median error of the models in zero-shot transfer">
        <rect x={x(TRANSFER_INDOMAIN.min)} width={x(TRANSFER_INDOMAIN.max) - x(TRANSFER_INDOMAIN.min)} y={top - 8} height={TRANSFER.length * rowH} fill="#8fd3ff" opacity=".12" />
        <text x={x(TRANSFER_INDOMAIN.min)} y={top - 12} style={{ fontSize: 11 }} fill="var(--dim)">models trained on the target</text>
        <line x1={x(TRANSFER_CONSTANT.mae)} x2={x(TRANSFER_CONSTANT.mae)} y1={top - 8} y2={top + TRANSFER.length * rowH} stroke="var(--amber)" strokeDasharray="4 4" />
        <text x={x(TRANSFER_CONSTANT.mae) + 6} y={top - 12} style={{ fontSize: 11 }} fill="var(--amber)">constant prediction</text>
        {[0, 0.1, 0.2, 0.3].map((t) => <g key={t} className="axis"><text x={x(t)} y={h - 10} textAnchor="middle">{t.toFixed(1)}</text></g>)}
        {TRANSFER.map((r, k) => {
          const cy = top + k * rowH + rowH / 2
          return (
            <g key={r.model}>
              <text x={lw - 10} y={cy + 4} textAnchor="end" style={{ fontSize: 12 }} fill={r.significant ? 'var(--ink)' : 'var(--faint)'}>{r.model}</text>
              <circle cx={x(r.mae)} cy={cy} r="6" fill={r.significant ? col(r.model) : 'var(--night)'} stroke={col(r.model)} strokeWidth="2" />
              <text x={w - 4} y={cy + 4} textAnchor="end" className="num" style={{ fontSize: 11 }} fill="var(--dim)">{r.better}/39</text>
            </g>
          )
        })}
      </svg>
      <p className="note">
        Median error (fraction of remaining life) over the 39 test engines of the 9 subsets. Right: number of engines where
        the model beats the constant prediction. A filled dot means significantly better than the constant (Wilcoxon, Holm).
      </p>
    </div>
  )
}

export default function Beyond() {
  return (
    <section id="ncmapss">
      <div className="wrap">
        <div className="section-head">
          <h2>Closer to real flight conditions: <span className="nowrap">N-CMAPSS</span></h2>
          <p className="lead">
            In N-CMAPSS the engines run under changing flight conditions. For each sensor we fitted a model of "what a healthy
            engine would read in this condition" on the first 15 flights of the engine and used the deviation of the measured
            value from it as a feature.
          </p>
        </div>
        <div className="two-col">
          <div className="panel">
            <h3>The error fell on all nine subsets</h3>
            <Dumbbell />
          </div>
          <div className="panel">
            <h3>How close residuals get to the true health state</h3>
            <Oracle />
            <p className="note">Residuals close about 86% of the gap between the raw sensors and the oracle.</p>
          </div>
        </div>

        <div className="section-head" style={{ marginTop: 72 }}>
          <h2>Transfer without target labels: <span className="nowrap">C-MAPSS to N-CMAPSS</span></h2>
          <p className="lead">
            The models were trained on C-MAPSS only (FD002 and FD004) and tested on N-CMAPSS without seeing any of its labels.
            The shared representation is again the residual features.
          </p>
        </div>
        <div className="two-col">
          <div className="panel"><Transfer /></div>
          <div>
            <p className="callout">
              RF and the LSTM are significantly better than an uninformed constant prediction (34 and 29 of 39 engines).
              Boosting, Ridge and CNN1D did not transfer; CNN1D is even worse than the constant.
            </p>
            <p className="note" style={{ marginTop: 18 }}>
              Close to failure, even the models that transfer overestimate the remaining life: in the last 20% of life the
              LSTM is on average +0.20 late and RF +0.31. The error is about three times that of models trained on the target.
              Zero-shot transfer alone is not enough for maintenance decisions.
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
