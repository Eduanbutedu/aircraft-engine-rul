import { scaleLinear } from 'd3-scale'
import { MODEL_COLORS, NCMAPSS, ORACLE, TRANSFER, TRANSFER_CONSTANT, TRANSFER_INDOMAIN } from '../data/summary'
import { useSize } from '../lib/data'
import { Card, GRID, HeroNumber, INK, Legend, MUTED, TipRow, useInView, useTip } from '../lib/chart'
import { barPath, colPath } from '../lib/paths'

const RAW = '#3a3e47'
const GOOD = '#5fd3b0'
const drop = (r: { raw: number; residual: number }) => 1 - r.residual / r.raw
const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); const k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2 }

function Pairs() {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const w = Math.max(300, width), h = 250, m = { l: 28, r: 4, t: 24, b: 28 }
  const band = (w - m.l - m.r) / NCMAPSS.length
  const bw = Math.max(5, Math.min(10, band * 0.24))
  const narrow = band < 46
  const y = scaleLinear().domain([0, 26]).range([h - m.b, m.t])
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={h} role="img" aria-label="Test RMSE with raw sensors and with residual features on the nine N-CMAPSS subsets">
          {[0, 10, 20].map((t) => (
            <g key={t}>
              <line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} stroke={GRID} />
              <text className="ax" x={m.l - 6} y={y(t) + 4} textAnchor="end">{t}</text>
            </g>
          ))}
          {NCMAPSS.map((r, i) => {
            const cx = m.l + band * i + band / 2
            return (
              <g key={r.subset} onPointerMove={(e) => tip.show(e.clientX, e.clientY, (
                <><div className="tip-title">{r.subset}</div><TipRow color="#6b6f7b" label="Raw sensors" value={r.raw.toFixed(2)} /><TipRow color={INK} label="Residual features" value={r.residual.toFixed(2)} /><TipRow label="Change" value={`-${(drop(r) * 100).toFixed(0)}%`} /></>
              ))} onPointerLeave={tip.hide}>
                <rect x={cx - band / 2} y={m.t} width={band} height={h - m.t - m.b} fill="transparent" />
                <path className="grow" style={{ transitionDelay: `${i * 0.05}s` }} d={colPath(cx - bw - 1, y(0), y(r.raw), bw)} fill={RAW} />
                <path className="grow" style={{ transitionDelay: `${i * 0.05 + 0.08}s` }} d={colPath(cx + 1, y(0), y(r.residual), bw)} fill={INK} />
                <text className="ax" x={cx} y={y(r.raw) - 7} textAnchor="middle" style={{ fill: GOOD, fontSize: narrow ? 9.5 : undefined }}>-{(drop(r) * 100).toFixed(0)}%</text>
                <text className="ax" x={cx} y={h - 8} textAnchor="middle" style={{ fill: '#a2a6b2' }}>{narrow ? r.subset.slice(2) : r.subset}</text>
              </g>
            )
          })}
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

function Oracle() {
  const max = 18
  return (
    <div className="hbars">
      {ORACLE.map((o, i) => (
        <div key={o.label} className="hbar">
          <div className="hbar-top"><span style={{ color: o.measurable ? INK : '#8b8f9a' }}>{o.label}</span><span className="num">{o.value.toFixed(2)}</span></div>
          <div className="hbar-track">
            <div className={`hbar-fill growx${o.measurable ? '' : ' ghost'}`} style={{ width: `${(o.value / max) * 100}%`, transitionDelay: `${i * 0.08}s` }} />
          </div>
        </div>
      ))}
    </div>
  )
}

function Transfer() {
  const { ref, width } = useSize<HTMLDivElement>()
  const tip = useTip()
  const narrow = width < 420
  const w = Math.max(300, width), row = 32, top = 26, lw = 80, rw = narrow ? 44 : 56
  const h = top + TRANSFER.length * row + 22
  const x = scaleLinear().domain([0, 0.42]).range([lw, w - rw])
  return (
    <div className="plot" ref={tip.box}>
      <div ref={ref}>
        <svg width="100%" height={h} role="img" aria-label="Median error of each model in zero-shot transfer with two ways of scaling the target data, against a constant prediction">
          <rect x={x(TRANSFER_INDOMAIN.min)} width={x(TRANSFER_INDOMAIN.max) - x(TRANSFER_INDOMAIN.min)} y={top - 6} height={TRANSFER.length * row} fill={GOOD} opacity=".12" />
          <text className="ax" x={x(TRANSFER_INDOMAIN.min)} y={top - 12} style={{ fill: GOOD }}>{narrow ? 'in-domain' : 'trained on the target'}</text>
          <line x1={x(TRANSFER_CONSTANT)} x2={x(TRANSFER_CONSTANT)} y1={top - 6} y2={top + TRANSFER.length * row} stroke="#ffb070" strokeDasharray="3 4" />
          <text className="ax" x={x(TRANSFER_CONSTANT)} y={top - 12} textAnchor="middle" style={{ fill: '#ffb070' }}>constant</text>
          {[0, 0.1, 0.2, 0.3, 0.4].map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top - 6} y2={top + TRANSFER.length * row} stroke={GRID} />
              <text className="ax" x={x(t)} y={h - 4} textAnchor="middle">{t.toFixed(1)}</text>
            </g>
          ))}
          {TRANSFER.map((r, i) => {
            const cy = top + i * row + row / 2
            return (
              <g key={r.model} onPointerMove={(e) => tip.show(e.clientX, e.clientY, (
                <><div className="tip-title">{r.model}</div><TipRow color="#6b6f7b" label="Test engines in the scaling" value={r.planned.toFixed(3)} /><TipRow color={INK} label="Development engines only" value={r.devOnly.toFixed(3)} /><TipRow label="Beats constant" value={`${r.better} of 39`} /><TipRow label="Holm p" value={r.p < 0.001 ? '< 0.001' : r.p.toFixed(2)} /><TipRow label="Late, last 20%" value={`+${r.late.toFixed(2)}`} /></>
              ))} onPointerLeave={tip.hide}>
                <rect x={0} y={cy - row / 2} width={w} height={row} fill="transparent" />
                <circle cx={6} cy={cy} r={3.5} fill={MODEL_COLORS[r.model] ?? MUTED} />
                <text className="lab" x={16} y={cy + 4} style={{ fill: INK }}>{r.model}</text>
                <path className="growx" style={{ transitionDelay: `${i * 0.05}s` }} d={barPath(x(0), x(r.planned), cy - 7, 6)} fill={RAW} />
                <path className="growx" style={{ transitionDelay: `${i * 0.05 + 0.08}s` }} d={barPath(x(0), x(r.devOnly), cy + 1, 6)} fill={INK} />
                <text className="val" x={w - 2} y={cy + 4} textAnchor="end" style={{ fill: INK }}>{r.better}/39</text>
              </g>
            )
          })}
        </svg>
      </div>
      {tip.el}
    </div>
  )
}

export default function Beyond() {
  const v1 = useInView<HTMLElement>()
  const v2 = useInView<HTMLDivElement>()
  const med = median(NCMAPSS.map(drop))
  return (
    <section id="ncmapss" className="section" ref={v1.ref}>
      <div className="wrap">
        <div className="section-head">
          <p className="eyebrow">N-CMAPSS</p>
          <h2 className="h2">Closer to real flight conditions</h2>
          <p className="lead">
            In N-CMAPSS the engines fly real flight profiles. For each sensor we fitted what a healthy engine would read in the
            current condition, on the first 15 flights, and used the deviation from it as a feature.
          </p>
        </div>
        <div className={`grid-2 wide-left${v1.on ? ' on' : ''}`}>
          <Card title="Raw sensors against residual features" desc="Test RMSE per flight, best tree model, five seeds">
            <HeroNumber value={`-${Math.round(med * 100)}%`} label="median error change" chip={`all ${NCMAPSS.length} subsets improve`} />
            <Pairs />
            <Legend items={[{ color: RAW, label: 'Raw sensors' }, { color: INK, label: 'Residual features' }]} />
          </Card>
          <Card title="How close residuals get to the true health" desc="DS02, RF, test RMSE per flight">
            <HeroNumber value="86%" label="of the gap to the oracle closed" chip="using only measurable data" />
            <Oracle />
            <p className="note">Dashed bars use information that cannot be measured on a real engine.</p>
          </Card>
        </div>

        <div className="section-head" style={{ marginTop: 96 }}>
          <p className="eyebrow">Transfer</p>
          <h2 className="h2">C-MAPSS to N-CMAPSS without target labels</h2>
          <p className="lead">
            The models were trained on C-MAPSS only (FD002 and FD004) and tested on N-CMAPSS without seeing any of its labels.
            The shared representation is again the residual features.
          </p>
        </div>
        <div ref={v2.ref} className={`grid-2 wide-left${v2.on ? ' on' : ''}`}>
          <Card title="Zero-shot median error" desc="Fraction of remaining life, 39 test engines of the 9 subsets">
            <HeroNumber value={<>24<small>/39</small></>} label="engines where RF and the LSTM each beat a constant guess" chip="not significant" tone="bad" />
            <Transfer />
            <Legend items={[{ color: RAW, label: 'Scaling also uses the first 15 flights of the test engines' }, { color: INK, label: 'Scaling from development engines only (counts on the right)' }]} />
          </Card>
          <Card title="No reliable gain without target labels" desc="What the numbers mean for maintenance">
            <p className="body-text">
              In the planned test, RF and the LSTM were significantly better than a constant prediction, on 34 and 29 of 39
              engines. That scaling also used the first 15 flights of the test engines. With scaling from the development engines
              only, neither is significantly better, and the other four models are significantly worse.
            </p>
            <HeroNumber value="+0.30" label="RF, late in the last 20% of life" chip="unsafe side" tone="bad" />
            <p className="note">
              Close to failure both models overestimate the remaining life (LSTM +0.18, RF +0.30, as a fraction of total life).
              Tree models and the LSTM trained on the target had errors about three times lower, so zero-shot transfer cannot
              replace target data.
            </p>
          </Card>
        </div>
      </div>
    </section>
  )
}
