// Shared pieces of the chart language: elevated card, hero number with a delta chip, segmented control,
// hover tooltip and a one-time entrance trigger.
import { useEffect, useRef, useState, type ReactNode, type Ref } from 'react'

export const INK = '#eceef3'
export const GRID = '#1c1f26'
export const MUTED = '#5b606b'

const CAPTURE = typeof location !== 'undefined' && new URLSearchParams(location.search).has('capture')

/** Adds the "on" class the first time the element is a third visible; CSS then grows the marks. */
export function useInView<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [on, setOn] = useState(CAPTURE)
  useEffect(() => {
    if (on || !ref.current) return
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setOn(true); io.disconnect() } }, { threshold: 0.25 })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [on])
  return { ref, on }
}

export type Tip = { left: number; top: number; body: ReactNode } | null

/** Tooltip positioned inside a card. Call show() with client coordinates. */
export function useTip() {
  const box = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<Tip>(null)
  const show = (clientX: number, clientY: number, body: ReactNode) => {
    const r = box.current?.getBoundingClientRect()
    if (!r) return
    setTip({ left: Math.max(8, Math.min(clientX - r.left + 14, r.width - 190)), top: Math.max(4, clientY - r.top - 12), body })
  }
  const hide = () => setTip(null)
  const el = tip && (
    <div className="tip" style={{ left: tip.left, top: tip.top }}>
      {tip.body}
    </div>
  )
  return { box, show, hide, el }
}

export function TipRow({ color, label, value }: { color?: string; label: string; value: ReactNode }) {
  return (
    <div className="tip-row">
      <span>{color && <i style={{ background: color }} />}{label}</span>
      <span>{value}</span>
    </div>
  )
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: readonly T[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => <button key={o} type="button" aria-pressed={o === value} onClick={() => onChange(o)}>{o}</button>)}
    </div>
  )
}

export function HeroNumber({ value, label, chip, tone = 'good' }: { value: ReactNode; label: ReactNode; chip?: ReactNode; tone?: 'good' | 'bad' | 'neutral' }) {
  return (
    <div className="hero-num">
      <b className="figure">{value}</b>
      <span className="hero-label">{label}</span>
      {chip && <span className={`chip-delta ${tone}`}>{chip}</span>}
    </div>
  )
}

export function Card({ title, desc, right, children, className = '', innerRef }: {
  title: ReactNode; desc?: ReactNode; right?: ReactNode; children: ReactNode; className?: string; innerRef?: Ref<HTMLDivElement>
}) {
  return (
    <div className={`card ${className}`} ref={innerRef}>
      <div className="card-head">
        <div>
          <h3 className="card-title">{title}</h3>
          {desc && <p className="card-desc">{desc}</p>}
        </div>
        {right}
      </div>
      {children}
    </div>
  )
}

export function Legend({ items }: { items: { color: string; label: string; ring?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label}><i style={it.ring ? { border: `1.5px dashed ${it.color}` } : { background: it.color }} />{it.label}</span>
      ))}
    </div>
  )
}
