import { useEffect, useRef, useState } from 'react'
import { HALF_WIDTHS, HALF_WIDTH_BINS, type Subset } from '../data/summary'

export type Engine = {
  unit: number
  true_last: number
  cycle: number[]
  true: number[]
  pred: Record<string, (number | null)[]>
  sensors: Record<string, number[]>
}
export type SubsetData = { subset: Subset; cap: number; window: number; engines: Engine[] }

const cache = new Map<Subset, Promise<SubsetData>>()

export function loadSubset(subset: Subset): Promise<SubsetData> {
  if (!cache.has(subset)) {
    cache.set(subset, fetch(`${import.meta.env.BASE_URL}data/cmapss_${subset}.json`).then((r) => {
      if (!r.ok) throw new Error(`Could not load the data file: ${subset}`)
      return r.json()
    }))
  }
  return cache.get(subset)!
}

export function useSubset(subset: Subset) {
  const [data, setData] = useState<SubsetData | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    setData(null)
    loadSubset(subset).then((d) => alive && setData(d)).catch((e) => alive && setError(String(e.message ?? e)))
    return () => { alive = false }
  }, [subset])
  return { data, error }
}

export function halfWidth(model: 'XGBoost' | 'LSTM', subset: Subset, predicted: number) {
  const i = HALF_WIDTH_BINS.findIndex((b) => predicted < b)
  return HALF_WIDTHS[model][subset][i]
}

export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return { ref, width }
}

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Advances an index from 0 to length-1 at `rate` steps per second while `playing`. */
export function usePlayback(length: number, rate: number, opts: { loop?: boolean; autoplay?: boolean; startAtEnd?: boolean } = {}) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(!!opts.autoplay && !prefersReducedMotion())
  const raf = useRef(0)
  const last = useRef(0)
  const acc = useRef(0)

  useEffect(() => {
    setIndex(prefersReducedMotion() || opts.startAtEnd ? Math.max(0, length - 1) : 0)
    acc.current = 0
  }, [length, opts.startAtEnd])

  useEffect(() => {
    if (!playing || length < 2) return
    last.current = performance.now()
    const tick = (t: number) => {
      acc.current += ((t - last.current) / 1000) * rate
      last.current = t
      if (acc.current >= 1) {
        const steps = Math.floor(acc.current)
        acc.current -= steps
        setIndex((i) => {
          const next = i + steps
          if (next >= length - 1) {
            if (opts.loop) return next % length
            setPlaying(false)
            return length - 1
          }
          return next
        })
      }
      raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [playing, length, rate, opts.loop])

  const play = () => {
    if (index >= length - 1) setIndex(0)
    setPlaying(true)
  }
  return { index, setIndex, playing, play, pause: () => setPlaying(false) }
}

export const fmt = (v: number | null | undefined, d = 0) => (v == null ? '-' : v.toFixed(d))
