// SVG path helpers for the chart marks.

/** Rounded-top column from the baseline (4px data end, square at the base). */
export function colPath(x: number, base: number, top: number, w: number) {
  const h = base - top, r = Math.min(3, w / 2, h)
  if (h <= 0) return ''
  return `M${x},${base}V${top + r}Q${x},${top} ${x + r},${top}H${x + w - r}Q${x + w},${top} ${x + w},${top + r}V${base}Z`
}

/** Horizontal bar from x0, rounded at the data end. */
export function barPath(x0: number, x1: number, y: number, h: number) {
  const w = x1 - x0, r = Math.min(h / 2, w)
  if (w <= 0) return ''
  return `M${x0},${y}H${x1 - r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 - r},${y + h}H${x0}Z`
}
