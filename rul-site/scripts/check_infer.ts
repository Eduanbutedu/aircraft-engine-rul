// Checks the in-browser inference (src/lib/infer.ts) against Python, on every cycle of every test engine.
// Usage (from rul-site/, Node 22.6 or newer):
//   node --experimental-strip-types scripts/check_infer.ts ../app/data [reference_dir]
// Without reference_dir it compares with the saved site predictions in public/data (rounded to 0.1,
// so differences up to 0.05 are expected). With the reference_dir written by export_models.py it
// compares with the unrounded Python predictions; the expected difference is exactly 0.
import { readFileSync } from 'node:fs'
import { makeBundle, parseCmapss, predictEngine, type ModelMeta } from '../src/lib/infer.ts'

const [dataDir, refDir] = process.argv.slice(2)
if (!dataDir) throw new Error('usage: check_infer.ts <folder with test_FD00x.txt> [reference_dir]')
let failed = false

for (const s of ['FD001', 'FD002', 'FD003', 'FD004']) {
  const meta = JSON.parse(readFileSync(`public/models/${s}.json`, 'utf8')) as ModelMeta
  const raw = readFileSync(`public/models/${s}.bin`)
  const bundle = makeBundle(meta, raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength))
  const rows = parseCmapss(readFileSync(`${dataDir}/test_${s}.txt`, 'utf8'))

  const expected = new Map<string, [number, number | null]>()
  if (refDir) {
    const lines = readFileSync(`${refDir}/${s}.csv`, 'utf8').trim().split('\n')
    const h = lines[0].split(',')
    for (const l of lines.slice(1)) {
      const v = l.split(',').map(Number)
      expected.set(`${v[h.indexOf('unit')]}:${v[h.indexOf('cycle')]}`, [v[h.indexOf('XGBoost')], v[h.indexOf('LightGBM')]])
    }
  } else {
    const site = JSON.parse(readFileSync(`public/data/cmapss_${s}.json`, 'utf8')) as { engines: { unit: number; cycle: number[]; pred: Record<string, (number | null)[]> }[] }
    for (const e of site.engines) e.cycle.forEach((c, i) => expected.set(`${e.unit}:${c}`, [e.pred.XGBoost[i] as number, e.pred.LightGBM?.[i] ?? null]))
  }

  const units = [...new Set(rows.map((r) => r[0]))]
  let dx = 0, dl = 0, n = 0, ms = 0
  for (const u of units) {
    const p = predictEngine(bundle, rows.filter((r) => r[0] === u))
    ms += p.ms
    p.cycle.forEach((c, i) => {
      const e = expected.get(`${u}:${c}`)
      if (!e) throw new Error(`${s} engine ${u} cycle ${c}: no expected value`)
      dx = Math.max(dx, Math.abs(p.XGBoost[i] - e[0]))
      if (e[1] != null) dl = Math.max(dl, Math.abs(p.LightGBM[i] - e[1]))
      n++
    })
  }
  const tol = refDir ? 0 : 0.05 + 1e-9
  const ok = dx <= tol && dl <= tol
  failed ||= !ok
  console.log(`${s}: ${units.length} engines, ${n} cycles, max |diff| XGBoost ${dx.toExponential(2)}, LightGBM ${dl.toExponential(2)}, ${(ms / units.length).toFixed(1)} ms per engine ${ok ? 'OK' : 'FAIL'}`)
}
process.exit(failed ? 1 : 0)
