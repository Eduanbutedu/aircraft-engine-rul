// A procedural two-spool high-bypass turbofan (no external model, no licence issues).
// Built along +Y (fan at +Y), then turned so the fan faces -X. Every module is a group that
// slides along the axis for the exploded view; sensor and part labels hang on those groups.
import * as THREE from 'three'

// ---------- materials ----------
const phys = (o: THREE.MeshPhysicalMaterialParameters) => new THREE.MeshPhysicalMaterial({ metalness: 0.9, roughness: 0.3, ...o })
function materials() {
  return {
    titanium: phys({ color: 0xc9ced5, roughness: 0.24, clearcoat: 0.3, clearcoatRoughness: 0.2 }),
    steel: phys({ color: 0xb4bbc4, roughness: 0.28 }),
    stator: phys({ color: 0x7f8894, roughness: 0.4 }),
    hot: phys({ color: 0x8a6a4e, roughness: 0.38, metalness: 0.8 }), // heat-tinted turbine blades
    dark: phys({ color: 0x2a2f36, roughness: 0.45, metalness: 0.7 }),
    cowl: phys({ color: 0x1a1e24, roughness: 0.38, metalness: 0.5, clearcoat: 0.5, clearcoatRoughness: 0.25, transparent: true, side: THREE.DoubleSide }),
    liner: phys({ color: 0x4a515b, roughness: 0.55, metalness: 0.6, transparent: true, side: THREE.DoubleSide }),
    casing: phys({ color: 0x6b7480, roughness: 0.35, metalness: 0.85, transparent: true, side: THREE.DoubleSide }),
    pipe: phys({ color: 0x9aa2ac, roughness: 0.25 }),
    brass: phys({ color: 0xb08d57, roughness: 0.3 }),
    flame: new THREE.MeshStandardMaterial({ color: 0x1a0800, emissive: 0xff5a14, emissiveIntensity: 2.2, roughness: 0.7 }),
  }
}

// ---------- geometry helpers ----------
function lathe(points: [number, number][], mat: THREE.Material, segs = 128) {
  return new THREE.Mesh(new THREE.LatheGeometry(points.map(([r, y]) => new THREE.Vector2(r, y)), segs), mat)
}

/** Cambered, twisted, optionally swept airfoil blade. Radial along +X, axial along +Y. */
type BladeOpts = { rIn: number; rOut: number; chordRoot: number; chordTip: number; twistRoot: number; twistTip: number; camber?: number; thick?: number; sweep?: number; segR?: number; segC?: number }
function bladeGeometry({ rIn, rOut, chordRoot, chordTip, twistRoot, twistTip, camber = 0.06, thick = 0.08, sweep = 0, segR = 12, segC = 10 }: BladeOpts) {
  const pos: number[] = [], idx: number[] = []
  const ring = segC * 2 // points around the section (suction then pressure)
  for (let i = 0; i <= segR; i++) {
    const t = i / segR, r = rIn + (rOut - rIn) * t
    const c = chordRoot + (chordTip - chordRoot) * t
    const th = twistRoot + (twistTip - twistRoot) * t
    const sw = sweep * t * t
    for (let k = 0; k < ring; k++) {
      const up = k < segC
      const j = up ? k : ring - 1 - k
      const s = j / (segC - 1) - 0.5 // -0.5 .. 0.5 along the chord
      const camb = camber * c * (1 - 4 * s * s)
      const half = 0.5 * thick * c * Math.sqrt(Math.max(0, 1 - 4 * s * s)) * (1 - 0.35 * (s + 0.5))
      const u = s * c, w = camb + (up ? half : -half)
      const y = u * Math.cos(th) - w * Math.sin(th) - sw
      const z = u * Math.sin(th) + w * Math.cos(th)
      pos.push(r, y, z)
    }
  }
  for (let i = 0; i < segR; i++) for (let k = 0; k < ring; k++) {
    const a = i * ring + k, b = i * ring + ((k + 1) % ring), c2 = a + ring, d = b + ring
    idx.push(a, c2, b, b, c2, d)
  }
  const tip = segR * ring // cap the tip
  for (let k = 1; k < segC - 1; k++) idx.push(tip + k, tip + k + 1, tip + ring - 1 - k)
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  g.setIndex(idx); g.computeVertexNormals()
  return g
}

function bladeRow(opts: BladeOpts, n: number, mat: THREE.Material, phase = 0) {
  const geo = bladeGeometry(opts)
  const inst = new THREE.InstancedMesh(geo, mat, n)
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0)
  for (let i = 0; i < n; i++) {
    q.setFromAxisAngle(up, ((i + phase) / n) * Math.PI * 2)
    m.compose(new THREE.Vector3(), q, new THREE.Vector3(1, 1, 1)); inst.setMatrixAt(i, m)
  }
  return inst
}

/** Rotor stages with stator rows in between. Returns { rotor, stators } groups. */
type SpoolOpts = { y0: number; y1: number; count: number; rOut0: number; rOut1: number; rIn0: number; rIn1: number; nRot: number; nStat: number; chord: number; twist: [number, number]; mats: THREE.Material; statorMat?: THREE.Material }
function spool({ y0, y1, count, rOut0, rOut1, rIn0, rIn1, nRot, nStat, chord, twist, mats, statorMat }: SpoolOpts) {
  const rotor = new THREE.Group(), stators = new THREE.Group()
  const step = count > 1 ? (y1 - y0) / (count - 1) : 0
  for (let k = 0; k < count; k++) {
    const t = count === 1 ? 0 : k / (count - 1)
    const rIn = rIn0 + (rIn1 - rIn0) * t, rOut = rOut0 + (rOut1 - rOut0) * t, y = y0 + step * k
    const row = bladeRow({ rIn, rOut, chordRoot: chord * 1.15, chordTip: chord, twistRoot: twist[0], twistTip: twist[1], camber: 0.07, thick: 0.1 }, nRot, mats)
    row.position.y = y
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(rIn, rIn, chord * 1.1, 64), mats); disc.position.y = y
    rotor.add(row, disc)
    if (statorMat) {
      const st = bladeRow({ rIn: rIn * 1.02, rOut: rOut * 1.04, chordRoot: chord * 0.9, chordTip: chord * 0.9, twistRoot: -twist[0] * 0.8, twistTip: -twist[0] * 0.8, camber: -0.05, thick: 0.09 }, nStat, statorMat, 0.5)
      st.position.y = y + step * 0.5
      stators.add(st)
    }
  }
  return { rotor, stators }
}

// ---------- engine ----------
export type Anchor = { obj: THREE.Object3D; text: string; kind: 'part' | 'sensor'; order: number; hot?: boolean }

export function buildEngine() {
  const M = materials()
  const root = new THREE.Group()
  const axis = new THREE.Group(); axis.rotation.z = Math.PI / 2; root.add(axis)
  const parts: Record<string, THREE.Group> = {}
  const module = (name: string, dir: number) => { const g = new THREE.Group(); g.userData.dir = dir; axis.add(g); parts[name] = g; return g }

  // --- fan module: wide-chord swept fan, spinner, bypass outlet guide vanes
  const fanMod = module('fan', 1.7)
  const fan = new THREE.Group()
  fan.add(bladeRow({ rIn: 0.2, rOut: 1.0, chordRoot: 0.3, chordTip: 0.46, twistRoot: 0.35, twistTip: 1.15, camber: 0.08, thick: 0.07, sweep: 0.14, segR: 16, segC: 12 }, 22, M.titanium))
  fan.add(new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.22, 0.34, 64), M.titanium))
  const spinner = lathe([[0, 0.62], [0.05, 0.6], [0.12, 0.5], [0.18, 0.35], [0.215, 0.18], [0.22, 0.1]], M.dark)
  const swirl = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.006, 8, 32), M.titanium); swirl.rotation.x = Math.PI / 2; swirl.position.y = 0.6
  fan.add(spinner, swirl)
  fan.position.y = 2.3
  const ogv = bladeRow({ rIn: 0.66, rOut: 1.02, chordRoot: 0.14, chordTip: 0.16, twistRoot: -0.25, twistTip: -0.3, camber: -0.05, thick: 0.08 }, 44, M.stator, 0.5)
  ogv.position.y = 1.86
  const fanCase = lathe([[1.03, 2.62], [1.04, 2.0], [1.04, 1.7]], M.liner)
  fanMod.add(fan, ogv, fanCase)

  // --- low-pressure compressor (booster)
  const lpcMod = module('lpc', 1.05)
  const lpc = spool({ y0: 1.74, y1: 1.44, count: 3, rOut0: 0.6, rOut1: 0.56, rIn0: 0.32, rIn1: 0.34, nRot: 34, nStat: 40, chord: 0.075, twist: [0.5, 0.9], mats: M.steel, statorMat: M.stator })
  lpcMod.add(lpc.rotor, lpc.stators)

  // --- high-pressure compressor
  const hpcMod = module('hpc', 0.45)
  const hpcMat = M.steel.clone() as THREE.MeshPhysicalMaterial
  const hpc = spool({ y0: 1.2, y1: 0.24, count: 8, rOut0: 0.48, rOut1: 0.355, rIn0: 0.27, rIn1: 0.29, nRot: 42, nStat: 50, chord: 0.06, twist: [0.55, 0.85], mats: hpcMat, statorMat: M.stator })
  hpcMod.add(hpc.rotor, hpc.stators)

  // --- combustor: annular liner, fuel injectors, flame ring
  const combMod = module('comb', 0)
  const comb = lathe([[0.3, 0.12], [0.36, 0.06], [0.44, 0.0], [0.46, -0.28], [0.4, -0.46], [0.31, -0.5]], M.dark)
  const flame = new THREE.Mesh(new THREE.TorusGeometry(0.375, 0.045, 20, 96), M.flame); flame.rotation.x = Math.PI / 2; flame.position.y = -0.15
  const inj = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.012, 0.012, 0.16, 8), M.brass, 20)
  const mtx = new THREE.Matrix4()
  for (let i = 0; i < 20; i++) { const a = (i / 20) * Math.PI * 2; mtx.makeRotationZ(Math.PI / 2).premultiply(new THREE.Matrix4().makeRotationY(-a)).setPosition(Math.cos(a) * 0.47, 0.02, Math.sin(a) * 0.47); inj.setMatrixAt(i, mtx) }
  combMod.add(comb, flame, inj)

  // --- turbines (heat-tinted HP, steel LP)
  const hptMod = module('hpt', -0.5)
  const hpt = spool({ y0: -0.62, y1: -0.82, count: 2, rOut0: 0.43, rOut1: 0.45, rIn0: 0.29, rIn1: 0.3, nRot: 46, nStat: 36, chord: 0.07, twist: [-0.7, -1.0], mats: M.hot, statorMat: M.stator })
  hptMod.add(hpt.rotor, hpt.stators)
  const lptMod = module('lpt', -1.05)
  const lpt = spool({ y0: -1.0, y1: -1.62, count: 5, rOut0: 0.48, rOut1: 0.57, rIn0: 0.31, rIn1: 0.33, nRot: 52, nStat: 56, chord: 0.06, twist: [-0.6, -0.95], mats: M.steel, statorMat: M.stator })
  lptMod.add(lpt.rotor, lpt.stators)

  // --- exhaust: core nozzle with chevrons and plug
  const nozMod = module('noz', -1.7)
  const nozzle = lathe([[0.64, -1.78], [0.63, -2.1], [0.55, -2.45], [0.52, -2.45], [0.6, -2.1], [0.61, -1.78]], M.dark)
  const plug = lathe([[0.3, -1.8], [0.31, -2.1], [0.24, -2.45], [0.12, -2.7], [0, -2.82]], M.steel)
  const chev = new THREE.InstancedMesh(new THREE.ConeGeometry(0.045, 0.12, 3), M.dark, 14)
  for (let i = 0; i < 14; i++) { const a = (i / 14) * Math.PI * 2; mtx.makeRotationX(Math.PI).premultiply(new THREE.Matrix4().makeRotationY(-a)).setPosition(Math.cos(a) * 0.535, -2.5, Math.sin(a) * 0.535); chev.setMatrixAt(i, mtx) }
  nozMod.add(nozzle, plug, chev)

  // --- shafts (static in the exploded view)
  const lp = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 4.6, 32), M.pipe); lp.position.y = 0.15
  const hp = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 2.15, 48), M.steel); hp.position.y = 0.2
  axis.add(lp, hp)

  // --- shells: nacelle with rounded lip, core casing with flanges, pipes, gearbox, pylon
  const shell = new THREE.Group(); axis.add(shell)
  const nacelle = lathe([
    [1.03, 2.62], [1.0, 2.7], [1.02, 2.78], [1.08, 2.81], [1.15, 2.79], [1.2, 2.7], [1.23, 2.45], [1.24, 2.0],
    [1.2, 1.4], [1.13, 0.9], [1.05, 0.55], [1.02, 0.55], [1.09, 0.95], [1.12, 1.6], [1.08, 2.2], [1.04, 2.55]], M.cowl)
  const coreCowl = lathe([[0.66, 1.7], [0.7, 1.4], [0.68, 0.6], [0.62, -0.4], [0.64, -1.2], [0.65, -1.78]], M.casing)
  shell.add(nacelle, coreCowl)
  for (const y of [1.55, 1.05, 0.45, -0.15, -0.7, -1.3]) {
    const r = y > 1 ? 0.7 : y > -0.4 ? 0.66 : 0.645
    const fl = new THREE.Mesh(new THREE.TorusGeometry(r, 0.012, 8, 96), M.pipe); fl.rotation.x = Math.PI / 2; fl.position.y = y; shell.add(fl)
  }
  for (const [a, rr] of [[0.6, 0.72], [2.2, 0.73], [3.6, 0.72], [5.0, 0.73]]) {
    const pts = [1.5, 0.9, 0.2, -0.5, -1.2].map((y, i) => new THREE.Vector3(Math.cos(a + i * 0.06) * (rr - (i === 2 ? 0.04 : 0)), y, Math.sin(a + i * 0.06) * (rr - (i === 2 ? 0.04 : 0))))
    shell.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 48, 0.018, 8), M.pipe))
  }
  const gearbox = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.5, 0.16), M.dark); gearbox.position.set(-0.7, 0.9, 0.0); shell.add(gearbox)

  // ---------- labels ----------
  const anchors: Anchor[] = []
  const plabel = (part: string, y: number, r: number, text: string) => { const o = new THREE.Object3D(); o.position.set(-r, y, 0); parts[part].add(o); anchors.push({ obj: o, text, kind: 'part', order: 0 }) }
  plabel('fan', 2.3, 1.3, 'Fan'); plabel('lpc', 1.6, 0.85, 'LP compressor'); plabel('hpc', 0.7, 0.75, 'HP compressor')
  plabel('comb', -0.2, 0.75, 'Combustor'); plabel('hpt', -0.72, 0.75, 'HP turbine'); plabel('lpt', -1.3, 0.85, 'LP turbine'); plabel('noz', -2.3, 0.85, 'Nozzle')
  const slabel = (part: string, y: number, r: number, text: string, order: number, hot = false) => { const o = new THREE.Object3D(); o.position.set(r + (order % 2 ? 0.75 : 0.25), y, 0); parts[part].add(o); anchors.push({ obj: o, text, kind: 'sensor', order, hot }) }
  slabel('fan', 2.3, 0.2, 'Nf  fan speed', 0); slabel('lpc', 1.44, 0.6, 'T24', 1); slabel('hpc', 0.24, 0.4, 'T30  Ps30', 2, true)
  slabel('hpc', 0.8, 0.28, 'Nc  core speed', 3); slabel('comb', -0.25, 0.45, 'phi  fuel ratio', 4, true); slabel('lpt', -1.62, 0.57, 'T50', 5, true); slabel('fan', 1.9, 1.0, 'BPR  bypass', 6)

  const heatColor = new THREE.Color(0xff6a1a)
  return {
    root, anchors,
    spin(dt: number) { const lo = dt * 2.0, hi = dt * 4.2; fan.rotation.y += lo; lpc.rotor.rotation.y += lo; lpt.rotor.rotation.y += lo; hpc.rotor.rotation.y += hi; hpt.rotor.rotation.y += hi },
    setExplode(e: number) { for (const p of Object.values(parts)) p.position.y = p.userData.dir * e * 0.9 },
    setShell(n: number, c: number) {
      M.cowl.opacity = n; M.liner.opacity = n; nacelle.visible = n > 0.02; fanCase.visible = n > 0.02
      M.casing.opacity = c; coreCowl.visible = c > 0.02; for (const ch of shell.children) if (ch !== nacelle && ch !== coreCowl) ch.visible = c > 0.5
      M.cowl.depthWrite = n > 0.95; M.casing.depthWrite = c > 0.95; M.liner.depthWrite = n > 0.95
    },
    setHeat(h: number) { hpcMat.emissive = heatColor; hpcMat.emissiveIntensity = h * 1.4; M.flame.emissiveIntensity = 2.2 + h * 2.0 },
  }
}
