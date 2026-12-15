// The pinned engine scene: three.js renderer, scroll timeline (GSAP ScrollTrigger) and smooth scroll (Lenis).
// Loaded lazily by EngineScene.tsx so the page text appears before three.js arrives.
import * as THREE from 'three'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import Lenis from 'lenis'
import { buildEngine } from './engine'

gsap.registerPlugin(ScrollTrigger)

export function mountScene(root: HTMLElement, opts: { reduced: boolean; capture: boolean }) {
  const { reduced, capture } = opts
  const q = <T extends Element>(sel: string) => root.querySelector(sel) as T
  const canvas = q<HTMLCanvasElement>('canvas')
  const labelBox = q<HTMLDivElement>('.labels')
  const cleanups: (() => void)[] = []

  // ---------- renderer (optional: the timeline still runs without WebGL) ----------
  let renderer: THREE.WebGLRenderer | null = null
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: capture })
  } catch {
    root.classList.add('no-webgl')
  }
  const mobile = innerWidth <= 820
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100)
  const engine = buildEngine()
  scene.add(engine.root)
  let composer: EffectComposer | null = null
  if (renderer) {
    renderer.setPixelRatio(Math.min(devicePixelRatio, mobile ? 1.5 : 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 0.85
    const pmrem = new THREE.PMREMGenerator(renderer)
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
    scene.environmentIntensity = 0.38
    pmrem.dispose()
    const key = new THREE.DirectionalLight(0xdfe8ff, 1.3); key.position.set(-4, 6, 5)
    const rim = new THREE.DirectionalLight(0x3b8cff, 0.9); rim.position.set(5, -2, -6)
    scene.add(key, rim, new THREE.AmbientLight(0x404858, 0.5))
    // glow for the combustor and the heated compressor (desktop only)
    if (!mobile && !reduced) {
      composer = new EffectComposer(renderer)
      composer.addPass(new RenderPass(scene, camera))
      composer.addPass(new UnrealBloomPass(new THREE.Vector2(512, 512), 0.7, 0.55, 1.0))
      composer.addPass(new OutputPass())
    }
  }

  // ---------- labels (HTML, projected) ----------
  const labels = engine.anchors.map((a) => {
    const el = document.createElement('div')
    el.className = 'tag3d' + (a.kind === 'part' ? ' part' : '')
    // phones: short sensor names only, no part names (the step text explains them)
    el.textContent = mobile ? a.text.split('  ')[0] : a.text
    if (mobile && a.kind === 'part') el.hidden = true
    labelBox.appendChild(el)
    return { ...a, el }
  })
  cleanups.push(() => labels.forEach((l) => l.el.remove()))
  const v = new THREE.Vector3()
  function placeLabels() {
    const w = canvas.clientWidth, h = canvas.clientHeight
    for (const l of labels) {
      l.obj.getWorldPosition(v); v.project(camera)
      l.el.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) translate(-50%, ${l.kind === 'part' ? '14px' : '-100%'})`
    }
  }

  // ---------- state driven by scroll ----------
  const S = { yaw: -0.62, pitch: 0.2, dist: 12, tx: -2.9, ty: -0.25, explode: 0, nacelle: 1, casing: 1, heat: 0, partLabels: 0, sensors: 0, hot: 0 }
  function applyState() {
    // on phones the engine is smaller and sits in the top third, above the text
    const dist = mobile ? S.dist * 1.75 : S.dist
    const cx = Math.cos(S.pitch) * Math.sin(S.yaw) * dist
    const cy = Math.sin(S.pitch) * dist
    const cz = Math.cos(S.pitch) * Math.cos(S.yaw) * dist
    const tx = mobile ? S.tx * 0.1 : S.tx
    const ty = mobile ? S.ty - 5.6 : S.ty
    camera.position.set(cx + tx, cy + ty, cz)
    camera.lookAt(tx, ty, 0)
    engine.setExplode(S.explode)
    engine.setShell(S.nacelle, S.casing)
    engine.setHeat(S.heat)
    for (const l of labels) {
      l.el.style.opacity = String(l.kind === 'part' ? S.partLabels : S.sensors > l.order / 8 ? 1 : 0)
      l.el.classList.toggle('hot', !!l.hot && S.hot > 0.5)
    }
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight
    if (!w || !h) return
    renderer?.setSize(w, h, false)
    composer?.setSize(w, h)
    camera.aspect = w / h
    camera.fov = w < 820 ? 50 : 32
    camera.updateProjectionMatrix()
  }
  const ro = new ResizeObserver(resize)
  ro.observe(canvas)
  cleanups.push(() => ro.disconnect())
  resize()

  // ---------- smooth scroll ----------
  let lenis: Lenis | null = null
  const raf = (t: number) => lenis?.raf(t * 1000)
  if (!capture && !reduced) {
    lenis = new Lenis({ lerp: 0.09, anchors: true }) // anchor offset comes from scroll-margin-top in CSS
    lenis.on('scroll', ScrollTrigger.update)
    gsap.ticker.add(raf)
    gsap.ticker.lagSmoothing(0)
    cleanups.push(() => { gsap.ticker.remove(raf); lenis?.destroy() })
  }

  // ---------- scroll timeline ----------
  const beats = [...root.querySelectorAll<HTMLElement>('.beat')]
  const hero = q<HTMLElement>('.hero')
  const rul = q<HTMLElement>('[data-rul]')
  const prog = q<HTMLElement>('.progress span')
  const counter = { v: 125 }
  let tl: gsap.core.Timeline | null = null
  let st: ScrollTrigger | null = null
  let active = true

  if (!reduced) {
    gsap.set(beats, { autoAlpha: 0 })
    tl = gsap.timeline({ defaults: { ease: 'none' } })
    tl.to(hero, { autoAlpha: 0, y: -40, duration: 0.6 }, 0)
      .to(S, { yaw: 0, pitch: 0.06, dist: 11.5, tx: 0, ty: -0.75, duration: 1.2, ease: 'power1.inOut' }, 0.2)
      .to(beats[0], { autoAlpha: 1, duration: 0.3 }, 0.9).to(beats[0], { autoAlpha: 0, duration: 0.3 }, 2.0)
      // open the engine
      .to(S, { nacelle: 0.06, casing: 0.1, duration: 0.6 }, 1.6)
      .to(S, { explode: 1, dist: 13.2, duration: 1.2, ease: 'power2.inOut' }, 1.8)
      .to(S, { partLabels: 1, duration: 0.4 }, 2.6)
      .to(beats[1], { autoAlpha: 1, duration: 0.3 }, 2.6)
      .to(S, { sensors: 1, duration: 1.0 }, 2.8)
      .to(beats[1], { autoAlpha: 0, duration: 0.3 }, 4.0)
      // the fault: the HP compressor heats up
      .to(S, { yaw: 0.35, pitch: 0.18, dist: 12.6, tx: -0.3, ty: -0.85, duration: 1.0, ease: 'power1.inOut' }, 4.0)
      .to(S, { heat: 1, hot: 1, duration: 0.8 }, 4.3)
      .to(beats[2], { autoAlpha: 1, duration: 0.3 }, 4.3).to(beats[2], { autoAlpha: 0, duration: 0.3 }, 5.6)
      // close it again and count down
      .to(S, { partLabels: 0, sensors: 0, duration: 0.3 }, 5.6)
      .to(S, { explode: 0, nacelle: 1, casing: 1, yaw: -0.9, pitch: 0.2, dist: 12, tx: -2.9, ty: -0.35, duration: 1.2, ease: 'power2.inOut' }, 5.7)
      .to(beats[3], { autoAlpha: 1, duration: 0.3 }, 6.2)
      .to(counter, { v: 21, duration: 1.0, onUpdate: () => { rul.textContent = String(Math.round(counter.v)) } }, 6.3)
      .to(S, { heat: 0.35, duration: 0.6 }, 6.6)
      .to({}, { duration: 0.4 })

    st = ScrollTrigger.create({
      trigger: root, start: 'top top', end: 'bottom bottom',
      animation: tl, scrub: capture ? true : 0.6,
      onUpdate: (self) => { prog.style.height = `${self.progress * 100}%` },
    })
    // stop rendering once the scene has scrolled away
    const vis = ScrollTrigger.create({ trigger: root, start: 'top bottom', end: 'bottom top', onToggle: (self) => { active = self.isActive } })
    cleanups.push(() => { st?.kill(); vis.kill(); tl?.kill() })

    // hero entrance (once)
    if (!capture) {
      const intro = gsap.timeline()
      intro.from(root.querySelectorAll('[data-enter]'), { y: 28, autoAlpha: 0, duration: 1.1, stagger: 0.15, ease: 'power3.out', delay: 0.15 }, 0)
        .from(engine.root.rotation, { y: -0.9, duration: 2.2, ease: 'power3.out' }, 0)
      root.querySelectorAll<HTMLElement>('[data-count]').forEach((el) => {
        const o = { v: 0 }
        intro.to(o, { v: Number(el.dataset.count), duration: 1.6, ease: 'power2.out', onUpdate: () => { el.textContent = String(Math.round(o.v)) } }, 0.4)
      })
      cleanups.push(() => { intro.kill() })
    }
  }

  // ---------- render loop ----------
  let prev = performance.now()
  function frame() {
    const now = performance.now()
    const dt = Math.min((now - prev) / 1000, 0.05)
    prev = now
    if (!active || !renderer) return
    if (!reduced) engine.spin(capture ? 0.02 : dt)
    applyState(); placeLabels()
    if (composer) composer.render(); else renderer.render(scene, camera)
  }
  gsap.ticker.add(frame)
  cleanups.push(() => gsap.ticker.remove(frame))
  if (capture) (window as unknown as { __frame: () => void }).__frame = frame
  if (reduced) frame() // one still frame

  root.classList.add('ready')
  return () => {
    cleanups.reverse().forEach((f) => f())
    root.classList.remove('ready')
    scene.traverse((o) => {
      const m = o as THREE.Mesh
      m.geometry?.dispose()
      const mat = m.material as THREE.Material | THREE.Material[] | undefined
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose()); else mat?.dispose()
    })
    scene.environment?.dispose()
    composer?.dispose()
    renderer?.dispose()
  }
}
