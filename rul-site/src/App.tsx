import { useEffect, useState } from 'react'
import EngineScene from './components/EngineScene'
import Explorer from './components/Explorer'
import Analyze from './components/Analyze'
import Comparison from './components/Comparison'
import Shap from './components/Shap'
import Beyond from './components/Beyond'

const NAV = [
  ['#engine', 'The engine'],
  ['#explorer', 'Explorer'],
  ['#analyze', 'Analyze'],
  ['#comparison', 'Comparison'],
  ['#explainability', 'Explainability'],
  ['#ncmapss', 'N-CMAPSS'],
  ['#limits', 'Limits'],
] as const

const LIMITS = [
  ['Both datasets are simulations', 'C-MAPSS and N-CMAPSS come from NASA engine simulations. We have not shown that the results hold for real engines.'],
  ['The label is an assumption', 'The remaining life is capped at 125 cycles, which assumes that wear starts at the same point in every engine. Part of the mid-life error may come from this.'],
  ['Intervals are not guarantees', 'Intervals with a 90% target covered 87.6% to 92.0% of the test engines. Most misses are on the unsafe side: the true life is below the lower bound.'],
  ['Small differences cannot be resolved', 'On the 100-engine test sets the 95% interval of a single model is 4 to 6 cycles wide, so differences of a few tenths cannot be resolved. We make no "best model" claim.'],
] as const

function Nav() {
  const [open, setOpen] = useState(false)
  const [solid, setSolid] = useState(false)
  useEffect(() => {
    // transparent over the engine scene, solid once the results start
    const on = () => {
      const scene = document.getElementById('engine')
      setSolid(scrollY > (scene ? scene.offsetTop + scene.offsetHeight - 80 : innerHeight))
    }
    on()
    addEventListener('scroll', on, { passive: true })
    return () => removeEventListener('scroll', on)
  }, [])
  useEffect(() => {
    if (!open) return
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    addEventListener('keydown', esc)
    return () => removeEventListener('keydown', esc)
  }, [open])
  return (
    <header className={`nav${solid ? ' solid' : ''}${open ? ' open' : ''}`}>
      <div className="wrap">
        <a className="brand" href="#top" onClick={() => setOpen(false)}>Aircraft Engine RUL</a>
        <button type="button" className="menu-btn" aria-expanded={open} aria-controls="site-nav" onClick={() => setOpen((o) => !o)}>
          <span className="sr">Menu</span><i /><i />
        </button>
        <nav id="site-nav" aria-label="Sections">
          {NAV.map(([href, label]) => <a key={href} href={href} onClick={() => setOpen(false)}>{label}</a>)}
        </nav>
      </div>
    </header>
  )
}

export default function App() {
  return (
    <>
      <a className="skip" href="#explorer">Skip to the results</a>
      <Nav />
      <main>
        <EngineScene />
        <Explorer />
        <Analyze />
        <Comparison />
        <Shap />
        <Beyond />
        <section id="limits" className="section">
          <div className="wrap">
            <div className="section-head">
              <p className="eyebrow">Limits</p>
              <h2 className="h2">What these results do not show</h2>
            </div>
            <div className="grid-4">
              {LIMITS.map(([h, p], i) => (
                <div className="card limit" key={h}>
                  <span className="limit-n">0{i + 1}</span>
                  <h3 className="card-title">{h}</h3>
                  <p className="note">{p}</p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>
      <footer className="foot">
        <div className="wrap">
          <p>
            Hasan Canbaz and Esmanur Erbalc&#305;. Supervisor: Dr. Shahaboddin Daneshvar. Hasan Kalyoncu University, Computer
            Engineering, CENG499 graduation project, 2026.
          </p>
          <p>
            The models were trained in advance; nothing is trained on this page. The explorer shows saved predictions of the seed-0
            models (interval widths from the mean of five seeds); the Analyze section runs the seed-0 XGBoost and LightGBM models
            in the browser. Data: NASA C-MAPSS and N-CMAPSS (Saxena et al. 2008; Arias Chao
            et al. 2021). The 3D engine is a simplified illustration, not a model of the simulated engine.
          </p>
        </div>
      </footer>
    </>
  )
}
