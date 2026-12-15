import { useEffect, useRef } from 'react'
import { prefersReducedMotion } from '../lib/data'

const BEATS = [
  { k: '01 / The engine', h: 'A two-spool turbofan', p: 'Air passes the fan, two compressors, the combustor and two turbines. NASA simulated hundreds of these engines until they failed.' },
  { k: '02 / The sensors', h: '21 sensors along the gas path', p: 'Temperatures, pressures and shaft speeds are recorded once per flight cycle. Fourteen of them carry information about wear.' },
  { k: '03 / The fault', h: 'The compressor slowly loses efficiency', p: 'As the high-pressure compressor degrades, T30 and T50 climb and the fuel ratio phi falls. The models learn this drift.' },
]

export default function EngineScene() {
  const ref = useRef<HTMLElement>(null)
  const reduced = prefersReducedMotion()

  useEffect(() => {
    let dispose: (() => void) | undefined
    let alive = true
    const capture = new URLSearchParams(location.search).has('capture')
    import('../three/scene').then(({ mountScene }) => {
      if (alive && ref.current) dispose = mountScene(ref.current, { reduced, capture })
    })
    return () => { alive = false; dispose?.() }
  }, [reduced])

  const beats = (
    <div className="beats wrap">
      {BEATS.map((b) => (
        <article className="beat" key={b.k}>
          <p className="eyebrow">{b.k}</p>
          <h2>{b.h}</h2>
          <p>{b.p}</p>
        </article>
      ))}
      <article className="beat">
        <p className="eyebrow">04 / The output</p>
        <h2>One number: cycles to failure</h2>
        <p className="rul-readout"><span data-rul>{reduced ? 21 : 125}</span><span>remaining cycles</span></p>
      </article>
    </div>
  )

  return (
    <section ref={ref} className={`scene${reduced ? ' static' : ''}`} id="engine" aria-label="How the engine is monitored">
      <div className="stage">
        <canvas aria-hidden="true" />
        <div className="labels" aria-hidden="true" />
        <div className="hero" id="top">
          <div className="wrap hero-grid">
            <div className="hero-copy" data-enter>
              <p className="eyebrow">CENG499 / NASA C-MAPSS and N-CMAPSS</p>
              <h1>How much life does this engine have left?</h1>
              <p className="lead">
                Eleven models read the sensors of an aircraft turbofan engine and estimate the flight cycles left before failure. Tested on 707
                engines, five seeds each, with engine-wise validation.
              </p>
              <div className="hero-actions">
                <a className="btn primary" href="#explorer">Explore an engine</a>
                <a className="btn ghost" href="#engine-story">How it works</a>
              </div>
            </div>
            <dl className="hero-facts" data-enter>
              <div><dt>Models</dt><dd data-count="11">11</dd></div>
              <div><dt>Test engines</dt><dd data-count="707">707</dd></div>
              <div><dt>N-CMAPSS subsets</dt><dd data-count="9">9</dd></div>
            </dl>
          </div>
          <div className="scroll-hint" aria-hidden="true">Scroll</div>
        </div>
        {!reduced && beats}
        <div className="progress" aria-hidden="true"><span /></div>
      </div>
      <div id="engine-story" className="anchor-mark" />
      {reduced && beats}
    </section>
  )
}
