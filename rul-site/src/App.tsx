import Hero from './components/Hero'
import Explorer from './components/Explorer'
import Comparison from './components/Comparison'
import Shap from './components/Shap'
import Beyond from './components/Beyond'

function Mark() {
  return (
    <svg className="brand-mark" viewBox="0 0 20 20" aria-hidden="true">
      <circle cx="10" cy="10" r="8.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
      {[0, 60, 120, 180, 240, 300].map((a) => (
        <path key={a} d="M10 10 L10 3.2 Q12.4 4 12.6 6.4 Z" fill="currentColor" transform={`rotate(${a} 10 10)`} opacity=".85" />
      ))}
      <circle cx="10" cy="10" r="1.6" fill="var(--night)" />
    </svg>
  )
}

function Limits() {
  return (
    <section id="limits">
      <div className="wrap">
        <div className="section-head">
          <h2>Limits of the results</h2>
          <p className="lead">
            The explorer opens with engine 16 of FD003 because it is the most instructive case in this study. The record
            is 126 cycles long and the label says degradation starts at cycle 57, yet the sensors show no degradation in
            all 126 cycles. No model can predict a degradation it cannot see.
          </p>
        </div>
        <div className="limits">
          <div>
            <h3>Both datasets are simulations</h3>
            <p>C-MAPSS and N-CMAPSS come from NASA engine simulations. We have not shown that the results hold for real engines.</p>
          </div>
          <div>
            <h3>The label is an assumption</h3>
            <p>The remaining life is capped at 125 cycles, which assumes that degradation starts at the same point in every engine. Part of the error in mid-life comes from this.</p>
          </div>
          <div>
            <h3>Intervals are not guarantees</h3>
            <p>Intervals with a 90% target covered 87.6% to 92.0% of the test engines. Most misses are on the unsafe side: the true life is below the lower bound.</p>
          </div>
          <div>
            <h3>Small differences cannot be resolved</h3>
            <p>On the 100-engine test sets, the 95% interval of a single model is 4 to 6 cycles wide. Differences of a few tenths reported in the literature cannot be resolved on these sets, so we make no "best model" claim.</p>
          </div>
        </div>
      </div>
    </section>
  )
}

export default function App() {
  return (
    <>
      <header className="topbar">
        <div className="wrap">
          <a className="brand" href="#top"><Mark />Aircraft engine RUL prediction</a>
          <nav className="nav" aria-label="Sections">
            <a href="#explorer">Engine explorer</a>
            <a href="#comparison">Comparison</a>
            <a href="#explainability">Explainability</a>
            <a href="#ncmapss">N-CMAPSS</a>
            <a href="#limits">Limits</a>
          </nav>
        </div>
      </header>
      <main>
        <Hero />
        <Explorer />
        <Comparison />
        <Shap />
        <Beyond />
        <Limits />
      </main>
      <footer>
        <div className="wrap">
          <p>
            Hasan Canbaz and Esmanur Erbalc&#305;. Supervisor: Dr. Shahaboddin Daneshvar. Hasan Kalyoncu University, Computer
            Engineering, CENG499 graduation project, 2026.
          </p>
          <p>
            The models were trained in advance; this page only shows saved predictions. Predictions in the explorer come from
            the seed-0 models, interval widths from the mean of five seeds. Data: NASA C-MAPSS and N-CMAPSS (Saxena et al. 2008;
            Arias Chao et al. 2021).
          </p>
        </div>
      </footer>
    </>
  )
}
