# Aircraft engine RUL results site

Static site that presents the CENG499 and journal results on C-MAPSS and N-CMAPSS. No model runs in the browser: all predictions were computed once in Colab (seed 0 models from `app/models`) and stored in `public/data/*.json`. Summary numbers are in `src/data/summary.ts`, copied from `results/`.

## Run locally
    npm install
    npm run dev        # development server
    npm run build      # production build into dist/
    npm run preview    # serve dist/ (works offline)

## Deploy (Vercel)
    npx vercel --prod

## Structure
- `src/components/EngineScene.tsx` and `src/three/`: the scroll-driven 3D engine at the top. three.js, GSAP ScrollTrigger and Lenis are loaded in a separate chunk after the page text. The engine is a simplified procedural model drawn in code, not a model of the simulated engine. With `prefers-reduced-motion` the scene is a single still frame.
- `src/components/Explorer.tsx`, `Comparison.tsx`, `Shap.tsx`, `Beyond.tsx`: the result sections. Charts are hand-written SVG with d3-scale and d3-shape; shared pieces are in `src/lib/chart.tsx`.
- Model colours are in `src/data/summary.ts` and were checked for contrast and colour-blind separation on the dark card surface.

Search engines are blocked (`robots.txt`, `noindex` meta tag and `X-Robots-Tag` header in `vercel.json`). `vercel.json` also sets a strict Content-Security-Policy and the usual security headers; fonts are kept as separate files so that `font-src 'self'` is enough.
