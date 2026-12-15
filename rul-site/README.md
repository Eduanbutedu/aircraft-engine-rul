# Aircraft engine RUL results site

Static site that presents the CENG499 and journal results on C-MAPSS and N-CMAPSS. The engine explorer shows predictions computed once in Colab (seed 0 models from `app/models`) and stored in `public/data/*.json`. Summary numbers are in `src/data/summary.ts`, copied from `results/`.

The Analyze section runs the seed-0 XGBoost and LightGBM models in the browser (`src/lib/infer.ts`): per-condition normalisation, rolling window features (the same Kahan-compensated rolling sum as pandas), MinMax scaling and the exported trees in `public/models/`. Sample engines are in `public/samples/`. `scripts/export_models.py` writes both from `app/`; `scripts/check_infer.ts` compares the JavaScript predictions with Python on all 707 test engines (difference 0 against the unrounded reference, at most 0.05 against the rounded site data).

## Run locally
    npm install
    npm run dev        # development server
    npm run build      # production build into dist/
    npm run preview    # serve dist/ (works offline)

## Deploy (Vercel)
    npx vercel --prod

## Structure
- `src/components/EngineScene.tsx` and `src/three/`: the scroll-driven 3D engine at the top. three.js, GSAP ScrollTrigger and Lenis are loaded in a separate chunk after the page text. The engine is a simplified procedural model drawn in code, not a model of the simulated engine. With `prefers-reduced-motion` the scene is a single still frame.
- `src/components/Analyze.tsx`: in-browser prediction on a sample engine or a user file (read locally, never uploaded).
- `src/components/Explorer.tsx`, `Comparison.tsx`, `Shap.tsx`, `Beyond.tsx`: the result sections. Charts are hand-written SVG with d3-scale and d3-shape; shared pieces are in `src/lib/chart.tsx`.
- Model colours are in `src/data/summary.ts` and were checked for contrast and colour-blind separation on the dark card surface.

Search engines are blocked (`robots.txt`, `noindex` meta tag and `X-Robots-Tag` header in `vercel.json`). `vercel.json` also sets a strict Content-Security-Policy and the usual security headers; fonts are kept as separate files so that `font-src 'self'` is enough.
