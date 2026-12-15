# Aircraft engine RUL results site

Static site that presents the CENG499 and journal results on C-MAPSS and N-CMAPSS. No model runs in the browser: all predictions were computed once in Colab (seed 0 models from `app/models`) and stored in `public/data/*.json`. Summary numbers are in `src/data/summary.ts`, copied from `results/`.

## Run locally
    npm install
    npm run dev        # development server
    npm run build      # production build into dist/
    npm run preview    # serve dist/ (works offline)

## Deploy (Vercel)
    npx vercel --prod

Search engines are blocked (`robots.txt`, `noindex` meta tag and `X-Robots-Tag` header in `vercel.json`).
