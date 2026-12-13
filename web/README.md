# WASLA web (landing + auth + dashboard)

React 19 + Vite + TypeScript + Tailwind v4, Arabic/English with RTL. It talks to the FastAPI app
through `/api/auth/*` and `/api/dashboard/*` only.

```
cd web
npm install
npm run dev          # http://localhost:5173 (proxies /api to :8000)
npm run build        # outputs web/dist (served at /app locally, at / on Vercel via VITE_BASE=/)
```
