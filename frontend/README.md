# Frontend: Medicine Strip Mapper

Next.js 16 (App Router), TypeScript and Tailwind CSS 4. The frontend calls the FastAPI backend from the browser. It holds no secrets and does no processing itself.

## Pages

| Route | Purpose |
|---|---|
| `/` | Dashboard: totals computed by the backend from stored analyses (`GET /api/dashboard`), recent analyses and system status (`GET /api/health`). |
| `/analysis/new` | Upload one prescription (PDF or image) and 1–20 strip photos. Supports drag and drop, previews, removing files, and client-side checks of type, size and count. The backend validates everything again. |
| `/processing?id=…` | Polls `GET /api/analyses/{id}` every 1.5 s and shows the real backend stages, with progress per strip. Opens the results when the job completes. |
| `/results?id=…` | Summary counts and the mapping table, which can be filtered by status and searched. Each row expands to show the oriented image, the reasons for its status, the score breakdown, every prescription line considered and the OCR text. Also shows the prescription lines with their resolution source, and links to download three CSVs. |
| `/history` | All stored analyses, with search and a state filter. |

## Structure

```
src/
  app/                 routes (thin server components; Suspense around URL-dependent views)
  components/          client components: views, tables, shared UI (ui.tsx)
  lib/api.ts           backend client (fetch), CSV/file URLs, upload limits
  lib/types.ts         TypeScript mirrors of the backend Pydantic schemas
  lib/format.ts        date/number formatting, label maps
```

## Configuration

Copy `.env.example` to `.env.local`:

```
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

Only public values belong here. The Gemini API key lives only in `backend/.env`.

## Commands (run in `frontend/`)

```
npm install        # once
npm run dev        # development server on http://localhost:3000
npm run lint
npm run build      # production build (also type-checks)
npm start          # serve the production build
```

The backend must be running (see the root README) or the pages will show a "Cannot reach the backend" message.
