# Medicine Strip Mapper — Detailed Workflow & Code Walkthrough

Matches photos of dispensed medicine strips to the lines of a digital prescription. For every strip it reports **Matched**, **Needs Verification** or **Unmatched**, together with the evidence and the reasons.

> Decision support only. A pharmacist must check every result before anything is dispensed.

---

## 1. Project overview

A pharmacist uploads one digital prescription (PDF or image) and photos of the medicine strips that were picked. The system:

1. reads each strip photo (quality check, orientation correction, OCR) and identifies the **active ingredients** printed on it, plus brand, strength and dosage form where readable;
2. reads the prescription (PDF text layer, or OCR for images and scanned PDFs) and turns each line into a medicine name, strength, form, frequency, duration and instructions;
3. resolves every prescription name to its complete set of active ingredients using a medicine database built from the project's dataset (174,572 rows);
4. scores every strip against every prescription line field by field, then assigns strips to lines one-to-one with the Hungarian algorithm. Rules and thresholds decide the status, so a strip is never forced onto an unrelated medicine;
5. shows the results in a web UI and exports them as CSV.

## 2. Main features

- FastAPI backend with a background job queue, live stage progress, stored results, history and CSV export.
- Next.js frontend with five pages: Dashboard, New Analysis, Processing, Results and History.
- Image quality gate for strips and prescriptions (resolution, sharpness, edge density, brightness, contrast and OCR readability). Unusable images are reported with a request for a better photo.
- Strip OCR: background removal (rembg), orientation correction (deskew + VGG16 classifier), docTR text detection and EasyOCR recognition.
- Prescription reading: PDFs with a text layer are parsed directly; scanned PDFs and images go through Tesseract, rule-based parsers and a layout repair step.
- Medicine database that keeps **all** active ingredients of combination products.
- Field-level matching (ingredients, name, strength, dosage form), incompatibility rules, ambiguity detection and duplicate handling.
- Heuristic confidence score (0–100) with reasons. It is not a probability.
- Optional Google Gemini fallback for text the rules cannot interpret. Every Gemini proposal is verified against the database and the OCR text before it is used.
- Automated backend tests (pytest) that need neither OCR models nor an API key.

## 3. Folder structure

```
medicine_ocr(proj)/
├── backend/
│   ├── app/
│   │   ├── main.py                  FastAPI app: startup, CORS, error handlers, routers
│   │   ├── dependencies.py          shared objects built once at startup + Depends(get_container)
│   │   ├── database.py              medicine database loaded from the CSV (cached as a pickle)
│   │   ├── routers/
│   │   │   ├── analysis.py          upload, status, result, CSV reports, images
│   │   │   └── dashboard.py         dashboard statistics, health check
│   │   ├── services/
│   │   │   ├── analysis_service.py      coordinates the whole analysis (6 stages)
│   │   │   ├── strip_service.py         strip image -> ingredients, brand, strength, form
│   │   │   ├── prescription_service.py  PDF/image -> prescription lines
│   │   │   ├── medicine_service.py      medicine names/ingredients -> database matches
│   │   │   ├── matching_service.py      pair scoring + Hungarian assignment + statuses
│   │   │   ├── report_service.py        CSV reports, history summaries, dashboard totals
│   │   │   └── llm_service.py           optional Gemini fallback + verification
│   │   ├── ocr/
│   │   │   ├── strip_ocr.py             rembg + VGG16 orientation, docTR + EasyOCR
│   │   │   ├── prescription_parser.py   Tesseract OCR + rule-based prescription parsing
│   │   │   └── prescription_layout.py   column-layout repair for wide prescriptions
│   │   ├── models/
│   │   │   └── schemas.py           Pydantic request/response and data schemas
│   │   ├── core/
│   │   │   ├── config.py            all settings (environment variables / .env)
│   │   │   └── exceptions.py        application errors and their JSON format
│   │   └── utils/
│   │       ├── file_handler.py      upload validation + file-based job storage
│   │       ├── image_validation.py  image loading and quality checks
│   │       ├── strength.py          strength parsing/comparison (500 mg, 0.5 g, IU)
│   │       └── text_normalizer.py   text normalisation, dosage-form words
│   ├── data/
│   │   ├── medicines/filtered_medicines_cleaned.csv
│   │   └── abbreviations/*.csv      dosage, instruction, duration, medicine abbreviations
│   ├── models/
│   │   └── quad_vgg16_orientation_classifier.pth
│   ├── storage/                     runtime data: runs/<analysis id>/, cache/ (git-ignored)
│   ├── tests/                       pytest suite
│   ├── pytest.ini
│   ├── requirements.txt
│   └── .env.example
├── frontend/                        Next.js app
│   └── src/  app/ (pages), components/, lib/api.ts (backend client)
├── .gitignore
└── README.md
```

## 4. Technologies used

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2 / pydantic-settings, Uvicorn |
| Strip OCR | PyTorch + torchvision (VGG16 orientation model), rembg (U²-Net, onnxruntime), docTR (db_resnet50), EasyOCR, OpenCV |
| Prescription OCR | Tesseract 5 via pytesseract; pypdfium2 for PDF text and rendering |
| Matching | RapidFuzz (fuzzy/edit-distance matching), SciPy `linear_sum_assignment` (Hungarian algorithm), pandas, NumPy |
| LLM fallback (optional) | Google Gen AI SDK (`google-genai`), default model `gemini-3.5-flash-lite` |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4 |
| Storage | Files on disk (`backend/storage/`); no database server |
| Tests | pytest, FastAPI TestClient |

## 5. How the project works

```
Frontend ──upload──> routers/analysis.py ──> analysis_service.start()
                                                  │ validate + save files, create job
                                                  ▼
                                   background worker: analysis_service.run()
     1. validating    file_handler            files present
     2. strips        strip_service           quality, orientation, OCR, ingredients
     3. prescription  prescription_service    PDF text or Tesseract OCR, parsing
     4. resolving     medicine_service        names -> ingredients (database)
     5. matching      matching_service        scores + Hungarian assignment + statuses
     6. report        report_service          result.json + 3 CSV files
                      (llm_service is called only for items steps 2–4 could not handle)
Frontend <──polls job status, reads result, downloads CSV── routers
```

1. `POST /api/analyses` validates every file (type, size, count, and that it really opens as an image or PDF), stores it and returns `202` with a job id.
2. One worker thread runs the six stages. Each stage writes its state, detail text and progress to `job.json`; the Processing page polls it.
3. The OCR models are loaded once per process (in the background at startup) and reused.
4. Results are saved as `result.json` and CSV files next to the uploads. If the server stops while a job is running, that job is marked failed on the next start.

### Strip reading (`strip_service.py`, `ocr/strip_ocr.py`)

1. **Quality check** (`utils/image_validation.py`): an image is rejected if its resolution is too low, if it is severely blurred, or if two or more of sharpness, edge density, brightness and contrast fail. A single failing metric only gives a warning.
2. **Orientation**: rembg removes the background, the strip is deskewed, and a VGG16 classifier picks 0/90/180/270°.
3. **OCR**: docTR finds text boxes; EasyOCR reads them. In the default *adaptive* mode 0° is read first and other rotations are added only while nothing useful has been found (`MEDMAP_STRIP_OCR_ROTATIONS=all` always reads four).
4. **Interpretation**: ingredient names are found by edit-distance matching against every ingredient and synonym in the database (strict first, relaxed only if nothing is found). A missing partner of a known combination is searched for in a targeted way. Brand names can fill in a missed ingredient only if consistent with what was read. Strengths are parsed with unit normalisation, including unit-less numbers next to a brand ("Dolo 650"). The dosage form is the most frequent form word.

### Prescription reading (`prescription_service.py`, `ocr/prescription_*.py`)

Only **digitally generated** prescriptions are supported (not handwriting).

- **PDF**: the text layer is read with pypdfium2 and parsed directly. If there is no usable text, each page is rendered at 300 dpi, quality-checked and OCR'd.
- **Image**: quality check → Tesseract in three page-segmentation modes → text clean-up (table borders, glued tokens such as `TabParacetamol650mg`) → rule-based parsing → layout repair for column layouts and missing durations.
- Abbreviations (OD, BD, TDS, HS, SOS, …) are expanded using the CSVs in `backend/data/abbreviations/`.

### Medicine resolution (`medicine_service.py`, `database.py`)

`database.py` builds one in-memory database from `filtered_medicines_cleaned.csv` (columns `name` and `composition`). Every component of a composition is kept; synonyms are unified (amoxycillin → amoxicillin, potassium clavulanate → clavulanic acid, …). The CSV is never modified; the built index is cached in `storage/cache/` and rebuilt automatically when the CSV changes.

A prescription name is resolved in this order:
1. names made of ingredient words ("Montelukast Levocetirizine") → those ingredients (`ingredient_vocabulary`);
2. exact brand name or brand stem (`brand_exact`);
3. close brand stem (`brand_fuzzy`, not treated as verified).

Names that match products with different compositions are marked ambiguous; unknown names stay **unresolved** — a composition is never assumed.

### Matching and statuses (`matching_service.py`)

Every strip × prescription line pair is scored:

| Component | Weight | Score |
|---|---|---|
| Active ingredients | 0.50 | Jaccard overlap of the ingredient sets (0 if one side is unknown) |
| Name | 0.20 | How clearly the prescribed name is printed on the strip (RapidFuzz) |
| Strength | 0.20 | 1 all prescribed strengths found, 0.5 partial/unknown, 0 different strength |
| Dosage form | 0.10 | 1 same, 0.5 unknown, 0 conflict |

The weights are configurable starting values; they were not fitted to data. A pair is **incompatible** if the ingredient sets are disjoint, the total is below `MEDMAP_MIN_CANDIDATE_SCORE`, or one side's ingredients are unknown and the name is not legible on the strip.

The Hungarian algorithm then assigns strips to lines one-to-one (cost = 1 − score, plus penalties for a strength mismatch or form conflict; incompatible pairs are never assigned).

- **Matched** requires identical ingredients, total ≥ `MEDMAP_MATCH_THRESHOLD`, no strength mismatch (and, by default, the prescribed strength confirmed on the strip), no form conflict, no ambiguity, a database-verified prescription name, a known combination, and confidence ≥ 60.
- **Needs Verification**: assigned, but at least one condition failed; every failed condition is listed as a reason.
- **Unmatched**: unusable image, no compatible line, or the line went to a better-scoring strip.

**Confidence** (0–100) is the total score × 100, scaled by evidence factors (OCR quality, how the ingredients and the prescription name were obtained, strength agreement, ambiguity). Labels: High ≥ 80, Medium ≥ 60, Low otherwise.

### Gemini fallback (`llm_service.py`, optional)

Gemini is used only when the rules are stuck: an unresolved prescription name, a readable strip with no ingredient or brand found, or readable prescription text with no medicine lines found. Calls are capped per analysis and cached on disk. Every proposal is **verified** before use: a proposed brand must be visible in the OCR text and map to exactly one database composition; proposed ingredients must exist in the database and be visible in the text; LLM-proposed strengths are never used. Anything that fails verification is discarded. Without an API key the system runs fully offline.

## 6. Backend architecture

| Folder / file | Responsibility |
|---|---|
| `app/main.py` | Creates the FastAPI app, loads shared resources at startup (lifespan), adds CORS and error handlers, registers routers |
| `app/dependencies.py` | Builds the shared objects once (`AppContainer`) and provides them to routers with `Depends(get_container)` |
| `app/routers/` | HTTP only: read the request, call a service, return the response |
| `app/services/` | Application logic. `analysis_service` coordinates; each other service does one step |
| `app/ocr/` | Low-level OCR algorithms (models and Tesseract parsing) used by the strip and prescription services |
| `app/database.py` | Loads the medicine CSV into an in-memory lookup |
| `app/models/schemas.py` | Pydantic schemas for API responses and the data passed between services |
| `app/core/` | Central configuration (`config.py`) and common exceptions (`exceptions.py`) |
| `app/utils/` | Reusable helpers: file handling/upload validation, image checks, strength and text parsing |
| `data/` | Medicine dataset and abbreviation CSVs |
| `models/` | Orientation classifier weights (`.pth`) |
| `storage/` | Uploads, results, reports and caches (created automatically, git-ignored) |
| `tests/` | Backend tests |

Execution flow: **Frontend → router → `analysis_service` → individual services → result**.

For a numbered, step-by-step tour of the code, see [Code Walkthrough and Project Pipeline](#code-walkthrough-and-project-pipeline) at the end of this file.

## 7. Setup

### Prerequisites

- Windows 10/11
- **Python 3.11** (the pinned PyTorch/OCR packages target 3.11)
- **Node.js 20+** and npm
- **[Tesseract OCR 5](https://github.com/UB-Mannheim/tesseract/wiki)** with English data — needed for image prescriptions and scanned PDFs. It is found on `PATH`, in `C:\Program Files\Tesseract-OCR`, or via `MEDMAP_TESSERACT_CMD`.
- About 3 GB of disk space for Python packages. On first use the OCR models (U²-Net, docTR, EasyOCR) are downloaded to your user profile. No GPU is needed.

### Backend (VS Code terminal)

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

If several Python versions are installed, create the environment with `py -3.11 -m venv venv`. If PowerShell refuses to run `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Frontend (second terminal)

```bash
cd frontend
npm install
```

The frontend calls the backend at `http://localhost:8000` by default. To use another address, create `frontend/.env.local` from `frontend/.env.example`.

## 8. Environment variables

The backend reads `backend/.env` (copy it from `backend/.env.example`). Settings use the prefix `MEDMAP_`; all are optional.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | empty | Enables the Gemini fallback (`GOOGLE_API_KEY` also works). Leave empty to run offline. Never commit it. |
| `MEDMAP_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model id |
| `MEDMAP_LLM_ENABLED` | `true` | Turns the fallback off even when a key is set |
| `MEDMAP_LLM_MAX_CALLS_PER_ANALYSIS` | `4` | Maximum Gemini calls per analysis |
| `MEDMAP_TESSERACT_CMD` | empty | Full path to `tesseract.exe` if it is not found automatically |
| `MEDMAP_USE_GPU` | `false` | Use CUDA for the strip OCR models if available |
| `MEDMAP_WARM_MODELS_ON_STARTUP` | `true` | Load OCR models in the background at startup |
| `MEDMAP_STRIP_OCR_ROTATIONS` | `adaptive` | `adaptive` or `all` |
| `MEDMAP_WEIGHT_INGREDIENTS` / `_NAME` / `_STRENGTH` / `_FORM` | 0.50 / 0.20 / 0.20 / 0.10 | Matching weights |
| `MEDMAP_MIN_CANDIDATE_SCORE` | `0.45` | Pairs below this can never be assigned |
| `MEDMAP_MATCH_THRESHOLD` | `0.75` | Minimum total score for "Matched" |
| `MEDMAP_AMBIGUITY_MARGIN` | `0.05` | Best vs second-best closer than this → flagged |
| `MEDMAP_REQUIRE_STRENGTH_CONFIRMATION` | `true` | A prescribed strength must be readable on the strip for "Matched" |
| `MEDMAP_MAX_UPLOAD_MB` / `MEDMAP_MAX_STRIP_IMAGES` | 15 / 20 | Upload limits |
| `MEDMAP_LOG_LEVEL` | `INFO` | Log level |
| `MEDMAP_CORS_ORIGINS` | `["http://localhost:3000","http://127.0.0.1:3000"]` | Allowed frontend origins |

The full list is in `backend/app/core/config.py`. The API key is read only by the backend and is never sent to the frontend.

Frontend: `NEXT_PUBLIC_API_BASE_URL` (optional, default `http://localhost:8000`). Only public values belong in the frontend.

## 9. API endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/api/analyses` | multipart `prescription` (1 file) + `strips` (1–20 files) → `202` with the job status |
| GET | `/api/analyses` | History (newest first, `?limit=`, default 100) |
| GET | `/api/analyses/{id}` | Job status with per-stage state, detail and progress |
| GET | `/api/analyses/{id}/result` | Full result (`409` while running or if it failed) |
| GET | `/api/analyses/{id}/report.csv?kind=mapping\|prescription\|candidates` | CSV download |
| GET | `/api/analyses/{id}/files/{name}` | Uploaded files and oriented strip images |
| GET | `/api/dashboard` | Totals computed from stored analyses, plus the 5 most recent |
| GET | `/api/health` | Database statistics, Tesseract version, OCR models loaded, Gemini configured, issues |

Interactive documentation: http://localhost:8000/docs. Errors have the shape `{"error": {"code", "message", "details"}}` with codes such as `invalid_upload` (422), `not_found` (404) and `conflict` (409).

Each analysis is stored in `backend/storage/runs/<id>/`: `job.json`, `result.json`, `mapping.csv` (one row per strip), `prescription.csv` (one row per prescription line), `candidates.csv` (every strip × line pair with all scores), `uploads/` and `work/` (oriented strip images).

## 10. Running the application

Terminal 1 — backend:

```bash
cd backend
venv\Scripts\activate
uvicorn app.main:app --reload
```

Terminal 2 — frontend:

```bash
cd frontend
npm run dev
```

Open http://localhost:3000. The backend runs on http://localhost:8000.

On the first start the backend builds the medicine database cache (a few seconds; later starts load it from `storage/cache/`). Loading the OCR models takes roughly 20–30 s on CPU; it happens in the background, and the first analysis waits for it if needed. With `--reload`, every code change restarts the backend and reloads the models.

For a production frontend build: `npm run build`, then `npm start`.

## 11. Backend tests

```bash
cd backend
venv\Scripts\activate
pytest
```

The tests use the real medicine dataset but never load the OCR models: strip OCR is replaced by a fake engine, prescriptions are generated as text PDFs, and Gemini is replaced by a fake client. No API key is needed.

| Area | What is tested |
|---|---|
| Image validation | Clear images pass; tiny, blurred and dark images are rejected or flagged; OCR readability |
| Strip interpretation | Adaptive vs all rotations; unreadable OCR; brand completion, conflicting brands, tie-breaking |
| Prescription parsing | Text clean-up, label rows, fragments; PDF text parsing; unknown items flagged; corrupt PDF |
| Medicine resolution | Normalisation, synonyms, combinations, brands, unresolved names, counter-ions |
| Matching and assignment | Ingredient relations, strengths, forms, duplicates, Hungarian optimum, no forced matches, ambiguity, low confidence |
| API | Upload → job → result → CSV → files → history → dashboard; invalid uploads; unknown or malicious ids |
| Reports | Mapping, prescription and candidate CSVs |
| Gemini fallback | Request format, caching, call budget, blocked/off-schema replies, API errors, no key, verification rules |

## 12. Limitations and notes

- **Decision support only**: every result must be checked by a pharmacist.
- **Digital prescriptions only**: handwritten prescriptions are not supported.
- **Weights and thresholds are starting values**, not tuned on a large labelled dataset.
- **The dataset has no per-ingredient strengths and no dosage-form column**, so strengths are compared with what is printed on the strip and the form comes from text.
- **Hard-to-read strips** (glossy, curved, small print) may yield no ingredient or miss part of a combination. Such strips are reported as Needs Verification or Unmatched rather than matched.
- **Name-only products** (e.g. "Probiotic", "Saline") cannot be verified against the database; at best they reach Needs Verification.
- **Speed**: runs on CPU; each strip takes several seconds and one analysis runs at a time.
- **Gemini fallback** is optional; the automated tests use a fake client, not the real API.
- **Storage** is single-user and file-based with no authentication; it is meant for a local or trusted network.

---

# Code Walkthrough and Project Pipeline

This guide follows one analysis from start-up to the final report. Every backend file has numbered section comments such as `# [49] Stage 2: Strip Processing — ...`. The numbers run continuously from [1] to [198] across all files, so a number points to exactly one place in the code. Read the steps below from top to bottom; for each step, open the listed file and search for the number (for example `[49]`).

All paths below are relative to `backend/app/`. Numbers follow the order of the code inside each file. Because some files take part in several steps, a step may list numbers out of order.

## How information travels through the backend

```text
Frontend (lib/api.ts)
   │  POST /api/analyses  (prescription + strip files)
   ▼
routers/analysis.py [36]
   │  file names + bytes
   ▼
services/analysis_service.py [43]  ──► utils/file_handler.py [57] [60]
   │  job id queued; background worker runs [47]
   ▼
 Stage 1 [48]  validating      ──► utils/file_handler.py
 Stage 2 [49]  strips          ──► services/strip_service.py ──► utils/image_validation.py
   │                                                              ──► ocr/strip_ocr.py
   │                                                              ──► services/medicine_service.py ──► database.py
 Stage 3 [50]  prescription    ──► services/prescription_service.py ──► ocr/prescription_parser.py
   │                                                                     ──► ocr/prescription_layout.py
 Stage 4 [51]  resolving       ──► services/medicine_service.py ──► database.py
   │       (stages 2-4 call services/llm_service.py only for items they could not handle)
 Stage 5 [52]  matching        ──► services/matching_service.py ──► utils/strength.py
 Stage 6 [53]  report          ──► services/report_service.py + utils/file_handler.py
   │  result.json + mapping.csv + prescription.csv + candidates.csv
   ▼
Frontend polls [38], then reads [39], [40], [41]
```

Data objects passed between files are defined in `models/schemas.py`: a strip becomes a `StripProfile` [193], a prescription line becomes a `PrescriptionItem` [194], each strip-line pair is a `CandidateScore` and each strip's outcome is a `MatchResult` [195], and the whole run is an `AnalysisResult` [197].

## Step 1: FastAPI Application Initialization

Uvicorn imports `main.py`, which creates the app. At startup the lifespan handler reads the settings, prepares the error format and builds the shared objects.

**File:** `backend/app/main.py`  
**File purpose:** Entry point of the backend. Creates the FastAPI application, loads the shared resources once at startup and registers the API routers.

- **[1] Imports:** Loads FastAPI, the settings, the medicine database, the OCR engine, the Gemini service and the routers.
- **[2] Logging Setup:** Sends log messages to the console and quiets noisy third-party libraries.
- **[3] Application Startup and Shutdown:** Loads the medicine database, finds Tesseract, builds the shared AppContainer, marks interrupted jobs as failed and warms the OCR models; stops the analysis worker on shutdown.
- **[4] Application Initialization and Middleware:** Creates the FastAPI instance and configures CORS so the frontend can call the backend.
- **[5] Error Handlers and Router Registration:** Turns errors into JSON responses and registers the analysis and dashboard routes.
- **[6] Application Instance:** The object Uvicorn serves (`uvicorn app.main:app`).

**File:** `backend/app/core/config.py`  
**File purpose:** Central configuration. Every path, limit, threshold and matching weight is defined here and can be overridden with MEDMAP_* environment variables or backend/.env.

- **[7] Settings Class and App Options:** Reads values from the environment / .env (prefix MEDMAP_); app name, log level and CORS origins.
- **[8] File Paths:** Locations of the medicine dataset, abbreviation CSVs, orientation model and storage folder.
- **[9] Upload Limits:** Maximum file size, maximum strip count and allowed file extensions.
- **[10] OCR Options:** GPU use, model warm-up, strip rotation mode, Tesseract timeout and PDF rendering.
- **[11] Image Quality Thresholds:** Minimum resolution, sharpness, edge density, brightness, contrast and OCR text length.
- **[12] Matching Weights and Thresholds:** Score weights (50/20/20/10), minimum candidate score, match threshold, ambiguity margin.
- **[13] Gemini Fallback Options:** API key, model name, on/off switch, timeout and the per-analysis call limit.
- **[14] Derived Values:** Runs/cache folders, upload size in bytes and whether Gemini can be used.
- **[15] Settings Loader:** Creates the Settings object once and makes sure the storage folders exist.

**File:** `backend/app/core/exceptions.py`  
**File purpose:** Application error types and the handlers that turn them into consistent JSON error responses.

- **[16] Application Error Types:** Base error with an HTTP status and code; subclasses for invalid uploads (422), not found (404) and conflicts (409).
- **[17] Prescription Unreadable Error:** Raised inside the background analysis; its message is stored on the result, not sent as HTTP.
- **[18] Exception Handlers:** Converts errors into {"error": {code, message, details}}; unexpected errors become 500.

**How the files connect:**

- `main.py` [3] → `config.py` [15]: `get_settings()` returns one `Settings` object that every other module reuses.
- `main.py` [5] → `exceptions.py` [18]: errors raised anywhere later (for example an invalid upload) become JSON error responses.

## Step 2: Loading the Medicine Database and Shared Services

Still inside startup, the medicine CSV is loaded (or read from its cache), Tesseract is located, and all long-lived services are created once and stored on `app.state`.

**File:** `backend/app/database.py`  
**File purpose:** Medicine database. Builds one in-memory lookup of products, brand names and canonical ingredients from filtered_medicines_cleaned.csv, cached on disk.

- **[19] Cache Version and Ingredient Synonyms:** Cache format version; spelling variants mapped to one name (amoxycillin -> amoxicillin).
- **[20] Salt-Form and Mineral Words:** Salt words removed from ingredient names ("Pantoprazole Sodium" -> pantoprazole), except for real minerals.
- **[21] Words Ignored During Detection:** Generic aliases, brand stop words and dosage-form words that are never treated as medicine names.
- **[22] Product and Repository Structures:** Product is one dataset row; MedicineRepository holds every lookup index.
- **[23] Load with Cache:** Fingerprints the CSV; loads the cached pickle if present, otherwise builds and caches the index.
- **[24] Build Ingredient Aliases:** Reads the CSV and maps every raw ingredient spelling to one canonical ingredient.
- **[25] Build Products:** One Product per distinct name + composition; every ingredient of a combination is kept.
- **[26] Build Lookup Indexes:** Indexes products by full name and brand stem, and prepares the aliases used for OCR detection.
- **[27] Repository Queries:** Lookups used by the services: canonical ingredient, products by name or stem, known compositions, statistics.
- **[28] Ingredient Canonicalisation:** Applies synonyms and strips trailing salt words to get the base ingredient name.
- **[29] Brand Stem:** Removes numbers, units and form words from a product name ("Pantop 40" -> "pantop").
- **[30] Repository Singleton:** Builds the repository once per process and reuses it.

**File:** `backend/app/services/prescription_service.py`  
**File purpose:** Turns a digital prescription (PDF or image) into structured prescription items. Uses the PDF text layer when possible, otherwise Tesseract OCR and the parsers in app/ocr.

- **[116] Tesseract Setup:** Finds the Tesseract program once at startup and returns its version.

**File:** `backend/app/ocr/prescription_parser.py`  
**File purpose:** Low-level prescription OCR and rule-based parsing used by prescription_service.py: image preprocessing, Tesseract, abbreviation expansion and several layout parsers.

- **[123] Tesseract Location:** Finds tesseract.exe from settings, PATH or common install folders.

**File:** `backend/app/dependencies.py`  
**File purpose:** Holds the shared objects that are created once at startup and hands them to the routers through FastAPI's dependency system.

- **[31] Shared Object Container:** AppContainer holds the settings, database, resolver, job store, OCR engine, Gemini service and analysis service.
- **[32] Background Model Warm-up:** Loads the OCR models in a background thread so the first analysis starts sooner.
- **[33] Container Construction:** Creates the resolver, job store, prescription service and analysis service and wires them together.
- **[34] Router Dependency:** Gives each request the container via Depends(get_container).

**File:** `backend/app/ocr/strip_ocr.py`  
**File purpose:** Low-level strip OCR used by strip_service.py: background removal, de-skew, VGG16 orientation, docTR text detection and EasyOCR recognition.

- **[90] Engine Singleton:** Creates one StripOcrEngine per process.
- **[84] Model Loading:** Loads PyTorch, rembg (U2-Net), docTR and EasyOCR once, safely across threads.

**File:** `backend/app/utils/file_handler.py`  
**File purpose:** Everything that touches files: server-side upload validation and the file-based job store (one folder per analysis with job.json, result.json, uploads and reports).

- **[64] Interrupted Job Recovery:** At startup, marks jobs left queued/running by a stopped server as failed.

**How the files connect:**

- `main.py` [3] → `database.py` [30]: `get_repository()` builds the `MedicineRepository` that holds all products, brand stems and canonical ingredients.
- `main.py` → `prescription_service.py` [116] → `prescription_parser.py` [123]: finds `tesseract.exe` and returns its version (shown by the health endpoint).
- `main.py` → `dependencies.py` [33]: receives the settings, repository, OCR engine and Gemini service and creates the `MedicineResolver`, `JobStore`, `PrescriptionService` and `AnalysisService`. The finished `AppContainer` is stored on `app.state`.
- `main.py` → `file_handler.py` [64]: jobs left unfinished by a previous server run are marked failed.
- `dependencies.py` [32] → `strip_ocr.py` [84]: OCR models load in a background thread while the server is already accepting requests.

## Step 3: Receiving the Upload Request

The New Analysis page (`frontend/src/components/NewAnalysisForm.tsx`) sends the files with `api.createAnalysis()` from `frontend/src/lib/api.ts` as `POST /api/analyses` (multipart form).

**File:** `backend/app/routers/analysis.py`  
**File purpose:** HTTP endpoints for analyses: upload files, poll job status, fetch results, download CSV reports and serve images. Routers only translate HTTP; the work is done by services.

- **[35] Router Setup:** Groups the endpoints under /api/analyses; media types used when serving files.
- **[36] File Upload Endpoint:** Receives the prescription and strip files, reads their bytes and calls AnalysisService.start(); returns 202 with the new job.

**How the files connect:**

- `analysis.py` [36] → `dependencies.py` [34]: FastAPI injects the `AppContainer`.
- `analysis.py` [36] → `analysis_service.py` [43]: passes the prescription file name and bytes plus a list of `(file name, bytes)` for the strips. The returned `JobStatus` is sent back immediately with status 202, before any OCR has run.

## Step 4: File Validation and Storage

Every file is checked on the server before anything is written. Then a job folder is created under `backend/storage/runs/<id>/` and the files are saved.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[42] Service Setup:** Keeps the shared dependencies; a one-thread pool makes analyses run one at a time.
- **[43] Analysis Start and Upload Validation:** Checks strip count and every file's type, size and content before anything is written.
- **[44] Job Creation and File Storage:** Creates the job folder and job.json, saves the files under safe names, then queues the job.

**File:** `backend/app/utils/file_handler.py`  
**File purpose:** Everything that touches files: server-side upload validation and the file-based job store (one folder per analysis with job.json, result.json, uploads and reports).

- **[55] File Helpers:** Allowed id characters, UTC time, atomic writes (temp file + rename) and safe stored file names.
- **[56] File Content Checks:** Confirms an image really opens (Pillow) and a PDF really opens and has pages (pypdfium2).
- **[57] Upload Validation:** Checks extension, empty file and size limit, then the file content.
- **[58] Strip Count Validation:** Requires between 1 and the configured maximum number of strip images.
- **[59] Job Store and Folder Paths:** One folder per analysis; ids are checked (blocks path traversal) and folder paths are built.
- **[60] Job Creation:** Generates a time-based id, creates the folders and writes job.json with all stages pending.
- **[61] Reading Jobs and Results:** Loads job.json / result.json and lists all jobs newest first.
- **[62] Saving Jobs, Results and Reports:** Writes job.json, result.json and CSV files atomically.

**How the files connect:**

- `analysis_service.py` [43] → `file_handler.py` [58] and [57]: invalid files raise `UploadValidationError`, which [18] returns as a 422 response.
- `analysis_service.py` [44] → `file_handler.py` [60]: creates the job id, folders and `job.json` (all six stages pending). The files are written under safe names ([55]) and the job is saved ([62]).

## Step 5: Analysis Initialization and Background Processing

The job is queued on a single worker thread, so only one analysis runs at a time. The worker runs the six stages and records progress in `job.json` after every step.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[45] Background Queue:** Hands the job to the worker thread; shutdown() cancels jobs that have not started.
- **[46] Failure Handling:** Runs the job and marks it failed (with the error) if any exception escapes.
- **[47] Run Setup:** Marks the job running and creates the Gemini call budget for this analysis.
- **[48] Stage 1: Validating:** Confirms the stored prescription and strip files still exist.

**File:** `backend/app/utils/file_handler.py`  
**File purpose:** Everything that touches files: server-side upload validation and the file-based job store (one folder per analysis with job.json, result.json, uploads and reports).

- **[63] Stage Progress Updates:** Updates a stage's state, detail and progress and saves job.json (what the frontend polls).

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[196] Job States and Stages:** The six processing stages and the state of each one.

**How the files connect:**

- `analysis_service.py` [45] → [46] → [47]: the worker loads the job from disk and runs it; any unexpected exception marks the job failed instead of crashing the server.
- Each stage calls `file_handler.py` [63]: the stage state, detail text and progress are saved to `job.json`, which the Processing page reads through [38].
- Stage 1 [48] only confirms the stored files still exist.

## Step 6: Medicine Strip Image Validation

Stage 2 begins. Each strip goes through `StripService.process()`. The first thing it does is a quality check, so unusable photos are rejected before the slow OCR runs.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[49] Stage 2: Strip Processing:** Loads the OCR models, runs StripService on each strip, then lets Gemini help with readable strips that have no ingredients.

**File:** `backend/app/services/strip_service.py`  
**File purpose:** Turns one medicine strip image into a StripProfile: quality check, orientation, OCR, then ingredients, brand, strength and dosage form.

- **[70] Strip Service Setup:** Keeps the OCR engine, the medicine resolver and the settings.
- **[71] Strip Image Validation:** Runs the image quality check; rejected images stop here with a request for a better photo.

**File:** `backend/app/utils/image_validation.py`  
**File purpose:** Image loading and quality checks run before any OCR, plus the check that OCR output is real text and not noise.

- **[77] Image Loading:** Fixed analysis size; opens any supported format and applies the EXIF rotation.
- **[78] Quality Metrics:** QualityReport fields and measure(): sharpness (Laplacian variance), edge density, brightness, contrast.
- **[79] Image Quality Rules:** Rejects too-small or severely blurred images, or two or more failed metrics; single failures become warnings.

**How the files connect:**

- `analysis_service.py` [49] → `strip_service.py` [71]: passes the stored image path, the original file name and the job's `work/` folder; gets back a `StripProfile` ([193]).
- `strip_service.py` [71] → `image_validation.py` [79]: returns a `QualityReport`. Status `rejected` stops this strip (it later becomes Unmatched); warnings are kept as notes.

## Step 7: Image Preprocessing and Orientation Correction

The strip is cut out of the background, straightened and rotated upright so the text can be read.

**File:** `backend/app/services/strip_service.py`  
**File purpose:** Turns one medicine strip image into a StripProfile: quality check, orientation, OCR, then ingredients, brand, strength and dosage form.

- **[72] Orientation Correction:** Background removal, de-skew and VGG16 rotation; saves the oriented image for the results page.

**File:** `backend/app/ocr/strip_ocr.py`  
**File purpose:** Low-level strip OCR used by strip_service.py: background removal, de-skew, VGG16 orientation, docTR text detection and EasyOCR recognition.

- **[81] OCR Parameters:** Box filtering limits, upscale factor, classifier input size and the rotation codes.
- **[82] Geometry Helpers:** Rotate without cutting corners, crop to the strip mask, de-skew using the transparency mask.
- **[83] Orientation Result and OCR Engine:** OrientationResult carries the oriented image; StripOcrEngine holds the heavy models.
- **[85] VGG16 Orientation Model:** Rebuilds the VGG16 rotation classifier and loads the trained weights (.pth).
- **[86] Rotation Prediction:** Predicts whether the strip is rotated 0, 90, 180 or 270 degrees.
- **[87] Orientation Pipeline:** Remove background -> crop -> de-skew -> VGG16 rotation fix -> strip on a black background.

**How the files connect:**

- `strip_service.py` [72] → `strip_ocr.py` [87]: passes the image path and receives an `OrientationResult` (oriented image, fine angle, VGG16 angle). The oriented image is saved to `work/` so the Results page can show it.

## Step 8: Strip Text Detection and OCR Recognition

The oriented strip is read with docTR (find text boxes) and EasyOCR (read each box). In adaptive mode, more rotations are read only while nothing useful has been found.

**File:** `backend/app/services/strip_service.py`  
**File purpose:** Turns one medicine strip image into a StripProfile: quality check, orientation, OCR, then ingredients, brand, strength and dosage form.

- **[73] Adaptive Rotation OCR:** Reads rotations in turn and stops early once a clear ingredient or exact brand is found.

**File:** `backend/app/ocr/strip_ocr.py`  
**File purpose:** Low-level strip OCR used by strip_service.py: background removal, de-skew, VGG16 orientation, docTR text detection and EasyOCR recognition.

- **[88] Text Detection and Recognition:** Rotates and upscales the image; docTR finds text boxes; EasyOCR reads each box.
- **[89] Box Filtering and Crop Preparation:** Converts docTR boxes to pixels, keeps the 15 tallest horizontal boxes and enhances crops (CLAHE).

**How the files connect:**

- `strip_service.py` [73] → `strip_ocr.py` [88]: passes the oriented image and an angle (0, 180, 90, 270); receives the OCR text. After each reading the service calls `medicine_service.py` [96] / [98] to decide whether to stop early.

## Step 9: Strip Medicine Information Extraction

The OCR text is turned into structured facts: active ingredients, brand, strengths and dosage form.

**File:** `backend/app/services/strip_service.py`  
**File purpose:** Turns one medicine strip image into a StripProfile: quality check, orientation, OCR, then ingredients, brand, strength and dosage form.

- **[74] OCR Readability Check:** Stops with "ocr_failed" when OCR produced too little real text.
- **[75] Ingredient and Brand Detection:** Finds ingredients, searches for a missing combination partner, finds brands and decides the composition.
- **[67] Composition Decision: Unclear Spellings:** An OCR spelling equally close to two ingredients is settled by a brand on the strip, else flagged.
- **[68] Composition Decision: Ingredients Found:** Printed ingredients are used; a brand containing them may add a missed partner; conflicting brands are ignored.
- **[69] Composition Decision: Brand Only:** With no readable ingredient, a brand's composition is used only with strong (exact, repeated or long) evidence.
- **[65] OCR Digit Fixes:** Pack-count words to ignore, and fixing digits misread as letters ("5OO" -> "500").
- **[66] Unit-less Strength Numbers:** Finds numbers such as "Dolo 650" or "Atorva 40" that are likely strengths, skipping pack counts.
- **[76] Strength and Dosage Form Extraction:** Parses strengths with units, unit-less strength numbers and the most frequent form word; adds notes.

**File:** `backend/app/utils/image_validation.py`  
**File purpose:** Image loading and quality checks run before any OCR, plus the check that OCR output is real text and not noise.

- **[80] OCR Text Readability:** Judges whether OCR output contains real words and returns an OCR quality factor (0-1).

**File:** `backend/app/services/medicine_service.py`  
**File purpose:** Medicine name and ingredient resolution against the medicine database: finds ingredients and brands in strip OCR text and resolves prescription names to ingredients.

- **[91] Constants and Result Types:** Excipient and filler words; IngredientEvidence, BrandHit and NameResolution data classes.
- **[92] Resolver Setup:** Builds a first-word index of ingredient aliases for fast fuzzy lookup.
- **[94] Fuzzy Alias Matching:** Edit-distance match of OCR words against ingredient aliases, including multi-word names.
- **[95] Token Scan:** Walks the OCR words, keeps the longest/closest alias and records equally close alternatives.
- **[96] Ingredient Detection:** Strict matching first, relaxed only if nothing is found; excipients are dropped.
- **[97] Combination Partner Search:** Looks for the missing partner of a known combination (e.g. clavulanic acid next to amoxicillin).
- **[98] Brand Detection:** Finds dataset brand names in OCR text (exact, or one edit for long names) and their compositions.
- **[93] Known Strengths:** Strength numbers that appear in product names for an ingredient (e.g. atorvastatin 10, 20, 40).

**File:** `backend/app/utils/text_normalizer.py`  
**File purpose:** Text helpers shared by the strip and prescription pipelines: normalisation, OCR spelling tolerance and dosage-form words.

- **[108] Text Normalisation:** Lower-case ASCII text with only letters, digits and single spaces.
- **[109] OCR Spelling Tolerance:** How many letter mistakes are allowed for a word of a given length (strict and relaxed).
- **[110] Dosage-Form Detection:** Maps words such as Tab/Caps/Syp to a form category and counts them in strip text.

**File:** `backend/app/utils/strength.py`  
**File purpose:** Parses medicine strengths (500 mg, 0.5 g, 60000 IU) and compares prescribed strengths with those read from a strip.

- **[111] Strength Parsing:** Finds number + unit pairs and converts g/mcg to mg and units to IU.

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[193] Strip Profile:** Everything learned about one strip: status, OCR text, ingredients, brand, strengths, form.

**How the files connect:**

- `strip_service.py` [74] → `image_validation.py` [80]: unreadable text gives status `ocr_failed`; otherwise an OCR quality factor (later used in the confidence).
- `strip_service.py` [75] → `medicine_service.py` [96], [97], [98]: the OCR texts go in; `IngredientEvidence` and `BrandHit` objects come back. The matching uses the edit-distance tolerance from `text_normalizer.py` [109] and the aliases built in `database.py` [26].
- `strip_service.py` [67]–[69] combine ingredients and brands into one composition, then [76] uses `strength.py` [111], [66], `medicine_service.py` [93] and `text_normalizer.py` [110].
- Back in `analysis_service.py` [49]: every finished `StripProfile` is collected; strips that are readable but have no ingredient are passed to the Gemini fallback (Step 13).

## Step 10: Prescription PDF / Image Text Extraction

Stage 3. A PDF with a text layer is read directly. A scanned PDF or an image is checked for quality, preprocessed and read with Tesseract.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[50] Stage 3: Prescription Processing:** Extracts prescription lines with PrescriptionService; Gemini is tried only if no line was found.

**File:** `backend/app/services/prescription_service.py`  
**File purpose:** Turns a digital prescription (PDF or image) into structured prescription items. Uses the PDF text layer when possible, otherwise Tesseract OCR and the parsers in app/ocr.

- **[115] Abbreviation Loading:** Loads the dosage, instruction, frequency and medicine abbreviation CSVs once.
- **[117] Service Setup and Name Lookup:** Keeps the resolver and abbreviations; known_name_lookup lets the parser recognise database medicines.
- **[118] Prescription Extraction Entry:** PDFs go to the PDF reader; images are quality-checked and then read with OCR.
- **[119] PDF Text Extraction:** Reads the PDF text layer with pypdfium2 and parses it directly when there is enough text.
- **[120] Scanned PDF Fallback:** No usable text layer: each page is rendered at 300 dpi, quality-checked and read with OCR.
- **[121] Image OCR and Layout Repair:** Preprocess -> Tesseract -> clean -> rule parsers -> merge with column-layout records -> fill durations.

**File:** `backend/app/ocr/prescription_parser.py`  
**File purpose:** Low-level prescription OCR and rule-based parsing used by prescription_service.py: image preprocessing, Tesseract, abbreviation expansion and several layout parsers.

- **[124] Abbreviation Dictionaries:** Builds the dosage-form, instruction, frequency and medicine dictionaries from CSVs and built-in phrases.
- **[125] Image Preprocessing:** Grayscale, resize, light denoise, contrast boost (CLAHE) and adaptive threshold.
- **[126] Multi-Mode Tesseract OCR:** Runs Tesseract in several page-segmentation modes and merges the unique lines.

**How the files connect:**

- `analysis_service.py` [50] → `prescription_service.py` [118]: passes the stored path and display name; receives a `PrescriptionResult` ([194]) or a `PrescriptionUnreadableError` ([17]), which is recorded as a message instead of failing the job.
- `prescription_service.py` [118] → `image_validation.py` [79]: images are quality-checked like strips.
- `prescription_service.py` [121] → `prescription_parser.py` [125] → [126]: the preprocessed image is read with Tesseract in three page-segmentation modes.

## Step 11: Prescription Parsing and Layout Correction

The text is cleaned, several rule-based parsers extract medicine records, a column-layout repair fills gaps, and each record becomes a `PrescriptionItem`.

**File:** `backend/app/services/prescription_service.py`  
**File purpose:** Turns a digital prescription (PDF or image) into structured prescription items. Uses the PDF text layer when possible, otherwise Tesseract OCR and the parsers in app/ocr.

- **[113] OCR Text Clean-up:** Removes table borders and splits glued tokens ("TabParacetamol650mg") before parsing.
- **[114] Name Fragment Clean-up:** Drops 1-2 letter OCR fragments and rows whose "name" is really a field label.
- **[122] Records to Prescription Items:** Cleans each parsed record and converts it into a PrescriptionItem (name, strength, form, schedule).

**File:** `backend/app/ocr/prescription_parser.py`  
**File purpose:** Low-level prescription OCR and rule-based parsing used by prescription_service.py: image preprocessing, Tesseract, abbreviation expansion and several layout parsers.

- **[127] OCR Text Normalisation:** Unifies field labels and fixes common OCR mistakes ("wg" -> mg, "SOO" -> 500).
- **[128] Dose Pattern Helpers:** Turns 1-0-1 into readable text and times per day; safe word-boundary regex.
- **[129] Medicine Row Anchoring:** Known medicine terms; cuts header/address noise before the first real medicine word.
- **[130] Instruction Clean-up:** Finds instructions after the duration and removes footer/numbering noise.
- **[131] Field Extractors:** Extract dosage form, strength, medicine abbreviation, dose pattern, frequency, duration, instructions.
- **[132] Row Splitting and Name Cleaning:** Splits a row into medicine part and details, then cleans the medicine name.
- **[133] Record Builder:** Turns medicine, dose and instruction text into one structured record; used by every parser.
- **[134] Parser: Labelled Blocks:** Reads "Medicine: / Dose: / Instructions:" blocks that start on a new line.
- **[135] Parser: Labelled Blocks in Noisy Text:** Same labels, but found anywhere in the text even when OCR adds noise.
- **[136] Parser: Compact Lines:** Detects medicine-like lines and joins their continuation lines (fallback parser).
- **[137] Prescription Area Detection:** Keeps the text after the Rx marker and before advice/footer sections.
- **[138] Record De-duplication:** Drops junk rows and keeps the most complete row per medicine (uses the database lookup).
- **[139] Parser: Numbered Rx Blocks:** Reads numbered lists such as "1. Tab Azithromycin 500 mg 1-0-0 for 3 days".
- **[140] Parser: Field Labels:** Reads blocks with separate Strength:/Form:/Dose:/Duration: labels.
- **[141] Parser: Table Rows:** Joins wrapped numbered table rows and parses each one.
- **[142] Run All Parsers:** Runs every parser on the text and de-duplicates the combined records.

**File:** `backend/app/ocr/prescription_layout.py`  
**File purpose:** Layout repair for wide prescriptions whose NAME / DOSE / DURATION / INSTRUCTIONS fields sit in separate visual columns. Uses Tesseract word positions to rebuild rows.

- **[143] Cell and Label Helpers:** Safe string conversion, token normalisation and removal of NAME:/DOSE:/INSTRUCTIONS: labels.
- **[144] Word Boxes to Lines:** Tesseract (PSM 11) word boxes grouped into text lines with their page coordinates.
- **[145] Medicine Row Detection:** Recognises medicine NAME rows and skips clinic, doctor and patient lines.
- **[146] Layout Record Extraction:** Finds the ADVICE boundary and the medicine rows on the page.
- **[147] Row Band Collection:** For each medicine row, gathers nearby lines and pulls out DOSE, DURATION and INSTRUCTIONS.
- **[148] Completeness Scoring:** Counts medicine rows and filled fields to compare two extraction results.
- **[149] Fill Missing Fields:** Keeps the normal OCR rows and fills their blank fields from the layout rows.
- **[150] Merge OCR and Layout Results:** Chooses layout rows, merged rows or normal rows depending on rows found and fields filled.
- **[151] Visual Duration Column:** Reads durations from the right-hand DURATION column in medicine-row order.
- **[152] Duration Repair:** Fills blank durations from the visual column.

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[194] Prescription Item and Result:** One prescription line (name, strength, schedule, resolved ingredients) and the whole prescription.

**How the files connect:**

- `prescription_service.py` [119] / [121] → [113] → `prescription_parser.py` [127] → [142]: every parser ([134] … [141]) builds records with [133]; [138] keeps one record per medicine, using the service's `known_name_lookup` ([117]) to recognise database medicines.
- For images, `prescription_service.py` [121] → `prescription_layout.py` [144] → [146] → [150] → [152]: the column-based records repair rows or fields the plain text order missed.
- `prescription_service.py` [122]: the final records (plain dictionaries) become `PrescriptionItem` objects and are returned to `analysis_service.py` [50].

## Step 12: Medicine Name and Ingredient Resolution

Stage 4. Each prescribed medicine name is turned into its full set of active ingredients using the medicine database. A composition is never guessed.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[51] Stage 4: Medicine Resolution:** Resolves each prescribed name to ingredients from the database; Gemini helps with unresolved names.

**File:** `backend/app/services/medicine_service.py`  
**File purpose:** Medicine name and ingredient resolution against the medicine database: finds ingredients and brands in strip OCR text and resolves prescription names to ingredients.

- **[107] Resolve All Items:** Resolves every prescription item; called by stage 4 of the analysis.
- **[106] Apply Resolution to an Item:** Writes ingredients, source, verified flag and explanatory notes onto one prescription item.
- **[100] Name Resolution Entry:** Tries each spelling of a prescribed name and returns the first confident result.
- **[101] Name Clean-up:** Removes dosage-form words and numbers before resolving.
- **[99] Generic Name Parsing:** Covers a prescription name with ingredient names and reports the words left over.
- **[102] Resolution Step 1: Ingredient Names:** Names written as ingredients ("Montelukast Levocetirizine") resolve directly.
- **[103] Resolution Step 2: Brand Lookup:** Exact product name, then exact brand stem, then a close brand stem (guarded against lookalikes).
- **[104] Composition Check and Ambiguity:** One composition -> resolved; several different compositions -> marked ambiguous.
- **[105] Resolution Step 3: Partial Generic Name:** Some words are ingredients ("Cough Syrup Dextromethorphan"); otherwise the name stays unresolved.

**File:** `backend/app/database.py`  
**File purpose:** Medicine database. Builds one in-memory lookup of products, brand names and canonical ingredients from filtered_medicines_cleaned.csv, cached on disk.

- **[27] Repository Queries:** Lookups used by the services: canonical ingredient, products by name or stem, known compositions, statistics.
- **[28] Ingredient Canonicalisation:** Applies synonyms and strips trailing salt words to get the base ingredient name.
- **[29] Brand Stem:** Removes numbers, units and form words from a product name ("Pantop 40" -> "pantop").

**How the files connect:**

- `analysis_service.py` [51] → `medicine_service.py` [107] → [106] → [100]: each `PrescriptionItem` is updated in place with ingredients, resolution source, a "verified" flag and notes.
- `medicine_service.py` [103] → `database.py` [27] and [29]: brand names are looked up by full name and by brand stem.

## Step 13: Optional Gemini Fallback and Database Verification

Gemini is used only for items the rules could not handle, at three points of the analysis. Every proposal is checked against the database and the OCR text; anything unverified is discarded.

**File:** `backend/app/services/llm_service.py`  
**File purpose:** Optional Google Gemini fallback. Called only when the rule-based steps are stuck; every proposal is verified against the medicine database and the OCR text before use.

- **[153] Prompt and Reply Schemas:** Rules given to Gemini and the Pydantic schemas its JSON replies must follow.
- **[154] Call Budget:** Caps the number of Gemini calls per analysis.
- **[155] Gemini Client Setup:** Holds the settings, cache folder and (lazily created) Gemini client.
- **[156] Response Cache:** Cache file name from a hash of task, model and input, so repeated inputs cost no call.
- **[157] Gemini Request and Error Handling:** Checks cache and budget, asks for schema-shaped JSON, handles API errors and validates the reply.
- **[158] Gemini Tasks:** Three prompts: unresolved prescription names, unreadable strip text, prescription lines.
- **[159] Strip Fallback:** For readable strips with no ingredients: asks Gemini, verifies, then fills the strip's ingredients.
- **[160] Prescription Name Fallback:** For unresolved prescription names: asks Gemini, verifies, then fills the item's ingredients.
- **[161] Prescription Line Fallback:** When parsing found no lines: asks Gemini for lines and keeps those visible in the OCR text.
- **[162] Visibility Checks:** Checks that a proposed term really appears in the OCR text (fuzzy or exact).
- **[163] Proposal Verification:** Accepts a brand visible in the text with one database composition, or known visible ingredients.
- **[164] Line Verification:** Keeps a proposed line only if its name is visible; strength kept only if found in the text.
- **[165] Service Singleton:** Creates one LLMService per process.

**How the files connect:**

- `analysis_service.py` [49] → `llm_service.py` [159]: readable strips with no ingredients.
- `analysis_service.py` [50] → `llm_service.py` [161]: readable prescription text with no medicine lines.
- `analysis_service.py` [51] → `llm_service.py` [160]: prescription names the database could not resolve.
- Each fill function → [158] → [157] (cache, budget from [47], JSON schema) → [163] / [164] → `database.py` [27]. Only verified results change the strip or item; the source is recorded as `llm_verified`.

## Step 14: Medicine Candidate Scoring

Stage 5. Every usable strip is compared with every prescription line, field by field.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[52] Stage 5: Medicine Matching:** Scores and assigns strips to prescription lines and counts the statuses.

**File:** `backend/app/services/matching_service.py`  
**File purpose:** Compares every strip with every prescription line, assigns strips to lines one-to-one with the Hungarian algorithm and decides each status and confidence.

- **[175] Score All Pairs:** Scores every usable strip against every prescription line.
- **[166] Ingredient Relation:** Classifies two ingredient sets: identical, subset, superset, overlap, disjoint or unknown.
- **[167] Name Score:** How clearly the prescribed name is printed on the strip (fuzzy match, 0-1).
- **[168] Form and Strength Verdicts:** Dosage form: match / unknown / conflict; strength compared with utils/strength.py.
- **[169] Candidate Scoring:** Weighted total of ingredient overlap (Jaccard), name, strength and form scores.
- **[170] Compatibility Rules:** Disjoint ingredients, unknown ingredients without a printed name, or a low score -> never assignable.

**File:** `backend/app/utils/strength.py`  
**File purpose:** Parses medicine strengths (500 mg, 0.5 g, 60000 IU) and compares prescribed strengths with those read from a strip.

- **[112] Strength Comparison:** Returns match, partial, mismatch or unknown; also accepts unit-less numbers and combined totals.

**How the files connect:**

- `analysis_service.py` [52] → `matching_service.py` [175]: passes all `StripProfile`s, all `PrescriptionItem`s and the settings.
- [169] → [166], [167], [168] → `strength.py` [112]: produce one `CandidateScore` per pair (weights from [12]); [170] marks pairs that may never be assigned.

## Step 15: Hungarian Algorithm and One-to-One Assignment

The best overall pairing of strips to lines is found with SciPy's `linear_sum_assignment`, so each line gets at most one strip and incompatible pairs are never forced together.

**File:** `backend/app/services/matching_service.py`  
**File purpose:** Compares every strip with every prescription line, assigns strips to lines one-to-one with the Hungarian algorithm and decides each status and confidence.

- **[171] Assignment Constants:** Forbidden cost, confidence factors, AssignmentOutput and the duplicate-line identity.
- **[172] Hungarian Cost:** Cost = 1 - score, plus penalties for a strength mismatch or form conflict.
- **[176] Hungarian Algorithm:** Builds the cost matrix and runs linear_sum_assignment; forbidden pairs are discarded.

**How the files connect:**

- [176] uses [172] for every compatible pair and the forbidden cost from [171] for the rest; pairs that end up with the forbidden cost are dropped.

## Step 16: Final Status and Confidence Calculation

Each strip gets Matched, Needs Verification or Unmatched, a 0-100 confidence and the reasons. Each prescription line gets its own summary status.

**File:** `backend/app/services/matching_service.py`  
**File purpose:** Compares every strip with every prescription line, assigns strips to lines one-to-one with the Hungarian algorithm and decides each status and confidence.

- **[177] Unusable Strips:** Rejected or unreadable strips become Unmatched with their reasons.
- **[178] Unassigned Strips:** Explains why no line was assigned; a duplicate strip of a matched medicine needs verification.
- **[179] Assigned Strip:** Copies the assigned prescription line and its scores onto the result.
- **[180] Ambiguity Check:** Flags the match if another, different line scores almost as high.
- **[173] Confidence Calculation:** Score x 100 scaled by OCR quality, evidence type, name resolution, strength and ambiguity; labels.
- **[181] Confidence and Final Status:** Collects every failed condition as a reason: none -> Matched, otherwise Needs Verification.
- **[174] Result Builders:** Fill result fields from the strip and the prescription line, and write readable reasons.
- **[182] Prescription Line Summary:** Status per prescription line: Matched, Needs Verification or No Strip.

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[195] Scores and Match Results:** Component scores, one candidate pair, one strip's final match and one line's status.

**How the files connect:**

- `matching_service.py` returns an `AssignmentOutput` (`matches` and `item_statuses`) to `analysis_service.py` [52], which counts the statuses for the stage detail.

## Step 17: JSON and CSV Report Generation

Stage 6. Everything is packed into one `AnalysisResult`, saved as `result.json`, and three CSV reports are written next to it.

**File:** `backend/app/services/analysis_service.py`  
**File purpose:** Coordinates one complete analysis. Validates and stores the uploads, queues the job, then runs the six stages in a background thread by calling the other services.

- **[53] Stage 6: Report Generation:** Builds the AnalysisResult, saves result.json and the three CSV reports.
- **[54] Job Completion:** Marks the job completed with its counts and duration.

**File:** `backend/app/services/report_service.py`  
**File purpose:** Builds the three CSV reports of an analysis and the summary statistics used by the history and dashboard pages.

- **[183] Formatting Helpers:** Report names and helpers that format lists and numbers for CSV cells.
- **[184] Mapping CSV:** One row per strip: status, confidence, prescribed vs strip fields, scores, reasons.
- **[185] Prescription CSV:** One row per prescription line: ingredients, resolution, schedule and match status.
- **[186] Candidates CSV:** One row per strip x line pair with every score and verdict.
- **[187] CSV Writer:** Writes the chosen report's header and rows to CSV text.

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[197] Job Status and Final Result:** job.json contents and the full AnalysisResult saved as result.json.

**How the files connect:**

- `analysis_service.py` [53] → `file_handler.py` [62]: saves `result.json`.
- `analysis_service.py` [53] → `report_service.py` [187] → [184] / [185] / [186]: each returns CSV text, saved as `mapping.csv`, `prescription.csv`, `candidates.csv`.
- [54] marks the job completed, which tells the frontend the result is ready.

## Step 18: Frontend Result Retrieval and Display

The Processing page (`frontend/src/components/ProcessingView.tsx`) polls the job status and opens the Results page when it is completed. The Results, History and Dashboard pages read the data through `frontend/src/lib/api.ts`.

**File:** `backend/app/routers/analysis.py`  
**File purpose:** HTTP endpoints for analyses: upload files, poll job status, fetch results, download CSV reports and serve images. Routers only translate HTTP; the work is done by services.

- **[38] Job Status Endpoint:** Returns the job with per-stage progress; the Processing page polls it.
- **[39] Result Retrieval:** Returns the final AnalysisResult; 409 while the job is running or if it failed.
- **[40] CSV Report Download:** Sends the mapping, prescription or candidates CSV as a file download.
- **[41] File Serving:** Serves uploaded and oriented images of one analysis; rejects path-like names.
- **[37] History Endpoint:** Lists past analyses, newest first, as short summaries.

**File:** `backend/app/routers/dashboard.py`  
**File purpose:** HTTP endpoints for dashboard statistics and the system health check.

- **[190] Dashboard Endpoint:** Returns totals computed from all stored analyses.
- **[191] Health Endpoint:** Reports database size, Tesseract version, OCR model and Gemini status, and any problems.

**File:** `backend/app/services/report_service.py`  
**File purpose:** Builds the three CSV reports of an analysis and the summary statistics used by the history and dashboard pages.

- **[188] History Summary:** Short form of a job for the history list.
- **[189] Dashboard Statistics:** Totals over all analyses plus the five most recent.

**File:** `backend/app/models/schemas.py`  
**File purpose:** Pydantic models for the data passed between services and returned by the API.

- **[192] Quality and Evidence Models:** Image quality report and the evidence behind each detected strip ingredient.
- **[198] History, Dashboard and Health Responses:** Response shapes for the history list, dashboard and health check.

**How the files connect:**

- `api.job()` → [38] → `file_handler.py` [61]: the job with its stage progress.
- `api.result()` → [39] → `file_handler.py` [61]: the full `AnalysisResult` shown on the Results page.
- `reportUrl()` → [40]; `fileUrl()` → [41]: CSV downloads and strip images.
- `api.analyses()` → [37] → `report_service.py` [188]; `api.dashboard()` → [190] → [189]; `api.health()` → [191].

## Section index

All 198 numbered sections in code order, with the pipeline step(s) that explain them.

| No. | File | Section | Step |
|---|---|---|---|
| [1] | `main.py` | Imports | 1 |
| [2] | `main.py` | Logging Setup | 1 |
| [3] | `main.py` | Application Startup and Shutdown | 1 |
| [4] | `main.py` | Application Initialization and Middleware | 1 |
| [5] | `main.py` | Error Handlers and Router Registration | 1 |
| [6] | `main.py` | Application Instance | 1 |
| [7] | `core/config.py` | Settings Class and App Options | 1 |
| [8] | `core/config.py` | File Paths | 1 |
| [9] | `core/config.py` | Upload Limits | 1 |
| [10] | `core/config.py` | OCR Options | 1 |
| [11] | `core/config.py` | Image Quality Thresholds | 1 |
| [12] | `core/config.py` | Matching Weights and Thresholds | 1 |
| [13] | `core/config.py` | Gemini Fallback Options | 1 |
| [14] | `core/config.py` | Derived Values | 1 |
| [15] | `core/config.py` | Settings Loader | 1 |
| [16] | `core/exceptions.py` | Application Error Types | 1 |
| [17] | `core/exceptions.py` | Prescription Unreadable Error | 1 |
| [18] | `core/exceptions.py` | Exception Handlers | 1 |
| [19] | `database.py` | Cache Version and Ingredient Synonyms | 2 |
| [20] | `database.py` | Salt-Form and Mineral Words | 2 |
| [21] | `database.py` | Words Ignored During Detection | 2 |
| [22] | `database.py` | Product and Repository Structures | 2 |
| [23] | `database.py` | Load with Cache | 2 |
| [24] | `database.py` | Build Ingredient Aliases | 2 |
| [25] | `database.py` | Build Products | 2 |
| [26] | `database.py` | Build Lookup Indexes | 2 |
| [27] | `database.py` | Repository Queries | 2, 12 |
| [28] | `database.py` | Ingredient Canonicalisation | 2, 12 |
| [29] | `database.py` | Brand Stem | 2, 12 |
| [30] | `database.py` | Repository Singleton | 2 |
| [31] | `dependencies.py` | Shared Object Container | 2 |
| [32] | `dependencies.py` | Background Model Warm-up | 2 |
| [33] | `dependencies.py` | Container Construction | 2 |
| [34] | `dependencies.py` | Router Dependency | 2 |
| [35] | `routers/analysis.py` | Router Setup | 3 |
| [36] | `routers/analysis.py` | File Upload Endpoint | 3 |
| [37] | `routers/analysis.py` | History Endpoint | 18 |
| [38] | `routers/analysis.py` | Job Status Endpoint | 18 |
| [39] | `routers/analysis.py` | Result Retrieval | 18 |
| [40] | `routers/analysis.py` | CSV Report Download | 18 |
| [41] | `routers/analysis.py` | File Serving | 18 |
| [42] | `services/analysis_service.py` | Service Setup | 4 |
| [43] | `services/analysis_service.py` | Analysis Start and Upload Validation | 4 |
| [44] | `services/analysis_service.py` | Job Creation and File Storage | 4 |
| [45] | `services/analysis_service.py` | Background Queue | 5 |
| [46] | `services/analysis_service.py` | Failure Handling | 5 |
| [47] | `services/analysis_service.py` | Run Setup | 5 |
| [48] | `services/analysis_service.py` | Stage 1: Validating | 5 |
| [49] | `services/analysis_service.py` | Stage 2: Strip Processing | 6 |
| [50] | `services/analysis_service.py` | Stage 3: Prescription Processing | 10 |
| [51] | `services/analysis_service.py` | Stage 4: Medicine Resolution | 12 |
| [52] | `services/analysis_service.py` | Stage 5: Medicine Matching | 14 |
| [53] | `services/analysis_service.py` | Stage 6: Report Generation | 17 |
| [54] | `services/analysis_service.py` | Job Completion | 17 |
| [55] | `utils/file_handler.py` | File Helpers | 4 |
| [56] | `utils/file_handler.py` | File Content Checks | 4 |
| [57] | `utils/file_handler.py` | Upload Validation | 4 |
| [58] | `utils/file_handler.py` | Strip Count Validation | 4 |
| [59] | `utils/file_handler.py` | Job Store and Folder Paths | 4 |
| [60] | `utils/file_handler.py` | Job Creation | 4 |
| [61] | `utils/file_handler.py` | Reading Jobs and Results | 4 |
| [62] | `utils/file_handler.py` | Saving Jobs, Results and Reports | 4 |
| [63] | `utils/file_handler.py` | Stage Progress Updates | 5 |
| [64] | `utils/file_handler.py` | Interrupted Job Recovery | 2 |
| [65] | `services/strip_service.py` | OCR Digit Fixes | 9 |
| [66] | `services/strip_service.py` | Unit-less Strength Numbers | 9 |
| [67] | `services/strip_service.py` | Composition Decision: Unclear Spellings | 9 |
| [68] | `services/strip_service.py` | Composition Decision: Ingredients Found | 9 |
| [69] | `services/strip_service.py` | Composition Decision: Brand Only | 9 |
| [70] | `services/strip_service.py` | Strip Service Setup | 6 |
| [71] | `services/strip_service.py` | Strip Image Validation | 6 |
| [72] | `services/strip_service.py` | Orientation Correction | 7 |
| [73] | `services/strip_service.py` | Adaptive Rotation OCR | 8 |
| [74] | `services/strip_service.py` | OCR Readability Check | 9 |
| [75] | `services/strip_service.py` | Ingredient and Brand Detection | 9 |
| [76] | `services/strip_service.py` | Strength and Dosage Form Extraction | 9 |
| [77] | `utils/image_validation.py` | Image Loading | 6 |
| [78] | `utils/image_validation.py` | Quality Metrics | 6 |
| [79] | `utils/image_validation.py` | Image Quality Rules | 6 |
| [80] | `utils/image_validation.py` | OCR Text Readability | 9 |
| [81] | `ocr/strip_ocr.py` | OCR Parameters | 7 |
| [82] | `ocr/strip_ocr.py` | Geometry Helpers | 7 |
| [83] | `ocr/strip_ocr.py` | Orientation Result and OCR Engine | 7 |
| [84] | `ocr/strip_ocr.py` | Model Loading | 2 |
| [85] | `ocr/strip_ocr.py` | VGG16 Orientation Model | 7 |
| [86] | `ocr/strip_ocr.py` | Rotation Prediction | 7 |
| [87] | `ocr/strip_ocr.py` | Orientation Pipeline | 7 |
| [88] | `ocr/strip_ocr.py` | Text Detection and Recognition | 8 |
| [89] | `ocr/strip_ocr.py` | Box Filtering and Crop Preparation | 8 |
| [90] | `ocr/strip_ocr.py` | Engine Singleton | 2 |
| [91] | `services/medicine_service.py` | Constants and Result Types | 9 |
| [92] | `services/medicine_service.py` | Resolver Setup | 9 |
| [93] | `services/medicine_service.py` | Known Strengths | 9 |
| [94] | `services/medicine_service.py` | Fuzzy Alias Matching | 9 |
| [95] | `services/medicine_service.py` | Token Scan | 9 |
| [96] | `services/medicine_service.py` | Ingredient Detection | 9 |
| [97] | `services/medicine_service.py` | Combination Partner Search | 9 |
| [98] | `services/medicine_service.py` | Brand Detection | 9 |
| [99] | `services/medicine_service.py` | Generic Name Parsing | 12 |
| [100] | `services/medicine_service.py` | Name Resolution Entry | 12 |
| [101] | `services/medicine_service.py` | Name Clean-up | 12 |
| [102] | `services/medicine_service.py` | Resolution Step 1: Ingredient Names | 12 |
| [103] | `services/medicine_service.py` | Resolution Step 2: Brand Lookup | 12 |
| [104] | `services/medicine_service.py` | Composition Check and Ambiguity | 12 |
| [105] | `services/medicine_service.py` | Resolution Step 3: Partial Generic Name | 12 |
| [106] | `services/medicine_service.py` | Apply Resolution to an Item | 12 |
| [107] | `services/medicine_service.py` | Resolve All Items | 12 |
| [108] | `utils/text_normalizer.py` | Text Normalisation | 9 |
| [109] | `utils/text_normalizer.py` | OCR Spelling Tolerance | 9 |
| [110] | `utils/text_normalizer.py` | Dosage-Form Detection | 9 |
| [111] | `utils/strength.py` | Strength Parsing | 9 |
| [112] | `utils/strength.py` | Strength Comparison | 14 |
| [113] | `services/prescription_service.py` | OCR Text Clean-up | 11 |
| [114] | `services/prescription_service.py` | Name Fragment Clean-up | 11 |
| [115] | `services/prescription_service.py` | Abbreviation Loading | 10 |
| [116] | `services/prescription_service.py` | Tesseract Setup | 2 |
| [117] | `services/prescription_service.py` | Service Setup and Name Lookup | 10 |
| [118] | `services/prescription_service.py` | Prescription Extraction Entry | 10 |
| [119] | `services/prescription_service.py` | PDF Text Extraction | 10 |
| [120] | `services/prescription_service.py` | Scanned PDF Fallback | 10 |
| [121] | `services/prescription_service.py` | Image OCR and Layout Repair | 10 |
| [122] | `services/prescription_service.py` | Records to Prescription Items | 11 |
| [123] | `ocr/prescription_parser.py` | Tesseract Location | 2 |
| [124] | `ocr/prescription_parser.py` | Abbreviation Dictionaries | 10 |
| [125] | `ocr/prescription_parser.py` | Image Preprocessing | 10 |
| [126] | `ocr/prescription_parser.py` | Multi-Mode Tesseract OCR | 10 |
| [127] | `ocr/prescription_parser.py` | OCR Text Normalisation | 11 |
| [128] | `ocr/prescription_parser.py` | Dose Pattern Helpers | 11 |
| [129] | `ocr/prescription_parser.py` | Medicine Row Anchoring | 11 |
| [130] | `ocr/prescription_parser.py` | Instruction Clean-up | 11 |
| [131] | `ocr/prescription_parser.py` | Field Extractors | 11 |
| [132] | `ocr/prescription_parser.py` | Row Splitting and Name Cleaning | 11 |
| [133] | `ocr/prescription_parser.py` | Record Builder | 11 |
| [134] | `ocr/prescription_parser.py` | Parser: Labelled Blocks | 11 |
| [135] | `ocr/prescription_parser.py` | Parser: Labelled Blocks in Noisy Text | 11 |
| [136] | `ocr/prescription_parser.py` | Parser: Compact Lines | 11 |
| [137] | `ocr/prescription_parser.py` | Prescription Area Detection | 11 |
| [138] | `ocr/prescription_parser.py` | Record De-duplication | 11 |
| [139] | `ocr/prescription_parser.py` | Parser: Numbered Rx Blocks | 11 |
| [140] | `ocr/prescription_parser.py` | Parser: Field Labels | 11 |
| [141] | `ocr/prescription_parser.py` | Parser: Table Rows | 11 |
| [142] | `ocr/prescription_parser.py` | Run All Parsers | 11 |
| [143] | `ocr/prescription_layout.py` | Cell and Label Helpers | 11 |
| [144] | `ocr/prescription_layout.py` | Word Boxes to Lines | 11 |
| [145] | `ocr/prescription_layout.py` | Medicine Row Detection | 11 |
| [146] | `ocr/prescription_layout.py` | Layout Record Extraction | 11 |
| [147] | `ocr/prescription_layout.py` | Row Band Collection | 11 |
| [148] | `ocr/prescription_layout.py` | Completeness Scoring | 11 |
| [149] | `ocr/prescription_layout.py` | Fill Missing Fields | 11 |
| [150] | `ocr/prescription_layout.py` | Merge OCR and Layout Results | 11 |
| [151] | `ocr/prescription_layout.py` | Visual Duration Column | 11 |
| [152] | `ocr/prescription_layout.py` | Duration Repair | 11 |
| [153] | `services/llm_service.py` | Prompt and Reply Schemas | 13 |
| [154] | `services/llm_service.py` | Call Budget | 13 |
| [155] | `services/llm_service.py` | Gemini Client Setup | 13 |
| [156] | `services/llm_service.py` | Response Cache | 13 |
| [157] | `services/llm_service.py` | Gemini Request and Error Handling | 13 |
| [158] | `services/llm_service.py` | Gemini Tasks | 13 |
| [159] | `services/llm_service.py` | Strip Fallback | 13 |
| [160] | `services/llm_service.py` | Prescription Name Fallback | 13 |
| [161] | `services/llm_service.py` | Prescription Line Fallback | 13 |
| [162] | `services/llm_service.py` | Visibility Checks | 13 |
| [163] | `services/llm_service.py` | Proposal Verification | 13 |
| [164] | `services/llm_service.py` | Line Verification | 13 |
| [165] | `services/llm_service.py` | Service Singleton | 13 |
| [166] | `services/matching_service.py` | Ingredient Relation | 14 |
| [167] | `services/matching_service.py` | Name Score | 14 |
| [168] | `services/matching_service.py` | Form and Strength Verdicts | 14 |
| [169] | `services/matching_service.py` | Candidate Scoring | 14 |
| [170] | `services/matching_service.py` | Compatibility Rules | 14 |
| [171] | `services/matching_service.py` | Assignment Constants | 15 |
| [172] | `services/matching_service.py` | Hungarian Cost | 15 |
| [173] | `services/matching_service.py` | Confidence Calculation | 16 |
| [174] | `services/matching_service.py` | Result Builders | 16 |
| [175] | `services/matching_service.py` | Score All Pairs | 14 |
| [176] | `services/matching_service.py` | Hungarian Algorithm | 15 |
| [177] | `services/matching_service.py` | Unusable Strips | 16 |
| [178] | `services/matching_service.py` | Unassigned Strips | 16 |
| [179] | `services/matching_service.py` | Assigned Strip | 16 |
| [180] | `services/matching_service.py` | Ambiguity Check | 16 |
| [181] | `services/matching_service.py` | Confidence and Final Status | 16 |
| [182] | `services/matching_service.py` | Prescription Line Summary | 16 |
| [183] | `services/report_service.py` | Formatting Helpers | 17 |
| [184] | `services/report_service.py` | Mapping CSV | 17 |
| [185] | `services/report_service.py` | Prescription CSV | 17 |
| [186] | `services/report_service.py` | Candidates CSV | 17 |
| [187] | `services/report_service.py` | CSV Writer | 17 |
| [188] | `services/report_service.py` | History Summary | 18 |
| [189] | `services/report_service.py` | Dashboard Statistics | 18 |
| [190] | `routers/dashboard.py` | Dashboard Endpoint | 18 |
| [191] | `routers/dashboard.py` | Health Endpoint | 18 |
| [192] | `models/schemas.py` | Quality and Evidence Models | 18 |
| [193] | `models/schemas.py` | Strip Profile | 9 |
| [194] | `models/schemas.py` | Prescription Item and Result | 11 |
| [195] | `models/schemas.py` | Scores and Match Results | 16 |
| [196] | `models/schemas.py` | Job States and Stages | 5 |
| [197] | `models/schemas.py` | Job Status and Final Result | 17 |
| [198] | `models/schemas.py` | History, Dashboard and Health Responses | 18 |

Not numbered: the empty `__init__.py` files and the tests in `backend/tests/` (see section 11 of this README).
