# 💊 Medicine Strip Mapper

**Match photos of dispensed medicine strips to a digital prescription, automatically.**

Upload a prescription (PDF or image) and photos of the picked medicine strips. The app reads both and pairs each strip with its prescription line. Every strip gets a status, **✅ Matched**, **⚠️ Needs Verification** or **❌ Unmatched**, along with a confidence score and the reasons for it.

> ⚕️ **Decision support only.** A pharmacist must check every result before anything is dispensed.

---

## ✨ Highlights

- **Strip OCR pipeline**: background removal (rembg), orientation correction (VGG16), then text detection and recognition (docTR + EasyOCR)
- **Prescription reading**: parses the PDF text layer directly, and uses Tesseract OCR for images and scanned PDFs
- **Ingredient-aware matching**: resolves brand names to their full active-ingredient composition using a database of ~175k medicines
- **One-to-one assignment** with the Hungarian algorithm; a strip is never forced onto an unrelated medicine
- **Explainable results**: field-level scores (ingredients, name, strength, form) and a confidence score (0–100) with reasons
- **Optional Gemini fallback** for text the rules can't interpret; every suggestion is checked against the database before it is used
- **Image quality gate**: blurry, dark or low-resolution photos are flagged with a request for a better photo
- **CSV export** and a stored history of past analyses

## 🧱 Tech Stack

| Layer | Tech |
|---|---|
| Backend | Python 3.11 · FastAPI · Pydantic v2 |
| OCR / ML | PyTorch · rembg · docTR · EasyOCR · Tesseract 5 · OpenCV |
| Matching | RapidFuzz · SciPy (Hungarian algorithm) · pandas |
| Frontend | Next.js 16 · React 19 · TypeScript · Tailwind CSS 4 |
| LLM (optional) | Google Gemini |

## 🔄 How It Works

```
Prescription + strip photos
        │
        ▼
 1. Validate uploads  →  2. Read strips (OCR)  →  3. Read prescription
        │
        ▼
 4. Resolve names → ingredients  →  5. Score + Hungarian matching  →  6. Report (JSON / CSV)
```

## 🚀 Quick Start

**Prerequisites:** Python 3.11, Node.js 20+, and [Tesseract OCR 5](https://github.com/UB-Mannheim/tesseract/wiki)

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # optional: add GEMINI_API_KEY
uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000**. The API runs at **http://localhost:8000** (interactive docs at `/docs`).

> The first analysis can take ~30 s while the OCR models load. Later runs are faster.

## 🧪 Tests

```bash
cd backend
pytest
```

The tests don't need the OCR models or an API key: strip OCR and the Gemini client are replaced with fakes.

## 📁 Project Structure

```
backend/
  app/
    routers/     API endpoints
    services/    analysis pipeline (strips, prescription, matching, reports, LLM)
    ocr/         strip OCR + prescription parsing
    utils/       image checks, text & strength parsing
  data/          medicine dataset + abbreviation tables
  models/        VGG16 orientation classifier
  tests/         pytest suite
frontend/
  src/app/       Dashboard, New Analysis, Processing, Results, History
```

## 📖 Detailed Documentation

For the full pipeline, matching formula, environment variables, API reference and a step-by-step code walkthrough, see **[WORKFLOW.md](WORKFLOW.md)**.

## ⚠️ Limitations

- Supports digitally generated prescriptions only (no handwriting)
- Runs on CPU: a few seconds per strip, one analysis at a time
- Matching weights are hand-set starting values, not tuned on a labelled dataset
- Single-user and file-based storage with no authentication; meant for local use
