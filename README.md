# OCR + Document Classifier (Multi-model Docker Compose)

This repository serves a FastAPI app (`p2.py`) that performs OCR on TIF/TIFF files and classifies documents with a scikit‑learn model. The Docker setup runs four containers of the same app, each bound to a different model.

## Services and Ports
- 8001 → `/app/models/best_model_100.pkl`
- 8002 → `/app/models/best_model_200.pkl`
- 8005 → `/app/models/best_model_500.pkl`
- 8010 → `/app/models/best_model.pkl`

Each container exposes Swagger at `/docs`.

## Build and Run (Windows PowerShell)
```powershell
# From repo root
docker compose build
docker compose up -d

# Check containers
docker compose ps

# Tail logs (example: 100)
docker compose logs -f cls_100
```

Then open in your browser:
- http://localhost:8001/docs (model_100)
- http://localhost:8002/docs (model_200)
- http://localhost:8005/docs (model_500)
- http://localhost:8010/docs (best_model)

## Volumes and Persistence
Each service mounts its own history and OCR JSON output folders:
- `_history/<variant>` → `/app/_history`
- `_ocr_json_api/<variant>` → `/app/_ocr_json_api`

These directories are created automatically by the app or Docker when needed.

## Environment Variables
- `MODEL_PATH` (per service): selects the model inside the image.
- `OCR_LANG` (default: `eng`)
- `TESSERACT_CMD` (inside container: `/usr/bin/tesseract`)
- `SAVE_OCR_JSON` (default: `true`)
- `OCR_JSON_DIR` (default: `/app/_ocr_json_api`)
- `HISTORY_DIR` (default: `/app/_history`)

## Development (local, without Docker)
```powershell
# Ensure Tesseract is installed on Windows and set TESSERACT_CMD if needed
# e.g. $env:TESSERACT_CMD = 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'

pip install -r requirements.txt
$env:MODEL_PATH = "best_model.pkl"
uvicorn p2:app --host 127.0.0.1 --port 8000 --reload
```
