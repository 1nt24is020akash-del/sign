# Real-Time Indian Sign Language Translator

**Subtitle:** Continuous Sign Recognition with Adaptive Fingerspelling Fallback  
**Institution:** Sir M. Visvesvaraya Institute of Technology — Department of Information Science and Engineering (5th Semester Mini Project, 2026)

## Key Capabilities

- **Live Browser Webcam Acquisition:** Video-only `640×480` capture via MediaDevices + HTML Canvas, transmitted as framed JPEG bytes over a single managed WebSocket session without audio or persistent video storage.
- **Continuous Sign Recognition (228-D):** MediaPipe Holistic extracts 21 left-hand, 21 right-hand, and 33 pose `(x, y, z)` landmarks plus 3 presence flags, shoulder-normalised and buffered up to 256 frames for PyTorch BiGRU + CTC decoding.
- **Adaptive Fingerspelling Fallback (128-D):** User-selected mode extracts 2-hand landmarks + 2 presence flags with wrist/scale/depth normalisation, evaluated by a balanced 300-tree Random Forest and up to 7 RF/SVM specialist classifiers with temporal averaging every 3rd frame and explicit letter confirmation.
- **Unified Message Composition & Speech:** Both pipelines feed a shared token timeline formatted by a local lightweight Python NLP module and spoken on demand via the browser Speech Synthesis API.

## Local Development Setup

### 1. Backend (FastAPI + Uvicorn)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --app-dir . --host 0.0.0.0 --port 8000
```

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Docker Deployment

```bash
docker compose up --build
```

- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:8000/api/health`

## Running Tests

```bash
# Backend & Integration tests
backend\.venv\Scripts\python.exe -m pytest tests/backend tests/integration -v

# Frontend tests & production build
npm --prefix frontend test
npm --prefix frontend run build
```

See [docs/architecture.md](docs/architecture.md) and [docs/dataset_and_models.md](docs/dataset_and_models.md) for protocol schemas, dataset instructions, and model artifact paths.
