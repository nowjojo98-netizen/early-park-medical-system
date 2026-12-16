# Early Park — AI Parkinson's Neuro-Monitoring System

Early Park is a full-stack medical monitoring application built around a wearable wristband that streams heart rate, tremor, EMG and RR-interval data. A machine-learning model screens each reading for Parkinsonian tremor patterns, and doctors, patients and administrators each get a dedicated dashboard.

## Live Links

| Component | URL |
| --- | --- |
| **Public website (frontend, Vercel)** | https://early-park.vercel.app |
| **Backend API (Railway)** | https://early-park-production.up.railway.app |
| Interactive API docs (Swagger) | https://early-park-production.up.railway.app/docs |
| OpenAPI schema | https://early-park-production.up.railway.app/openapi.json |
| Model metrics | https://early-park-production.up.railway.app/api/model-metrics |
| Source code (this repository) | https://github.com/nowjojo98-netizen/early-park-medical-system |

Open https://early-park.vercel.app in any modern browser — no local installation is needed. Sign in on the auth screen as a patient, doctor or admin; all API calls from the static frontend go to the Railway backend over HTTPS.

## Architecture

- **Frontend** — a single self-contained `index.html` (Arabic RTL / English UI, offline chart renderer, PDF export via the backend). Hosted separately on Vercel as a static site. The production backend URL is injected at build time from the `PD_API_BASE` environment variable (`frontend/build.mjs` writes `config.js`).
- **Backend** — Python FastAPI (`app.py`) served by uvicorn, deployed on Railway. Exposes REST endpoints for telemetry ingestion, ML screening, doctors, patients, accounts, admin overview, authentication sessions and PDF reports. CORS is enabled for the standalone frontend origin.
- **Database** — SQLite. On Railway the database is ephemeral per deployment and is re-seeded with the project's bundled sample telemetry (`parkinson_diacure.db`, 549 readings). Local databases and admin credentials are intentionally **not** committed to this repository.
- **ML model** — `medical_ai_model.pkl` (scikit-learn) trained on the wearable sensor dataset; screening output includes prediction, confidence, HRV (RMSSD), explainability features, smoothing and irregular-screening reasons.

## Repository Layout

```
app.py                     FastAPI backend (REST API, auth, admin, PDF report)
main.py                    Production entrypoint (uvicorn)
requirements.txt           Python dependencies
.python-version            Python version for hosting
index.html                 Frontend source (copied into frontend/ for Vercel build)
logo.png / chart.umd.min.js  Static frontend assets
medical_ai_model.pkl       Trained screening model
train_model.py             Model training script
*.csv / test_metrics.json  Evaluation datasets and metrics
frontend/                  Vercel static project (index.html, assets, build.mjs, vercel.json)
```

## Production Environment Variables

| Platform | Variable | Value | Purpose |
| --- | --- | --- | --- |
| Vercel (Production) | `PD_API_BASE` | `https://early-park-production.up.railway.app` | Backend base URL embedded into `config.js` during the static build |
| Railway | `PORT` | provided automatically by Railway | Port bound by uvicorn |

The build fails if `PD_API_BASE` points to `localhost`, `127.0.0.1` or `0.0.0.0`, so the deployed site never depends on a local server.

## Local Development

Backend:

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:8000
```

Frontend (optional standalone preview with Vercel build step):

```bash
cd frontend
PD_API_BASE=http://127.0.0.1:8000 node build.mjs
# serve the generated dist/ folder, or simply open http://127.0.0.1:8000 served by the backend
```

## Main API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/model-metrics` | Model accuracy and evaluation summary |
| POST | `/api/telemetry` | Sensor reading -> ML analysis and storage |
| POST | `/api/telemetry/manual` | Manual reading entry |
| GET | `/api/telemetry/latest` | Latest stored reading |
| GET | `/api/history?limit=N` | Recent telemetry history |
| GET | `/api/report/pdf` | PDF report (optionally `patient_id`, `limit`) |
| POST | `/api/auth/login` / `/api/auth/logout` | Session login/logout for patient, doctor, admin |
| GET | `/api/auth/me?session_token=...` | Current session identity |
| GET/POST | `/api/doctors`, `/api/doctors/{id}/patients` | Doctor directory and linked patients |
| GET/POST | `/api/patients`, `/api/patients/{id}` | Patient profiles |
| POST | `/api/patients/{id}/screening`, `/doctor` | Update screening score / link doctor |
| GET | `/api/patients/{id}/history` | Patient telemetry history |
| GET | `/api/admin/overview` | Admin dashboard data (admin session required) |
| DELETE | `/api/admin/patients/{id}`, `/api/admin/doctors/{id}`, `/api/admin/accounts/{id}` | Admin deletions (admin session required) |

## Deployment Notes

- **Vercel**: project root `frontend/`. `vercel.json` runs `node build.mjs` (no dependencies) and serves `dist/`. Set the `PD_API_BASE` production environment variable before deploying.
- **Railway**: `railway up` from the repository root; Nixpacks installs `requirements.txt` and starts `uvicorn app:app --host 0.0.0.0 --port $PORT` (same command shown in `render.yaml`).
- **Security / data**: `parkinson_diacure.db`, `admin_config.json`, archives, backups and local scratch folders are excluded from this repository. Never commit production credentials.
