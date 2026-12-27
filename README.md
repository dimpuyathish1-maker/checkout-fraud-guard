# FraudGuard AI — Checkout Fraud Guard

An API-backed **finance & fraud detection anomaly website** that scores checkout transactions in real time using a 3-layer hybrid risk engine and explains *why* every flag fired.

## How It Works

Every transaction passes through three complementary scoring layers combined into a single **0–100 risk score**:

1. **Deterministic Rules (40%)** — 14 checkout guard policies checking amount spikes vs. user baseline, 1-hour velocity bursts, IP vs. billing country mismatches, AVS/CVV failures, geo-distance anomalies, high-risk merchant categories (`crypto`, `gift_cards`, `wire_transfer`, `gambling`, `luxury_resale`), card-testing retries, new devices on established accounts, disposable emails, and late-night high-value orders.
2. **Unsupervised Outlier Detection (25%)** — `IsolationForest` trained across 15 engineered transaction features to catch unusual combinations that don't match known rules.
3. **Supervised Classification Model (35%)** — `LogisticRegression` trained on synthetic labeled checkout data, producing both a fraud probability and per-feature risk contributions.

### Decisions
- **APPROVE** (`< 40`): Low risk, consistent with cardholder baseline.
- **REVIEW** (`40–69`): Moderate risk, recommended for step-up verification or manual review.
- **BLOCK** (`≥ 70`): High risk (or critical AVS/CVV + country mismatch override).

## Website Features

- **Simulated Live Stream** — Start/pause real-time transaction scoring, inject fraud or legitimate transactions on demand, and watch the live risk timeline chart update.
- **CSV Batch Upload** — Drag and drop a `.csv` file (up to 1,000 rows), filter by decision (`All`, `Block`, `Review`, `Approve`), and export the scored results. Includes a downloadable `sample_transactions.csv`.
- **Single Transaction Form** — Score individual checkout requests with one-click presets (`Normal`, `Review`, `Fraud`).
- **Explainability Drawer** — Click any transaction row to inspect the 3-layer score breakdown, triggered rules with severity and plain-English reasons, and top ML risk drivers.

## Project Structure

```text
fraudguard/
├── backend/
│   ├── engine.py          # Hybrid rules + Isolation Forest + Logistic Regression engine
│   └── main.py            # FastAPI REST API + static frontend server
├── frontend/
│   ├── index.html         # Single-page checkout guard dashboard
│   ├── styles.css         # Responsive dark fintech UI
│   └── app.js             # Live stream, CSV batch uploader, form & explainability drawer
├── requirements.txt
└── sample_transactions.csv
```

## API Endpoints

- `GET /api/health` — Engine status and model metadata
- `POST /api/score` — Score a single transaction JSON payload
- `GET /api/stream/next?bias=normal|fraud|legit` — Generate and score a simulated checkout event
- `GET /api/events` — Recent scored events and summary KPIs
- `POST /api/batch` — Upload and score a `.csv` batch (sorted highest risk first)
- `GET /api/sample-csv` — Download the sample 12-row dataset

## Run Locally

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Then open `http://127.0.0.1:8000` in your browser.

## Deployed Website

> Not deployed to a public URL yet. You can run it locally using the command above, or deploy it directly to **Render**, **Railway**, or **Fly.io** with:
> - **Build Command**: `pip install -r requirements.txt`
> - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
