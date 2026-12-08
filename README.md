# SmartSole — ML-based Diabetic Foot Ulcer risk screening

Smart-insole dashboard (Next.js) backed by a Python machine-learning service. Each insole sends four
FSR pressure readings (FSR 1-4); the right shoe also sends skin/shoe temperature, humidity and motion.
Upload the left and right terminal logs from one session and the **Southampton-trained sensor-pattern
model** (KMeans + Isolation Forest, trained in Google Colab) reports whether the session's pattern is
typical or unusual compared with its training sessions, which group it resembles, and what stands
out, plus evidence-based clinical alerts. It is a pattern check, not an ulcer prediction.

```
┌──────────────────────────┐      ┌──────────────────────────────────────────────┐
│ Next.js (app/)           │      │ Python ML service (ml/)  FastAPI + sklearn   │
│  /        patient flow   │─────▶│  parsing → feature engineering → model       │
│  /admin   data & models  │ API  │  SQLite: sessions, model registry, pred. log │
│  /api/*   thin proxies   │      │  joblib model artefacts (versioned)          │
└──────────────────────────┘      └──────────────────────────────────────────────┘
```

## Quick start (local)

Requirements: Node 20+ and Python 3.11+.

```bash
npm install
npm run ml:setup          # creates ml/.venv and installs the Python deps
cp ml/.env.example ml/.env   # then set ADMIN_TOKEN (needed for /admin)
cp .env.example .env.local
```

Run the two processes in separate terminals:

```bash
npm run ml      # ML service on http://127.0.0.1:8000 (loads the bundled starter model instantly)
npm run dev     # web app on http://localhost:3000
```

- Dashboard: http://localhost:3000. Use the **demo recording** buttons to try it without hardware.
- Admin: http://localhost:3000/admin. Unlock it with the `ADMIN_TOKEN` from `ml/.env`.
- Tests: `npm run ml:test`.

## Input format (current firmware)
Save the phone terminal output (Serial Bluetooth Terminal) as `.txt` or `.csv`, one file per foot:

```
22:48:45.458 ===== SMART SHOE =====
22:48:45.497 Shoe Temp: 22.30 C          <- right shoe only
22:48:45.497 Humidity: 63.66 %
22:48:45.821 Skin/Object: 21.51 C
22:48:45.821 IR Ambient: 21.47 C
22:48:45.821 --- FSR RAW ADC ---
22:48:45.821 FSR 1: 812                  <- FSR 1-4 = great toe, 5th metatarsal, 1st metatarsal, heel (FSR_ZONES)
22:48:45.986 --- MOTION ---
22:48:45.986 AX: -0.15 AY: -0.58 AZ: -0.89
22:48:45.986 Acceleration: 1.07 g
22:48:45.986 Steps Estimate: 4
22:48:45.986 --------------------
```
Dummy left/right recordings in this format are in [`samples/`](samples/). The parser (`ml/app/parsing.py`) reads every `Label: value` pair, so any subset of sensors works. It
handles quoted CSV cells, the time in its own column, missing timestamps or headers, BOM and CRLF, decimal
commas, midnight rollover and step-counter resets. Sensor errors are ignored with a warning: a temperature outside
-10 to 60 °C (a disconnected probe reads -127), humidity outside 0-100 %, and FSR values outside 0-65535 (`ADC_MAX`; the shoes report values up to ~16000).
The older `Time,P1_Toe,P2_Met,P3_Heel,P4_Mid,Temp,Hum` table still works. Uploads are gzip-compressed
in the browser (about 10x smaller), so long recordings stay under Vercel's 4.5 MB request limit.

## Sensor-pattern model (Southampton, Colab)
`ml/models/southampton.joblib` holds `scaler`, `kmeans` (2 groups), `isolation_forest` and
`feature_columns` (41 statistics such as `L_Force_Calc_Max` and `R_Temp_1stMet_Mean`). For each session,
`ml/app/pattern_model.py`:
- computes Mean / Std / Min / Max / Range per sensor over the whole recording for each foot;
- fills features a shoe cannot measure with the training average, so they count as neutral and are listed in the result;
- reports the group (KMeans), Normal or Anomaly (Isolation Forest), an anomaly index from 0 to 100 (limit 50), and the most deviating features.

It loads with a restricted unpickler (scikit-learn / NumPy only), and a test confirms that the server's
scikit-learn version reproduces the Colab-trained (1.6.1) model exactly.

**Calibration (`ml/models/southampton_config.json`, or `SOUTHAMPTON_CONFIG` on Render as JSON):**
- `force_sensors` maps the model's sites to shoe zones: Calc to heel, 1stMet to met, 5thMet to mid, GT to toe.
- `force_calibration.adc.scale` converts raw FSR ADC to force. The default of 0.00379 N per ADC unit (the
  ADS1115 maximum of ~26400 counts at 3.3 V maps to ~100 N) is a
  **placeholder**. Calibrate each FSR with known weights and set the real factor.
- `temperature.source` is `none` by default because the training temperatures (about 12-18) do not match
  skin degrees C. Use `skin`, `shoe` or `skin_minus_ambient` with a `scale` and `offset` once the training units are known.
- Set `calibration_confirmed: true` when done, and the dashboard drops its "not confirmed" notice.

To use a newly trained Colab model, replace `southampton.joblib` (same dict layout) and push.

**Activity (sitting / standing / walking).** Each prediction records what the patient was doing; the
upload screen asks for it, and `activity` can also be sent to `POST /predict`. To use a model trained only on
that activity, put its file in `ml/models` and list it under `activity_models` in
`southampton_config.json`, for example `"walking": "southampton_walking.joblib"`. Activities without a file
fall back to the general model, and the result says which one ran. The activity is also detected from the
data (`ml/app/activity.py`): the step counter, heel/forefoot load shift and overall load. If the selection
disagrees with the detected activity, the dashboard shows a warning. The activity is saved with
predictions and admin sessions, so future training data is labelled by activity.

## AI analysis (OpenRouter LLMs), the 4th model
Tick **AI analysis** on the upload screen. It is opt-in because each run costs OpenRouter credit. It works like this:
- `ml/app/ai_analysis.py` sends a de-identified JSON summary of the session with a fixed clinical prompt (`PROMPT`, based on IWGDF guidance). The summary covers per-foot zone statistics, a short raw excerpt, temperature, humidity, steps, activity, profile and data-quality notes, and no names or IDs.
- **Models** are tried best-first from `ml/models/ai_models.json`. The list starts with Claude Fable 5.2, Gemini 4 Neon and GPT-6.2 Astra, ranked from December 2026 reasoning leaderboards. A model that errors, times out or returns invalid JSON is skipped, and the next one is tried. A model that just failed on every key is skipped for 10 minutes.
- **API keys:** `OPENROUTER_API_KEYS=key1,key2,key3` in `ml/.env` locally, and on Render under **Environment**. Never commit them. When a key is invalid, out of credit or over its limit (HTTP 401, 402 or 403), the next key is used, and later requests keep using it. Key 1 is re-checked after an hour.
- The dashboard shows the AI's risk (overall and per foot), its findings and recommendations, which model and key answered, and every attempt. `GET /admin/ai/status` shows the current key and which models are skipped.
- Cost: about $0.10 per analysis with the top model and about $0.02 with Grok 4.7. Accounts with no purchased credit can only use the cheaper models, so add credit to use the top ones.

## The ML backend (trainable risk classifier)

### Pipeline
1. **Parsing** (`ml/app/parsing.py`) reads the firmware CSV (`Time,P1_Toe,P2_Met,P3_Heel,P4_Mid,Temp,Hum`).
   It accepts any delimiter, an optional or reordered header, clock, second or millisecond timestamps,
   and a missing time column. It also writes a quality report covering malformed rows, flat-lined
   sensors, implausible temperatures and short recordings.
2. **Feature engineering** (`ml/app/features.py`) produces about 80 features per foot:
   - Per zone: mean, peak (p95), max, variability, load share, pressure per kg, time above 200 kPa.
   - Gait: cadence, stance fraction, forefoot/heel ratio, pressure-time integral.
   - Temperature and humidity: level, spread and trend.
   - **Contralateral**: ΔT against the other foot (mean, sustained rolling maximum, time above 2.2 °C)
     and pressure and humidity asymmetry.
   - Clinical: age, sex, weight, BMI, diabetes duration, HbA1c, neuropathy, PAD, deformity,
     prior ulcer, prior amputation. Missing values are allowed.
   - The original rule-based indices (PRS, TRS, MRS, TBI) are kept as knowledge-guided features.
3. **Models** (`ml/app/training.py`): Histogram Gradient Boosting, Random Forest and L2 Logistic
   Regression. All three are evaluated with **StratifiedGroupKFold grouped by patient**, so neither
   the other foot nor a repeat visit of the same patient can leak across folds. The run reports
   macro-F1, balanced accuracy, ROC-AUC, at-risk sensitivity and specificity, the confusion matrix
   and permutation feature importance. The best model by macro-F1 is saved as a new **version**.
4. **Inference** (`ml/app/inference.py`) returns, for each foot:
   - Class probabilities and a 0–100 risk score.
   - The top risk drivers (a counterfactual against a typical low-risk foot).
   - A warning when the input is out of distribution.
   - Model-independent clinical alerts: ΔT above 2.2 °C, peak pressure above 200 kPa, humidity above 75 %.

**Why this model family:** the data is tabular, the labelled set will be small at first, and
some clinical fields will be missing. Gradient-boosted trees and random forests are the most
data-efficient and robust choice for data like this. Deep sequence models (LSTM or CNN on the
raw signal) only make sense once there are thousands of labelled recordings.

### Starter (bootstrap) model
A pre-trained starter model ships in the repo at `ml/models/starter.joblib` (~10 KB), so a fresh
deployment is ready within seconds without training. If you change the feature engineering, the
synthetic generator or the pinned scikit-learn version, rebuild it with `npm run ml:build-starter`
and commit the file. If the bundle is missing or incompatible, the service falls back to training a
starter in the background.

The starter model is trained on simulated recordings, not real patients. Each simulated foot is
labelled by the legacy rules plus IWGDF-style clinical risk points. The UI marks this model as *"Starter model · trained on simulated data"*. Replace it by
training on real labelled data in `/admin`.

### Admin page (`/admin`)
| Tab | Purpose |
|---|---|
| Overview | Dataset size, class balance, training-readiness checks, active model metrics |
| Add data | One session at a time: profile, both logs and a label per foot, with a feature preview. Bulk import takes a manifest CSV plus the log files. Templates can be downloaded. |
| Dataset | Edit labels inline, exclude recordings, view the extracted features, recompute features, export the ML-ready CSV |
| Train model | Choose the data source (real, real + synthetic, or synthetic) and the algorithms. Cross-validates and registers the result. |
| Models | Version registry with full reports. Activate (roll back to) or delete a version. |
| Prediction log | Every dashboard assessment is stored. Label the real outcome later and add it to the dataset. |
| Data guide | Recording protocol, label definitions, file format, feature list |

Labels are per foot:
- **low**: no lesion.
- **moderate**: pre-ulcerative signs, or IWGDF risk category 2–3.
- **high**: active ulcer, or an ulcer developed during follow-up.

### ML service configuration (`ml/.env`)
| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_TOKEN` | *(empty → admin disabled)* | Token required by every `/admin` call |
| `PRESSURE_SCALE` | `100` | Raw pressure unit → kPa |
| `LOG_PREDICTIONS` | `true` | Store predictions for later labelling |
| `SMARTSOLE_DATA_DIR` | `ml/data` | SQLite DB and model files |
| `MIN_SAMPLES_PER_CLASS` / `MIN_PATIENTS` / `RECOMMENDED_SAMPLES` | `10` / `8` / `150` | Readiness thresholds |

The web app needs only `ML_API_URL` (default `http://127.0.0.1:8000`).

## Deployment
The web app goes on **Vercel**. The ML service needs its own host:

| Option | Cost | Data persistence | Notes |
|---|---|---|---|
| **Render free** + keep-alive ping | free | **none**: uploaded data and trained models are wiped on every restart/redeploy | Fine for demos and screening with the shipped starter model |
| **Railway** with a volume | small monthly fee after trial | yes | Recommended once you collect real clinical data |

### Free: ML service on Render (with a 10-minute keep-alive ping)
`render.yaml` (repo root) is a Render Blueprint that configures everything:
the free plan, the Singapore region, the ML Dockerfile, the `/health` check, single-thread
training for the 0.1-CPU instance, and a temporary-storage warning in `/admin`.
1. Render dashboard → **New → Blueprint** → connect this GitHub repo → **Apply**.
2. When asked, set `ADMIN_TOKEN` to a long random secret (this is the `/admin` password).
3. Wait for the deploy to go **Live**, then open `https://<service>.onrender.com/health`.
   It answers within seconds, because the pre-trained starter model ships in the repo.
4. **Keep it awake:** free services sleep after 15 minutes without traffic. Create a free
   monitor at [cron-job.org](https://cron-job.org) or [UptimeRobot](https://uptimerobot.com)
   that requests `https://<service>.onrender.com/health` **every 10 minutes**. One always-on
   service uses about 720-744 of Render's 750 free hours per month, so keep only this one service awake.
5. In Vercel, set `ML_API_URL` to `https://<service>.onrender.com` and redeploy.

Free-tier limits to know:
- No persistent disk, so every restart or redeploy wipes uploaded sessions, the prediction log
  and trained models. The bundled starter always comes back. Export your dataset from
  **Dataset → Export ML dataset (CSV)** regularly. `render.yaml` only redeploys when `ml/` changes.
- 0.1 CPU and 512 MB RAM: predictions are fine, but training on real data is slow
  (it runs in the background).

### ML service on Railway (persistent)
`railway.json` (repo root) tells Railway to build `ml/Dockerfile`, so leave the service's
Root Directory empty.
1. New Project → Deploy from GitHub repo → this repository.
2. Add a **Volume** to the service mounted at `/data` (database + trained models).
3. **Variables:** `ADMIN_TOKEN` = a long random secret. Optional: `PRESSURE_SCALE`, `LOG_PREDICTIONS`.
4. **Settings → Networking → Generate Domain** (the app listens on Railway's `$PORT`).

On first boot the service answers immediately and trains the starter model in the background
(about 2 minutes). `/health` shows `"training": "bootstrap"` until it is ready.

### Web app on Vercel
1. Add New Project → import this repository (framework: Next.js, root directory: repo root).
2. Environment variable `ML_API_URL` = the Railway domain, e.g. `https://xxxx.up.railway.app`.
3. Deploy, then open `/admin` and unlock it with the Railway `ADMIN_TOKEN`.

Training runs as a background job (the admin page polls `/admin/train/status`), so it is not
limited by Vercel's request timeout.

### Single server (Docker Compose)
```bash
cp ml/.env.example ml/.env   # set ADMIN_TOKEN
docker compose up -d --build # ml on :8000, web on :3000
```
Put a reverse proxy with HTTPS (e.g. Caddy) in front for public access.

> SmartSole is a screening aid, not a diagnostic device. Predictions must be interpreted by a
> qualified clinician alongside a physical foot examination.
