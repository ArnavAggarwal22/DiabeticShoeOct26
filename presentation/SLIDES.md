# SmartSole: slide material for the PPT

All pictures are in `presentation/images/`. The diagrams (01–07) are 3200 × 1800 (16:9) and can fill a whole slide. The app screenshots (10–20) come from the real running app (the "Unusual" demo recording). The HTML sources for the diagrams are in `presentation/src/` if you want to change any wording.

> The diagrams are **schematics, not photographs**. Use your own photos of the physical shoe for anything that claims to show the real hardware.

---

## Your template slide: "Physical prototype and sensor placement"

| Placeholder | What to put there |
|---|---|
| **Complete shoe** | Your own photo of the finished shoe (pair). No picture of mine replaces this. |
| **Instrumented insole** | Your own insole photo. If there's room, put `05_sensor_placement.png` beside it as the labelled schematic (cropped to the two insoles). |
| **Embedded electronics** | Your own photo of the board, wiring or enclosure. Use `06_electronics_block.png` as a companion slide that explains the signal path. |
| **Working demonstration** | `12_app_dashboard_top.png` (best single picture). Alternatives: `11_app_profile_upload.png` (input screen) or `17_app_right_foot.png` (live sensor values). |

Caption suggestions:
- Complete shoe: "Bilateral smart shoes: 4 FSRs per insole; right shoe adds temperature, humidity, IR skin temperature and motion."
- Instrumented insole: "FSR sites: great toe, 1st metatarsal head, 5th metatarsal head/midfoot, heel."
- Embedded electronics: "Microcontroller + sensors stream one reading every ~3 s over Bluetooth to a phone."
- Working demonstration: "Uploaded recording analysed in seconds: unusual pattern flagged, per-foot risk and alerts."

---

## Suggested slide order

### 1. System architecture: `01_system_architecture.png`
**Say:** Two instrumented shoes send readings over Bluetooth to a phone, which saves one log per foot. The clinician uploads both logs to the SmartSole web app on Vercel. The app compresses them and forwards them to our ML service on Render, which runs the models and sends results back to the dashboard. The optional AI analysis goes through OpenRouter.

### 2. Backend pipeline: `02_backend_pipeline.png`
**Say:** Every analysis follows six steps: receive, parse and clean, check, features, models, results. The parser reads the raw phone-terminal format and drops impossible sensor values (for example a −127 °C probe error). It also detects whether the patient was sitting, standing or walking and warns if that disagrees with what was selected. A normal analysis takes 1–3 seconds.

### 3. The four models: `03_four_models.png`
**Say:**
- KMeans and Isolation Forest are the models we trained in Google Colab on 169 Southampton sessions. They tell us which pattern group the session belongs to and whether it looks typical or unusual.
- The ulcer-risk classifier gives low, moderate or high risk per foot.
- The AI analysis gives an independent written assessment based on IWGDF guidance.

The clinician can pick any combination of the four. We verified that each model gives the same answer alone or combined.
**Be honest about:** the risk classifier currently runs on a starter model trained on simulated patients. It gets replaced once real labelled sessions are added in /admin.

### 4. AI fallback: `04_ai_fallback.png`
**Say:** Ten language models are tried best-first, with three API keys. A key that runs out of credit is swapped automatically for the next one. A model that fails is skipped and the next one is tried. Temperature is 0, so the same data gives repeatable answers. In a live check, every number the AI quoted matched the data.

### 5. Sensor placement: `05_sensor_placement.png`
**Say:** Pressure sensors sit under the common ulcer sites: great toe, 1st and 5th metatarsal heads, and heel. The right shoe also measures skin and in-shoe temperature, humidity and motion. Inflammation and maceration show up there before an ulcer does.

### 6. Embedded electronics: `06_electronics_block.png`
**Say:** Sensors connect to a microcontroller (12-bit ADC for the FSRs, digital bus for the others). It formats one text block every ~3 s and streams it over Bluetooth serial to the phone.
**Edit before presenting:** replace the generic part names with your exact components (microcontroller, IR sensor, humidity sensor, IMU model).

### 7. Frontend: `07_frontend_and_stack.png`
**Say:** The clinician goes from landing to profile and upload, then processing, then the dashboard. A token-protected /admin page is used to add labelled data, train and compare models, and review the prediction log. Tech stack: Next.js 16 / React 19 on Vercel, Python FastAPI / scikit-learn on Render. 58 automated tests; auto-deploy from GitHub.

### 8. Live demo screenshots (one or two slides)
| File | Shows |
|---|---|
| `10_app_landing.png` | Landing page |
| `11_app_profile_upload.png` | Patient profile, both shoe logs uploaded, activity choice, model checkboxes |
| `12_app_dashboard_top.png` | Headline result: "Unusual sensor pattern", anomaly index 55 (limit 50), models used, what stands out |
| `13_app_dashboard_full.png` | Whole dashboard in one tall picture (good for a handout or appendix) |
| `15_app_risk_estimate.png` | Ulcer risk card (strip; fits under another picture) |
| `16_app_left_foot.png`, `17_app_right_foot.png` | Per-foot heat map, force by zone, temperature, humidity, steps |

**Say for 12:** The demo patient has neuropathy, deformity, PAD and a previous ulcer. The pattern model flags the session as unusual: the right 5th metatarsal force is more than 5 standard deviations above the training sessions. Both feet show high ulcer risk, and the right shoe's humidity stayed above 75 % (maceration alert).

### 9. Admin / data control room (optional): `18_admin_overview.png`, `19_admin_train.png`, `20_admin_data_guide.png`
**Say:** Real labelled sessions are added here. Training compares gradient boosting, random forest and logistic regression with patient-grouped cross-validation, and the best model becomes active immediately.

---

## Notes
- No AI-analysis screenshot is included. The OpenRouter keys have almost no credit left, so the AI card was not run. After adding credit, tick "AI analysis" on the upload screen, run the Unusual demo, and screenshot the indigo "AI analysis" card.
- Closing line for the talk: "SmartSole is a screening aid, not a diagnosis. Results must be read by a clinician together with a foot examination."
