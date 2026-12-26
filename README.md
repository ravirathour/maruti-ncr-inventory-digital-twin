# AI-Driven Regional Spare Parts & Inventory Distribution Digital Twin for Maruti Suzuki India

An MBA & AI/ML portfolio project modeling outbound automotive spare-parts distribution across **Delhi NCR** — from **Manesar Regional Hub** and **Gurugram Satellite Hub** to **5 NCR dealerships** (Delhi, Gurugram, Noida, Faridabad, Ghaziabad).

---

## Live vs. Simulated Data Transparency

> **Important Academic & Ethics Disclaimer:** This project does **not** access Maruti Suzuki India Ltd.'s private ERP, DMS, WMS, warehouse, or sales records.

| Layer | Source | Status |
|---|---|---|
| Weather (Temperature, Rain, Humidity, Wind) | **Open-Meteo API** (`api.open-meteo.com`) | **LIVE** (no key required, 15-min cache) |
| Road-Segment Traffic Flow | **TomTom Traffic Flow API** | **LIVE** when `TOMTOM_API_KEY` is provided; *never fabricated* when unconfigured |
| Dealership & Hub Inventory, 365-Day Demand, Costs, Weights, Lead Times | Deterministic Python generator seeded into SQLite | **SIMULATED** (clearly labelled in UI) |

---

## Architecture

```text
maruti_digital_twin/
├── app.py                      # Multi-tab Streamlit control tower dashboard
├── requirements.txt            # Python dependencies
├── .env.example                # Optional TOMTOM_API_KEY template
├── .gitignore                  # Protects .env, venv, __pycache__, SQLite DB
├── data/
│   ├── README.txt              # Data transparency notice
│   └── digital_twin.db         # Auto-created SQLite persistence layer
├── src/
│   ├── config.py               # Hubs, dealerships, GPS coords, 8 SKUs, scenarios, Haversine/road distance
│   ├── data_generator.py       # 365-day simulated demand & realistic initial stock profiles
│   ├── data_ingestion.py       # CSV/Excel live upload validation, templates & safe partial merges
│   ├── database.py             # SQLite schema, idempotent seeding, logging & history queries
│   ├── external_apis.py        # Open-Meteo batch weather & optional TomTom live traffic clients
│   ├── forecasting.py          # Chronological 80/20 ML pipeline (Random Forest, GBR, Ridge)
│   ├── inventory_math.py       # Safety Stock, ROP, EOQ, Days of Supply, Stockout Risk, Costs & KPIs
│   ├── optimizer.py            # SciPy HiGHS Linear Program hub-to-dealer transfer optimizer
│   └── ui_components.py        # Custom CSS, KPI cards, Plotly charts & Delhi NCR map
└── tests/
    └── test_pipeline.py        # Automated unit & end-to-end tests
```

---

## Key Capabilities & Methodology

### 1. ML Demand Forecasting (`src/forecasting.py`)
- Uses a **chronological 80/20 date split** (zero temporal leakage).
- Features: cyclical day-of-week & month encodings, weekend/festive indicators, rain & temperature, lagged demand (`lag_7`, `lag_14`), rolling means (`7d`, `28d`), dealership & SKU one-hot encodings.
- Benchmarks **Random Forest**, **Gradient Boosting**, and **Ridge Regression** on out-of-sample **MAE, RMSE, MAPE, and R²**, automatically promoting the lowest-RMSE champion model for 14-day scenario forecasting.

### 2. Inventory Policy & Risk Detection (`src/inventory_math.py`)
- **Safety Stock** (demand + lead-time uncertainty):
  $$SS = \left\lceil z \sqrt{L_{\text{eff}}\,\sigma_d^2 + \mu_d^2\,\sigma_L^2} \right\rceil$$
- **Reorder Point:** $ROP = \lceil \mu_{d,\text{fcst}} \cdot L_{\text{eff}} + SS \rceil$
- **Economic Order Quantity:** $EOQ = \left\lceil \sqrt{\frac{2 D_{\text{annual}} S}{H}} \right\rceil$
- **Stockout Risk Engine:** Classifies every SKU × Dealership into `CRITICAL`, `REORDER NOW`, `WATCH`, `HEALTHY`, or `OVERSTOCK` with a 0–100 risk score and projected stockout date.

### 3. Linear Programming Transfer Optimizer (`src/optimizer.py`)
- Solved per SKU via **`scipy.optimize.linprog(method="highs")`**:
  - Minimizes freight + hub handling + criticality-weighted shortage penalties.
  - Enforces exact hub capacity (including stress-test disruptions such as **Manesar Hub at 35%**) and dealership replenishment targets.
  - Benchmarks cost and fill rate against a **Naive Nearest-Hub Greedy Heuristic**.

### 4. Scenarios Included
- Normal Operations
- Pre-Festive (Navratri)
- Peak Festive (Diwali)
- Monsoon Disruption
- Manesar Hub Disruption
- Custom Scenario (interactive sliders for uplift, service level, transit delay, rain override, and hub capacity)

### 5. Live Data Upload & Inline Editor (`src/data_ingestion.py`)
- Download ready-to-edit CSV templates for **Inventory (Hubs + Dealerships)**, **SKU Costs & Lead Times**, and **Historical Demand**.
- Upload `.csv` or `.xlsx` files (supports partial row overrides!) or edit facts & figures directly inline via the interactive spreadsheet editor — updating KPIs, gauges, heatmaps, maps, ML models, and LP transfers immediately.
- Provenance badges dynamically show `SIMULATED`, `HYBRID`, or `USER_UPLOADED`.

### 6. SQLite Persistence (`data/digital_twin.db`)
Persists `nodes`, `skus`, `historical_demand` (14,600 rows), `inventory_snapshots`, `weather_logs`, `traffic_logs`, `simulation_runs`, `transfer_recommendations`, and `forecast_metrics`.

---

## Installation & Execution

> **Python Note:** Recommended Python **3.11–3.13** for prebuilt scientific wheels (`numpy`, `scipy`, `scikit-learn`, `pandas`).

```powershell
# 1. Navigate to the project folder
cd maruti_digital_twin

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows PowerShell
# source .venv/bin/activate    # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure TomTom live traffic API key
Copy-Item .env.example .env
# Edit .env and set TOMTOM_API_KEY=<your_key>

# 5. Launch the Streamlit Digital Twin dashboard
streamlit run app.py
```

---

## Running Automated Tests

```powershell
pip install -r requirements-dev.txt
pytest -v
```

---

## Free Cloud Deployment (Streamlit Community Cloud)

1. Push the contents of `maruti_digital_twin/` to a **GitHub** repository (ensure `.env`, `.venv/`, and `data/*.db` stay ignored via `.gitignore`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → select your repository, branch (`main`), and main file path (`app.py`).
4. *(Optional)* Under **Advanced settings → Secrets**, add:
   ```toml
   TOMTOM_API_KEY = "your_tomtom_api_key_here"
   ```
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt`, auto-initialize `data/digital_twin.db`, and serve a free public URL (`https://<app-name>.streamlit.app`).

---

## External API References
- Open-Meteo Forecast API: https://open-meteo.com/en/docs
- TomTom Traffic Flow API: https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/traffic-flow-service
- Maruti Suzuki Locations: https://www.marutisuzuki.com/corporate/reach-us/all-offices
