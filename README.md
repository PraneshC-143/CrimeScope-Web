# 📊 CrimeScope — Crime Intelligence Dashboard (India IPC Crimes)

Interactive dashboard for exploring district-wise IPC crime data across India,
with KPI cards, geographic analysis, trend/deep-dive views, and ML ensemble
forecasts.

**▶ Live demo:** https://crimescope-web.onrender.com/  
*(free tier — first load may take ~30s to wake up; actual data 2017–2022, forecast layer to 2025)*

## 🎯 Business question
Where is crime concentrated, how is it trending, and what is it likely to do
next — by state, district, year, and crime category?

## 📊 Data coverage (verified from the dataset in this repo)
- **Years:** 2017–2022 (6 years)
- **Records:** 5,322 district-level entries
- **States/UTs:** 36 · **Districts:** 749 · **IPC categories:** 117
- **File:** `districtwise-ipc-crimes.xlsx`

## 🔍 Key findings
| Year | IPC crimes recorded |
|---|---:|
| 2017 | 3,062,579 |
| 2018 | 3,132,965 |
| 2019 | 3,225,704 |
| 2020 | **4,254,356 (peak)** |
| 2021 | 3,663,360 |
| 2022 | 3,552,440 |

- Recorded crimes peaked in **2020 (4.25M)** and eased after, but 2022 was
  still **+16% vs 2017**.
- Highest totals 2017–2022: **Uttar Pradesh (2.12M), Maharashtra (2.11M),
  Tamil Nadu (1.94M), Madhya Pradesh (1.65M), Delhi (1.62M)**.
- Largest categories include other IPC crimes, other thefts, voluntarily
  causing simple hurt, and motor-vehicle theft.

> Totals are the sum of the 117 IPC category columns, matching how the
> dashboard computes `total_crimes`.

## ✨ Features
- **Dashboard:** filters (state/district/year/crime type), KPI cards with YoY
  change, rankings, distribution, CSV export
- **Geographic analysis:** state choropleth-style views, treemap/sunburst,
  state × crime-type heatmaps, top districts
- **Trends:** time series, YoY growth/CAGR, moving averages, peak/low notes
- **Deep dive:** crime-type, state and district comparisons, correlation
- **Predictions:** ensemble of Linear Regression, Random Forest and Gradient
  Boosting with MAE/RMSE/R², forecasts with confidence intervals

## 🛠️ Tech stack (actual)
- **Backend:** Python, Flask + Flask-CORS, pandas, NumPy, scikit-learn, openpyxl
- **Frontend:** HTML/CSS/JavaScript (`CrimeScope-Web/`, API client in `js/api_client.js`)
- **Deploy:** `render.yaml` (gunicorn) included

## 🚀 Run it
```bash
git clone https://github.com/PraneshC-143/CrimeScope-Web.git
cd CrimeScope-Web
pip install -r requirements.txt
python backend/app.py
```
Then open http://127.0.0.1:5000/ (the backend serves the frontend too).
On Windows you can also use `start_dashboard.bat`.

## 🗂️ Project structure
```
CrimeScope-Web/
├── backend/app.py                  # Flask API + ML ensemble + data loading
├── CrimeScope-Web/                 # Web frontend (index.html, js/api_client.js)
├── data/cache/                     # Cached normalized/projection datasets
├── scripts/integrate_official_2023.py
├── districtwise-ipc-crimes.xlsx     # Dataset (2017–2022)
├── requirements.txt
├── render.yaml                     # Render deployment
└── start_dashboard.bat
```

## 👤 Author
Pranesh C — Data & Business Analyst · https://github.com/PraneshC-143
