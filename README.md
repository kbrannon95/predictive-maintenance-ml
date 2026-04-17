# ⚙️ predictive-maintenance-ml

End-to-end machine learning pipeline for predicting Remaining Useful Life (RUL) of turbofan jet engines using NASA's C-MAPSS dataset. Compares classical ML approaches (Random Forest, XGBoost) against an LSTM deep learning model, with an interactive Streamlit dashboard for exploration and prediction.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Problem Statement

Predictive maintenance is critical in manufacturing and aerospace — knowing when equipment will fail allows teams to schedule maintenance proactively, reducing unplanned downtime and costs. This project predicts the **Remaining Useful Life (RUL)** of turbofan engines: given current sensor readings and operational history, how many cycles remain before failure?

## Dataset

**NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)**
- 100 engines run to failure under varying operational conditions
- 21 sensor channels recorded per engine per cycle
- 3 operational settings per cycle
- Training set includes full run-to-failure trajectories
- Test set includes partial trajectories with ground truth RUL

## Pipeline Architecture

```
Raw Data → Ingestion → EDA → Feature Engineering → Model Training → Evaluation → Dashboard
                                     │
                          ┌──────────┼──────────┐
                          │          │          │
                    Random Forest  XGBoost    LSTM
                          │          │          │
                          └──────────┼──────────┘
                                     │
                              Model Comparison
                                     │
                            Streamlit Dashboard
```

## Models

| Model | Approach | Why |
|-------|----------|-----|
| **Random Forest** | Baseline ensemble | Robust, interpretable, handles sensor noise well |
| **XGBoost** | Gradient boosting | Strong tabular performance, feature importance |
| **LSTM** | Sequence model | Captures temporal degradation patterns across cycles |

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/predictive-maintenance-ml.git
cd predictive-maintenance-ml
pip install -r requirements.txt
```

### Download Data

```bash
python src/pm_pipeline/data/download.py
```

### Run Full Pipeline

```bash
python run_pipeline.py
```

This will:
1. Download and ingest the C-MAPSS dataset
2. Engineer features (rolling statistics, sensor trends, cycle normalization)
3. Train all three models
4. Evaluate and compare performance
5. Save trained models to `models/`

### Launch Dashboard

```bash
streamlit run app.py
```

## Project Structure

```
predictive-maintenance-ml/
├── app.py                          # Streamlit dashboard
├── run_pipeline.py                 # End-to-end pipeline script
├── requirements.txt
├── README.md
├── data/                           # Raw and processed data
├── models/                         # Saved trained models
├── notebooks/
│   └── 01_eda.py                   # Exploratory data analysis
├── src/
│   └── pm_pipeline/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py         # Data download utility
│       │   └── loader.py           # Data ingestion and parsing
│       ├── features/
│       │   ├── __init__.py
│       │   └── engineer.py         # Feature engineering
│       ├── models/
│       │   ├── __init__.py
│       │   ├── random_forest.py
│       │   ├── xgboost_model.py
│       │   └── lstm_model.py
│       └── evaluation/
│           ├── __init__.py
│           └── metrics.py          # Evaluation metrics and comparison
└── tests/
    ├── __init__.py
    └── test_pipeline.py
```

## Feature Engineering

Key engineered features:
- **Rolling statistics**: Mean, std, min, max over sliding windows (5, 10, 20 cycles)
- **Sensor degradation trends**: Linear slope of each sensor over recent history
- **Cycle normalization**: Percentage of expected lifecycle consumed
- **Operational regime clustering**: K-means on operational settings
- **Sensor cross-correlations**: Interaction features between related sensors

## Evaluation Metrics

- **RMSE**: Root Mean Squared Error on RUL predictions
- **Score Function**: NASA's asymmetric scoring function (penalizes late predictions more than early)
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

## Results

Results are generated when you run the pipeline and displayed in the Streamlit dashboard. Model comparison, feature importance, and per-engine predictions are all interactive.

## License

MIT
