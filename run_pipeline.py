"""End-to-end pipeline: download → ingest → engineer → train → evaluate."""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from pm_pipeline.data.download import download_cmapss
from pm_pipeline.data.loader import load_train_data, load_test_data, clip_rul, get_dataset_summary, INFORMATIVE_SENSORS
from pm_pipeline.features.engineer import engineer_features, get_feature_columns, prepare_train_test
from pm_pipeline.models.random_forest import RFModel
from pm_pipeline.models.xgboost_model import XGBModel
from pm_pipeline.models.lstm_model import LSTMModel
from pm_pipeline.evaluation.metrics import evaluate_model, compare_models, prediction_analysis


def main():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)

    dataset = "FD001"
    max_rul = 125

    # ── Step 1: Download data ──
    print("\n" + "=" * 60)
    print("STEP 1: Data Download")
    print("=" * 60)
    download_cmapss(data_dir)

    # ── Step 2: Load and explore data ──
    print("\n" + "=" * 60)
    print("STEP 2: Data Ingestion")
    print("=" * 60)
    train_df = load_train_data(data_dir, dataset)
    test_df, test_rul = load_test_data(data_dir, dataset)

    summary = get_dataset_summary(train_df)
    print(f"  Engines: {summary['n_engines']}")
    print(f"  Total records: {summary['total_records']}")
    print(f"  Avg lifetime: {summary['avg_lifetime']:.0f} cycles")
    print(f"  Lifetime range: {summary['min_lifetime']}-{summary['max_lifetime']} cycles")

    # Clip RUL
    train_df = clip_rul(train_df, max_rul)

    # ── Step 3: Feature engineering ──
    print("\n" + "=" * 60)
    print("STEP 3: Feature Engineering")
    print("=" * 60)
    train_feat = engineer_features(train_df)
    test_feat = engineer_features(test_df)

    feature_cols = get_feature_columns(train_feat)
    print(f"  Total features: {len(feature_cols)}")
    print(f"  Training samples: {len(train_feat)}")

    # Prepare train/test arrays
    X_train, y_train, X_test, y_test, feature_names = prepare_train_test(
        train_feat, test_feat, test_rul
    )
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape: {X_test.shape}")

    # ── Step 4: Train models ──
    print("\n" + "=" * 60)
    print("STEP 4: Model Training")
    print("=" * 60)

    results = []

    # Random Forest
    print("\n  [1/3] Training Random Forest...")
    rf = RFModel(n_estimators=200, max_depth=15)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_metrics = evaluate_model(y_test, rf_pred, "Random Forest")
    results.append(rf_metrics)
    rf.save(os.path.join(model_dir, "random_forest.joblib"))
    print(f"    RMSE: {rf_metrics['rmse']} | MAE: {rf_metrics['mae']} | R²: {rf_metrics['r2']}")

    # XGBoost
    print("\n  [2/3] Training XGBoost...")
    xgb = XGBModel(n_estimators=300, max_depth=6, learning_rate=0.05)
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_metrics = evaluate_model(y_test, xgb_pred, "XGBoost")
    results.append(xgb_metrics)
    xgb.save(os.path.join(model_dir, "xgboost.joblib"))
    print(f"    RMSE: {xgb_metrics['rmse']} | MAE: {xgb_metrics['mae']} | R²: {xgb_metrics['r2']}")

    # LSTM
    print("\n  [3/3] Training LSTM...")
    engine_ids_train = train_feat["engine_id"].values
    engine_ids_test = test_feat["engine_id"].values

    lstm = LSTMModel(seq_length=30, hidden_dim=64, n_layers=2, epochs=50, patience=10)
    lstm.fit(X_train, y_train, engine_ids_train)
    lstm_pred = lstm.predict(X_test, engine_ids_test)
    lstm_metrics = evaluate_model(y_test, lstm_pred, "LSTM")
    results.append(lstm_metrics)
    lstm.save(os.path.join(model_dir, "lstm.pth"))
    print(f"    RMSE: {lstm_metrics['rmse']} | MAE: {lstm_metrics['mae']} | R²: {lstm_metrics['r2']}")

    # ── Step 5: Compare models ──
    print("\n" + "=" * 60)
    print("STEP 5: Model Comparison")
    print("=" * 60)
    ranked = compare_models(results)

    print(f"\n  {'Model':<18} {'RMSE':<10} {'MAE':<10} {'R²':<10} {'NASA Score':<12}")
    print(f"  {'-' * 58}")
    for r in ranked:
        print(f"  {r['model']:<18} {r['rmse']:<10} {r['mae']:<10} {r['r2']:<10} {r['nasa_score']:<12}")

    # Save results
    output = {
        "dataset": dataset,
        "max_rul": max_rul,
        "n_features": len(feature_names),
        "results": ranked,
        "feature_importance_rf": dict(list(rf.feature_importance(feature_names).items())[:20]),
        "feature_importance_xgb": dict(list(xgb.feature_importance(feature_names).items())[:20]),
        "predictions": {
            "y_true": y_test.tolist(),
            "rf_pred": rf_pred.tolist(),
            "xgb_pred": xgb_pred.tolist(),
            "lstm_pred": lstm_pred.tolist(),
        },
    }

    results_path = os.path.join(model_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {results_path}")

    print("\n" + "=" * 60)
    print("Pipeline complete! Run 'streamlit run app.py' to explore results.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
