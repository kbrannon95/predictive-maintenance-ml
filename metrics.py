"""Evaluation metrics for RUL prediction."""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R-squared (coefficient of determination)."""
    return float(r2_score(y_true, y_pred))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA's asymmetric scoring function for RUL prediction.
    
    Penalizes late predictions (predicting more RUL than actual) more heavily
    than early predictions, reflecting real-world cost: missing a failure is
    worse than doing unnecessary early maintenance.
    
    s = sum(
        exp(-d/13) - 1  if d < 0  (late prediction, higher penalty)
        exp(d/10) - 1   if d >= 0 (early prediction, lower penalty)
    )
    where d = y_pred - y_true
    """
    d = y_pred - y_true
    score = 0.0
    for di in d:
        if di < 0:
            score += np.exp(-di / 13.0) - 1
        else:
            score += np.exp(di / 10.0) - 1
    return float(score)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> dict:
    """Compute all evaluation metrics for a model.
    
    Returns:
        Dictionary with model name and all metrics.
    """
    return {
        "model": model_name,
        "rmse": round(rmse(y_true, y_pred), 2),
        "mae": round(mae(y_true, y_pred), 2),
        "r2": round(r2(y_true, y_pred), 4),
        "nasa_score": round(nasa_score(y_true, y_pred), 2),
    }


def compare_models(results: list[dict]) -> list[dict]:
    """Sort model results by RMSE (lower is better)."""
    return sorted(results, key=lambda x: x["rmse"])


def prediction_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Detailed analysis of predictions.
    
    Returns breakdown of early vs late predictions, error distribution stats.
    """
    errors = y_pred - y_true
    abs_errors = np.abs(errors)

    return {
        "mean_error": float(np.mean(errors)),
        "std_error": float(np.std(errors)),
        "median_abs_error": float(np.median(abs_errors)),
        "pct_within_10": float(np.mean(abs_errors <= 10) * 100),
        "pct_within_20": float(np.mean(abs_errors <= 20) * 100),
        "pct_early": float(np.mean(errors < 0) * 100),
        "pct_late": float(np.mean(errors > 0) * 100),
        "pct_exact": float(np.mean(errors == 0) * 100),
        "max_early_error": float(np.min(errors)),
        "max_late_error": float(np.max(errors)),
    }
