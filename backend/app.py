# ============================================================
#  Rossmann Store Sales — Flask Prediction API
#  Run:  python app.py
#  Endpoint: POST /predict  |  GET /health  |  GET /feature-info
# ============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import os
import traceback

app = Flask(__name__)
CORS(app)   # allow requests from the frontend

# -----------------------------------------------------------
# Load saved artefacts
# -----------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        artefacts = pickle.load(f)

    pipeline     = artefacts["pipeline"]
    preprocessor = artefacts["preprocessor"]
    num_cols     = artefacts["num_cols"]
    cat_cols     = artefacts["cat_cols"]
    print("[OK]  Model loaded successfully from", MODEL_PATH)
except FileNotFoundError:
    print("[WARN] xgb_model.pkl not found — /predict will return a dummy value.")
    pipeline = preprocessor = num_cols = cat_cols = None


# -----------------------------------------------------------
# Helper: Promo2 active flag
# -----------------------------------------------------------
MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

def _is_promo2_active(promo2: int, promo_interval: str, month: int) -> int:
    if promo2 == 0 or not promo_interval or promo_interval.lower() == "none":
        return 0
    active_months = [MONTH_MAP.get(m.strip(), 0) for m in promo_interval.split(",")]
    return 1 if month in active_months else 0


# -----------------------------------------------------------
# Helper: build feature row from raw request body
# -----------------------------------------------------------
def build_feature_row(data: dict) -> pd.DataFrame:
    # --- Date-derived features ---
    date           = pd.Timestamp(data["date"])
    year           = date.year
    month          = date.month
    week_of_year   = int(date.isocalendar()[1])
    day_of_week    = date.dayofweek + 1          # 1 = Mon … 7 = Sun
    is_weekend     = int(day_of_week >= 6)
    is_month_start = int(date.is_month_start)
    is_month_end   = int(date.is_month_end)

    # --- Competition features ---
    comp_distance    = float(data.get("competition_distance", 0) or 0)
    comp_since_year  = float(data.get("competition_open_since_year", year) or year)
    comp_since_month = float(data.get("competition_open_since_month", month) or month)
    log_comp_dist    = np.log1p(comp_distance)
    competition_age  = max(
        0, (year - comp_since_year) * 12 + (month - comp_since_month)
    )

    # --- Promo2 features ---
    promo2           = int(data.get("promo2", 0) or 0)
    promo2_since_year= float(data.get("promo2_since_year", year) or year)
    promo2_since_week= float(data.get("promo2_since_week", week_of_year) or week_of_year)
    promo_interval   = str(data.get("promo_interval", "None") or "None")
    promo2_active    = _is_promo2_active(promo2, promo_interval, month)
    promo2_duration  = max(
        0,
        (year - promo2_since_year) * 52 + (week_of_year - promo2_since_week)
    ) if promo2 == 1 else 0

    row = {
        # numeric
        "DayOfWeek"      : day_of_week,
        "Promo"          : int(data.get("promo", 0) or 0),
        "SchoolHoliday"  : int(data.get("school_holiday", 0) or 0),
        "Customers"      : float(data.get("customers", 500) or 500),
        "Promo2"         : promo2,
        "Year"           : year,
        "Month"          : month,
        "WeekOfYear"     : week_of_year,
        "IsWeekend"      : is_weekend,
        "IsMonthStart"   : is_month_start,
        "IsMonthEnd"     : is_month_end,
        "CompetitionAge" : competition_age,
        "Promo2Active"   : promo2_active,
        "Promo2Duration" : promo2_duration,
        "LogCompDist"    : log_comp_dist,
        # categorical
        "StoreType"      : str(data.get("store_type", "a")),
        "Assortment"     : str(data.get("assortment", "a")),
        "StateHoliday"   : str(data.get("state_holiday", "0")),
    }
    return pd.DataFrame([row])


# -----------------------------------------------------------
# Routes
# -----------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": pipeline is not None})


@app.route("/feature-info", methods=["GET"])
def feature_info():
    """Returns metadata about the expected input fields."""
    return jsonify({
        "store_types"     : ["a", "b", "c", "d"],
        "assortments"     : ["a", "b", "c"],
        "state_holidays"  : ["0", "a", "b", "c"],
        "promo_intervals" : [
            "None",
            "Jan,Apr,Jul,Oct",
            "Feb,May,Aug,Nov",
            "Mar,Jun,Sep,Dec",
        ],
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # --- Validate required fields ---
        if "date" not in data:
            return jsonify({"error": "Missing required field: date"}), 400

        X = build_feature_row(data)

        if pipeline is None:
            # Model not loaded — return plausible dummy for UI testing
            dummy_sales = np.random.uniform(4000, 12000)
            return jsonify({
                "predicted_sales" : round(float(dummy_sales), 2),
                "log_sales"       : round(float(np.log1p(dummy_sales)), 4),
                "warning"         : "Model file not found; returning dummy prediction.",
                "features_used"   : X.to_dict(orient="records")[0],
            })

        # Ensure column order matches training
        all_cols = num_cols + cat_cols
        X = X[all_cols]

        X_transformed = preprocessor.transform(X)
        log_pred       = pipeline.named_steps["model"].predict(X_transformed)[0]
        sales_pred     = np.expm1(log_pred)

        return jsonify({
            "predicted_sales" : round(float(sales_pred), 2),
            "log_sales"       : round(float(log_pred), 4),
            "features_used"   : X.to_dict(orient="records")[0],
        })

    except KeyError as e:
        return jsonify({"error": f"Missing feature: {e}"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    """Accept a JSON array of records and return a prediction for each."""
    try:
        records = request.get_json(force=True)
        if not isinstance(records, list):
            return jsonify({"error": "Body must be a JSON array of records"}), 400

        results = []
        for i, record in enumerate(records):
            X = build_feature_row(record)
            all_cols = num_cols + cat_cols
            X = X[all_cols]
            X_t = preprocessor.transform(X)
            log_pred   = pipeline.named_steps["model"].predict(X_t)[0]
            sales_pred = np.expm1(log_pred)
            results.append({
                "index"           : i,
                "predicted_sales" : round(float(sales_pred), 2),
                "log_sales"       : round(float(log_pred), 4),
            })

        return jsonify({"predictions": results, "count": len(results)})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# -----------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)