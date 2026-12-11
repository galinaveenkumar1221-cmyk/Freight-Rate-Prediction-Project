"""Train and evaluate freight-rate models using a chronological holdout."""
from pathlib import Path
import json, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import add_features, NUMERIC, CATEGORICAL, TARGET, ID_COL

def build_pipeline(model):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False))])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", model)])

def main():
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA / "train-test.csv")
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=[TARGET, "date"]).sort_values("date").reset_index(drop=True)
    # Hold out the latest 20% of unique dates to mimic predicting future shipments.
    dates = np.sort(raw["date"].dropna().unique())
    cutoff = dates[int(len(dates) * 0.80)]
    train_raw = raw[raw["date"] < cutoff].copy()
    valid_raw = raw[raw["date"] >= cutoff].copy()
    route_counts = train_raw.assign(route=train_raw.pickup.astype(str) + "__TO__" + train_raw.delivery.astype(str))["route"].value_counts()
    X_train = add_features(train_raw, route_counts)[NUMERIC + CATEGORICAL]
    X_valid = add_features(valid_raw, route_counts)[NUMERIC + CATEGORICAL]
    y_train, y_valid = train_raw[TARGET].astype(float), valid_raw[TARGET].astype(float)
    candidates = {
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=180, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=42),
    }
    results=[]; best_name=None; best_pipe=None; best_mae=float("inf")
    for name, estimator in candidates.items():
        pipe=build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred=np.maximum(pipe.predict(X_valid), 1.0)
        mae=mean_absolute_error(y_valid,pred)
        rmse=float(np.sqrt(mean_squared_error(y_valid,pred)))
        r2=r2_score(y_valid,pred)
        results.append({"model":name,"mae":float(mae),"rmse":rmse,"r2":float(r2),"validation_rows":len(valid_raw),"validation_start":str(valid_raw.date.min().date()),"validation_end":str(valid_raw.date.max().date())})
        print(f"{name}: MAE={mae:,.2f} | RMSE={rmse:,.2f} | R2={r2:.4f}")
        if mae < best_mae: best_mae, best_name, best_pipe = mae, name, pipe
    (REPORT_DIR/"validation_metrics.json").write_text(json.dumps({"split":"chronological; latest 20% of unique dates held out","cutoff_date":str(pd.Timestamp(cutoff).date()),"results":results,"selected_model":best_name},indent=2))
    print(f"Selected model: {best_name}")
    # Refit selected estimator on all labeled development rows for final predictions.
    full_route_counts = (raw.assign(route=raw.pickup.astype(str)+"__TO__"+raw.delivery.astype(str))["route"].value_counts())
    X_full=add_features(raw,full_route_counts)[NUMERIC+CATEGORICAL]
    final_pipe=build_pipeline(candidates[best_name])
    final_pipe.fit(X_full,raw[TARGET].astype(float))
    joblib.dump({"pipeline":final_pipe,"route_frequency":full_route_counts,"model_name":best_name},MODEL_DIR/"freight_rate_model.joblib")
    print(f"Saved model to {MODEL_DIR/'freight_rate_model.joblib'}")

if __name__ == "__main__": main()
