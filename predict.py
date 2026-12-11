"""Generate required validation and December prediction CSVs."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from features import add_features, NUMERIC, CATEGORICAL

def main():
    bundle=joblib.load(ROOT/"models"/"freight_rate_model.joblib")
    model=bundle["pipeline"]; route_frequency=bundle["route_frequency"]
    val=pd.read_csv(ROOT/"data"/"validation.csv")
    X=add_features(val,route_frequency)[NUMERIC+CATEGORICAL]
    rates=np.maximum(model.predict(X),1.0)
    out=pd.DataFrame({"load_id":val["load_id"],"predicted_rate":rates})
    out.to_csv(ROOT/"validation_predictions.csv",index=False)
    dec_path=ROOT/"data"/"december-chart-inputs.csv"
    dec=pd.read_csv(dec_path)
    # The December input intentionally has no coordinates or market signals.
    # Derive coordinates from known development locations; use medians for absent signals.
    train=pd.read_csv(ROOT/"data"/"train-test.csv")
    pickup_coords=train.groupby("pickup")[["pickup_lat","pickup_lon"]].median()
    delivery_coords=train.groupby("delivery")[["delivery_lat","delivery_lon"]].median()
    dec["pickup_lat"]=dec["pickup"].map(pickup_coords["pickup_lat"])
    dec["pickup_lon"]=dec["pickup"].map(pickup_coords["pickup_lon"])
    dec["delivery_lat"]=dec["delivery"].map(delivery_coords["delivery_lat"])
    dec["delivery_lon"]=dec["delivery"].map(delivery_coords["delivery_lon"])
    dec["market_index"]=train["market_index"].median()
    dec["quote_signal"]=train["quote_signal"].median()
    # Keep exact seven-column scorer schema and order.
    dec["predicted_rate"]=np.maximum(model.predict(add_features(dec,route_frequency)[NUMERIC+CATEGORICAL]),1.0)
    dec[["pickup","delivery","distance","equipment","weight","date","predicted_rate"]].to_csv(ROOT/"december_predictions.csv",index=False)
    print(f"Created {len(out):,} validation predictions and {len(dec):,} December predictions.")

if __name__=="__main__": main()
