"""Shared feature preparation for freight-rate regression."""
import numpy as np
import pandas as pd

TARGET = "posted_rate"
ID_COL = "load_id"
CATEGORICAL = ["pickup", "delivery", "equipment"]
NUMERIC = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "market_index", "quote_signal",
    "month", "day", "dayofweek", "dayofyear", "is_weekend",
    "weight_per_mile", "log_distance", "log_weight",
    "lat_delta", "lon_delta", "route_frequency"
]

def add_features(frame: pd.DataFrame, route_frequency=None) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["pickup", "delivery", "equipment"]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    df["route"] = df["pickup"] + "__TO__" + df["delivery"]
    df["month"] = df["date"].dt.month.fillna(0)
    df["day"] = df["date"].dt.day.fillna(0)
    df["dayofweek"] = df["date"].dt.dayofweek.fillna(0)
    df["dayofyear"] = df["date"].dt.dayofyear.fillna(0)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    distance = pd.to_numeric(df["distance"], errors="coerce").clip(lower=1)
    weight = pd.to_numeric(df["weight"], errors="coerce").clip(lower=0)
    df["weight_per_mile"] = weight / distance
    df["log_distance"] = np.log1p(distance)
    df["log_weight"] = np.log1p(weight)
    df["lat_delta"] = pd.to_numeric(df["delivery_lat"], errors="coerce") - pd.to_numeric(df["pickup_lat"], errors="coerce")
    df["lon_delta"] = pd.to_numeric(df["delivery_lon"], errors="coerce") - pd.to_numeric(df["pickup_lon"], errors="coerce")
    if route_frequency is None:
        route_frequency = df["route"].value_counts()
    df["route_frequency"] = df["route"].map(route_frequency).fillna(0)
    for col in NUMERIC:
        if col not in df:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
