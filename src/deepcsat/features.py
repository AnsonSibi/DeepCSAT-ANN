"""Cleaning + feature engineering for the Shopzilla CSAT data.

Everything here is a pure pandas function so the exact same code runs in the
notebook, the training script, the FastAPI service and the Streamlit app.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import CAT_COLS, NUM_COLS, RENAME, TEXT_COL

TS_FMT = "%d/%m/%Y %H:%M"
SURVEY_FMT = "%d-%b-%y"
MISSING = "Unknown"
_DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_RESP_BINS = [-np.inf, 5, 30, 60, 240, 1440, np.inf]
_RESP_LABELS = ["<=5m", "5-30m", "30-60m", "1-4h", "4-24h", ">1d"]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, drop exact duplicates and trim string columns."""
    out = df.rename(columns=RENAME).copy()
    out = out.drop_duplicates()
    if "unique_id" in out:
        out = out.drop_duplicates(subset="unique_id")
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return out


CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "'re": " are", "'m": " am",
    "'ll": " will", "'ve": " have", "'d": " would", "plz": "please", "pls": "please",
}


def expand_contractions(text: str) -> str:
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    return text


def clean_text(text) -> str:
    """Lower-case, expand contractions, strip urls / digits / punctuation, collapse spaces.

    Stop-words are deliberately kept: 'not', 'no', 'never' flip the sentiment
    of short remarks like 'not resolved'.
    """
    if not isinstance(text, str):
        return ""
    t = expand_contractions(text.lower().replace("’", "'"))
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _parse(series: pd.Series, fmt: str) -> pd.Series:
    return pd.to_datetime(series, format=fmt, errors="coerce")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned rows (snake_case columns) into model-ready features.

    Missing raw columns are tolerated so the API can score partial records.
    """
    df = df.copy()
    for col in RENAME.values():
        if col not in df:
            df[col] = np.nan

    reported = _parse(df["issue_reported_at"], TS_FMT)
    responded = _parse(df["issue_responded"], TS_FMT)
    ordered = _parse(df["order_date_time"], TS_FMT)
    survey = _parse(df["survey_response_date"], SURVEY_FMT)

    feats = pd.DataFrame(index=df.index)

    # --- time features -------------------------------------------------------
    resp_min = (responded - reported).dt.total_seconds() / 60
    invalid = resp_min.isna() | (resp_min < 0)          # negative = clock / entry error
    resp_min = resp_min.where(~invalid, 0).clip(upper=3 * 1440)
    feats["response_time_log"] = np.log1p(resp_min)
    feats["response_time_invalid"] = invalid.astype(float)
    feats["response_bucket"] = pd.cut(resp_min, _RESP_BINS, labels=_RESP_LABELS).astype(str)
    feats.loc[invalid, "response_bucket"] = "invalid"

    hour = reported.dt.hour.fillna(12)
    feats["report_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feats["report_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    dow = reported.dt.dayofweek
    feats["report_dow"] = dow.map(dict(enumerate(_DOW))).fillna(MISSING)
    feats["is_weekend"] = (dow >= 5).astype(float)

    o2r = (reported - ordered).dt.total_seconds() / 86400
    valid_order = o2r.notna() & (o2r >= 0)               # orders dated after the report are bad data
    feats["order_to_report_days_log"] = np.log1p(o2r.where(valid_order, 0).clip(upper=365))
    feats["has_order_date"] = valid_order.astype(float)

    lag = (survey - reported.dt.normalize()).dt.days
    feats["survey_lag_days"] = lag.where(lag >= 0, 0).fillna(0).clip(upper=7)

    # --- order / product -----------------------------------------------------
    price = pd.to_numeric(df["item_price"], errors="coerce")
    feats["item_price_log"] = np.log1p(price.fillna(0).clip(lower=0))
    feats["has_item_price"] = price.notna().astype(float)
    feats["has_order_id"] = df["order_id"].notna().astype(float)

    # --- customer remarks ----------------------------------------------------
    raw = df["customer_remarks"].where(df["customer_remarks"].notna(), "")
    raw = raw.astype(str)
    feats[TEXT_COL] = raw.map(clean_text)
    feats["has_remark"] = (feats[TEXT_COL].str.len() > 0).astype(float)
    feats["remark_char_len_log"] = np.log1p(feats[TEXT_COL].str.len())
    feats["remark_word_count_log"] = np.log1p(feats[TEXT_COL].str.split().str.len().fillna(0))
    # '??' sequences are emojis lost in export - a proxy for emotional tone
    feats["remark_qmark_count"] = raw.str.count(r"\?").clip(upper=10) / 10

    # --- categoricals --------------------------------------------------------
    for col in ["channel_name", "category", "sub_category", "product_category", "manager",
                "tenure_bucket", "agent_shift", "supervisor", "agent_name", "customer_city"]:
        feats[col] = df[col].fillna(MISSING).astype(str).str.strip()

    for col in NUM_COLS:
        feats[col] = feats[col].astype("float32")
    return feats[CAT_COLS + NUM_COLS + [TEXT_COL]]


def to_model_inputs(feats: pd.DataFrame) -> dict:
    """Dict of numpy arrays keyed by Keras input name."""
    inputs = {col: feats[col].astype(str).to_numpy().reshape(-1, 1) for col in CAT_COLS}
    inputs["numeric"] = feats[NUM_COLS].to_numpy(dtype="float32")
    inputs[TEXT_COL] = feats[TEXT_COL].astype(str).to_numpy().reshape(-1, 1)
    return inputs


def load_dataset(path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Read csv -> (clean frame, features, labels 0..4)."""
    raw = pd.read_csv(path)
    clean = clean_raw(raw)
    clean = clean[clean["csat_score"].between(1, 5)]
    feats = engineer_features(clean)
    y = clean["csat_score"].astype(int).to_numpy() - 1
    return clean, feats, y
