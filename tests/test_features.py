import numpy as np
import pandas as pd

from deepcsat.config import CAT_COLS, NUM_COLS, TEXT_COL
from deepcsat.features import clean_raw, clean_text, engineer_features, to_model_inputs


def _row(**kw):
    base = {"Unique id": "a", "channel_name": "Inbound", "category": "Returns", "Sub-category": "Refund",
            "Customer Remarks": "Didn't get refund!! ??", "Issue_reported at": "01/08/2023 10:00",
            "issue_responded": "01/08/2023 10:30", "Survey_response_Date": "01-Aug-23", "CSAT Score": 1}
    base.update(kw)
    return pd.DataFrame([base])


def test_clean_text_keeps_negation():
    assert clean_text("Didn't resolve, NOT happy!! 123 http://x.com") == "did not resolve not happy"
    assert clean_text(None) == ""


def test_response_time_and_flags():
    f = engineer_features(clean_raw(_row()))
    assert np.isclose(f.loc[0, "response_time_log"], np.log1p(30))
    assert f.loc[0, "response_bucket"] == "5-30m"
    assert f.loc[0, "has_remark"] == 1 and f.loc[0, "has_item_price"] == 0
    assert f.loc[0, "product_category"] == "Unknown"


def test_negative_response_time_is_flagged():
    f = engineer_features(clean_raw(_row(issue_responded="01/08/2023 09:00")))
    assert f.loc[0, "response_time_invalid"] == 1 and f.loc[0, "response_time_log"] == 0
    assert f.loc[0, "response_bucket"] == "invalid"


def test_partial_record_has_no_nans():
    f = engineer_features(pd.DataFrame([{"issue_reported_at": "01/08/2023 10:00", "issue_responded": "01/08/2023 10:05"}]))
    assert not f.isna().any().any()
    x = to_model_inputs(f)
    assert set(x) == set(CAT_COLS) | {"numeric", TEXT_COL}
    assert x["numeric"].shape == (1, len(NUM_COLS)) and x["numeric"].dtype == np.float32
