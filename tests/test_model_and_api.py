from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepcsat.config import MODEL_DIR, NUM_COLS, TEXT_COL
from deepcsat.features import engineer_features, to_model_inputs
from deepcsat.model import build_model, build_text_vocab, build_vocabs, predict_proba

TICKET = {"channel_name": "Email", "category": "Order Related", "sub_category": "Delayed",
          "customer_remarks": "worst service, order not delivered", "issue_reported_at": "15/08/2023 09:00",
          "issue_responded": "16/08/2023 15:30", "product_category": "Mobile", "item_price": 24999}


def test_tiny_model_roundtrip(tmp_path):
    import keras
    f = engineer_features(pd.DataFrame([TICKET] * 8))
    m = build_model(build_vocabs(f, 1), f[NUM_COLS].mean().values, f[NUM_COLS].var().values + 1,
                    text_vocab=build_text_vocab(f[TEXT_COL], min_count=1), hidden_units=(8,))
    x = to_model_inputs(f)
    p = predict_proba(m, x)
    assert p.shape == (8, 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    m.save(tmp_path / "m.keras")
    assert np.allclose(predict_proba(keras.models.load_model(tmp_path / "m.keras"), x), p, atol=1e-6)


needs_model = pytest.mark.skipif(not (MODEL_DIR / "deepcsat_model.keras").exists(), reason="trained model not present")


@needs_model
def test_api_predict_and_batch():
    from fastapi.testclient import TestClient
    from app.api import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json=TICKET).json()
    assert 1 <= r["predicted_csat"] <= 5 and 0 <= r["dissatisfaction_risk"] <= 1
    happy = dict(TICKET, customer_remarks="very good service thank you", issue_responded="15/08/2023 09:02",
                 channel_name="Inbound", category="Returns", product_category=None, item_price=None)
    rb = c.post("/predict/batch", json=[TICKET, happy]).json()
    assert len(rb) == 2 and rb[0]["dissatisfaction_risk"] > rb[1]["dissatisfaction_risk"]
    assert c.post("/predict", json={"channel_name": "x"}).status_code == 422


@needs_model
def test_predictor_accepts_raw_export_columns():
    from deepcsat.predict import CSATPredictor
    raw = pd.read_csv(Path(__file__).resolve().parents[1] / "data/raw/eCommerce_Customer_support_data.csv", nrows=50)
    out = CSATPredictor().predict(raw)
    assert len(out) == 50 and out["predicted_csat"].between(1, 5).all()
