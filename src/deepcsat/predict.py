"""Inference wrapper used by the API, the Streamlit app and the CLI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODEL_DIR, RENAME
from .features import clean_raw, engineer_features, to_model_inputs
from .model import make_dataset, subset_inputs

DISSAT_THRESHOLD_DEFAULT = 0.35


class CSATPredictor:
    def __init__(self, model_dir: Path | str = MODEL_DIR):
        import keras  # imported lazily so `import deepcsat` stays light

        model_dir = Path(model_dir)
        self.model = keras.models.load_model(model_dir / "deepcsat_model.keras")
        meta_path = model_dir / "model_meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.threshold = self.meta.get("dissat_threshold", DISSAT_THRESHOLD_DEFAULT)

    @staticmethod
    def _prepare(records: pd.DataFrame) -> pd.DataFrame:
        # accept either the raw export headers or snake_case names
        df = records.rename(columns=RENAME)
        df = clean_raw(df)
        return engineer_features(df)

    def predict_proba(self, records: pd.DataFrame) -> np.ndarray:
        feats = self._prepare(records)
        x = subset_inputs(to_model_inputs(feats), self.model)
        return self.model.predict(make_dataset(x, batch_size=1024), verbose=0)

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        proba = self.predict_proba(records)
        dissat = proba[:, :2].sum(1)
        out = pd.DataFrame(proba, columns=[f"p_csat_{k}" for k in range(1, 6)])
        out.insert(0, "predicted_csat", proba.argmax(1) + 1)
        out.insert(1, "expected_csat", (proba * np.arange(1, 6)).sum(1).round(3))
        out.insert(2, "dissatisfaction_risk", dissat.round(4))
        out.insert(3, "at_risk", dissat >= self.threshold)
        return out
