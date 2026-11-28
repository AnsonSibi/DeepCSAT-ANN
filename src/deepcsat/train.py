"""Re-train the final DeepCSAT model from the command line.

    python -m deepcsat.train            (from src/, or `make train`)

Uses the tuned hyper-parameters stored in models/model_meta.json when present.
"""
from __future__ import annotations

import argparse
import json
import time

import keras
import numpy as np
from sklearn.model_selection import train_test_split

from .config import CLASSES, DATA_RAW, MODEL_DIR, NUM_COLS, SEED, TEXT_COL
from .features import load_dataset, to_model_inputs
from .metrics import evaluate_probs
from .model import (build_model, build_text_vocab, build_vocabs, callbacks, class_weights,
                    make_dataset, predict_proba, sample_weights)

ARCHS = {"256-128-64": (256, 128, 64), "512-256-128": (512, 256, 128), "256-128": (256, 128), "128-64": (128, 64)}
DEFAULT_HP = {"arch": "256-128-64", "dropout": 0.3, "l2": 1e-5, "learning_rate": 1e-3,
              "emb_scale": 1.0, "text_embed_dim": 32, "text_seq_len": 30}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_RAW))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default=str(MODEL_DIR))
    args = ap.parse_args(argv)

    keras.utils.set_random_seed(SEED)
    meta_path = MODEL_DIR / "model_meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    hp = {**DEFAULT_HP, **old.get("hyperparameters", {})}

    _, feats, y = load_dataset(args.data)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=y[tr], random_state=SEED)
    f_tr = feats.iloc[tr]
    X = to_model_inputs(feats)
    take = lambda rows: {k: v[rows] for k, v in X.items()}  # noqa: E731

    model = build_model(build_vocabs(f_tr), f_tr[NUM_COLS].mean().values, f_tr[NUM_COLS].var().values,
                        text_vocab=build_text_vocab(f_tr[TEXT_COL]), hidden_units=ARCHS[hp["arch"]],
                        dropout=hp["dropout"], l2=hp["l2"], learning_rate=hp["learning_rate"],
                        emb_scale=hp["emb_scale"], text_embed_dim=hp["text_embed_dim"],
                        text_seq_len=hp["text_seq_len"])
    t0 = time.time()
    model.fit(make_dataset(take(tr), y[tr], sample_weights(y[tr], class_weights(y[tr], 0.5)), shuffle=True),
              validation_data=make_dataset(take(va), y[va], batch_size=2048),
              epochs=args.epochs, callbacks=callbacks(5), verbose=2)
    metrics = evaluate_probs(y[te], predict_proba(model, take(te)))
    print(f"trained in {time.time() - t0:.0f}s  test metrics: {json.dumps({k: round(v, 4) for k, v in metrics.items()})}")

    out = MODEL_DIR.__class__(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "deepcsat_model.keras")
    meta = {**old, "model_name": "DeepCSAT (tuned)", "trained_at": time.strftime("%Y-%m-%d %H:%M"),
            "classes": CLASSES, "hyperparameters": hp, "test_metrics": metrics, "train_rows": int(len(tr))}
    meta.setdefault("dissat_threshold", 0.35)
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print("saved to", out)


if __name__ == "__main__":
    main()
