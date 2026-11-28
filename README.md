# DeepCSAT: Predicting E-commerce Customer Satisfaction with Deep Learning

This project predicts the **CSAT score (1-5)** of a Shopzilla customer-support interaction with an Artificial Neural Network, so the support team can spot unhappy customers in real time instead of waiting for surveys.

**Main notebook:** [`notebooks/DeepCSAT_ANN_Submission.ipynb`](notebooks/DeepCSAT_ANN_Submission.ipynb) (Almabetter capstone template, fully executed, runs on Colab)

---

## Results (held-out 15% test set, 12,887 tickets)

| Model | Accuracy | Macro-F1 | QWK | Detractor ROC-AUC |
|---|---|---|---|---|
| Majority baseline | 0.694 | 0.164 | 0.000 | 0.500 |
| Logistic Regression | 0.661 | 0.264 | 0.306 | 0.758 |
| M1 Baseline MLP (one-hot, tuned) | 0.668 | 0.261 | 0.305 | 0.750 |
| M2 Entity-Embedding ANN (tuned) | 0.678 | 0.242 | 0.308 | 0.761 |
| **M3 DeepCSAT: embeddings + text branch (tuned, deployed)** | **0.720** | **0.264** | **0.407** | **0.814** |
| M3 5-fold ensemble | 0.723 | 0.267 | 0.422 | 0.826 |

* **5-fold stratified CV** of DeepCSAT gives QWK **0.411 ± 0.013** and AUC **0.802 ± 0.011**.
* **At-risk alert** (threshold tuned on validation): catches **48% of detractors at 49% precision** while flagging 14% of tickets. Random flagging at that rate would be 14.6% precise.
* On tickets **with a customer remark** the model reaches detractor AUC **0.92**. Without a remark it gets 0.70 from operational signals alone.

QWK (quadratic weighted kappa) is the main model-selection metric because CSAT is ordinal. Detractor AUC (CSAT ≤ 2) is the operational metric behind the alert queue.

## Key insights

1. **The remark text is the strongest signal.** The model learned sentiment words, including typos and Hinglish (*worst, poor, "bed", pathetic, "nahi"* → high risk).
2. **Response time is the main controllable driver.** The detractor rate rises from 9% (≤5 min) to 36% (>1 day). A what-if simulation suggests that answering slow tickets within 5 minutes would cut their predicted risk by **30%**.
3. **Risky segments:** Email channel (23% detractors), Cancellation and Order Related issues, high-value Mobile, Furniture and Appliance orders, OJT agents, and the Morning shift.
4. **Agent identity adds almost no predictive power** once ticket content is known. Raw agent and team CSAT gaps mostly reflect ticket mix, so agents should be compared on actual-vs-expected detractor rate.

## Architecture

```
categorical (8 low-card)  -> StringLookup one-hot ---------------------\
categorical (agent, city, -> StringLookup -> Embedding (L2) -> Flatten -+-> Concatenate -> [Dense-BN-ReLU-Dropout] x3 -> Softmax(5)
   supervisor, sub-cat)                                                 |                    256 -> 128 -> 64
numeric (15 engineered)   -> Normalization (train stats) --------------+
remark text               -> TextVectorization -> Embedding(32) -> [GlobalAvgPool | Conv1D(k=3)+GlobalMaxPool] -> Dense(32)
```

All preprocessing lives inside the Keras graph, so `models/deepcsat_model.keras` takes engineered features straight in and there are no encoder pickles to keep in sync. Training uses tf.data batching, Adam, softened class weights, EarlyStopping, ReduceLROnPlateau and KerasTuner random search.

## Project structure

```
├── data/raw/                      eCommerce_Customer_support_data.csv
├── notebooks/                     DeepCSAT_ANN_Submission.ipynb  (EDA -> hypothesis tests -> features -> 3 ANNs -> evaluation)
├── src/deepcsat/
│   ├── config.py                  paths + feature lists
│   ├── features.py                cleaning + feature engineering (shared by notebook, API, app)
│   ├── model.py                   Keras model factory, class weights, tf.data helpers
│   ├── metrics.py                 accuracy / macro-F1 / QWK / MAE / detractor AUC
│   ├── predict.py                 CSATPredictor inference wrapper
│   └── train.py                   CLI re-training
├── app/
│   ├── api.py                     FastAPI service  (/health, /predict, /predict/batch)
│   └── streamlit_app.py           dashboard: single ticket, batch CSV scoring, model card
├── models/                        deepcsat_model.keras + model_meta.json
├── reports/                       metrics.json, model_comparison.csv, figures/ (23 charts)
├── scripts/                       notebook builder + number filler
├── tests/                         pytest: features, model round-trip, API contract
└── docs/video_script.md           presentation script
```

## Run locally

```bash
make setup          # venv + requirements
make test           # 7 tests
make api            # http://localhost:8000/docs   (Swagger UI)
make app            # http://localhost:8501        (Streamlit dashboard)
make train          # retrain the final model from the CLI
make notebook       # rebuild + execute the notebook (~18 min on CPU)
```

Example API call:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "channel_name": "Email", "category": "Order Related", "sub_category": "Delayed",
  "customer_remarks": "Worst service, product not delivered and no one called back",
  "issue_reported_at": "15/08/2023 09:00", "issue_responded": "16/08/2023 15:30",
  "product_category": "Mobile", "item_price": 24999}'
# -> {"predicted_csat":1,"expected_csat":1.025,"dissatisfaction_risk":0.994,"at_risk":true, ...}
```

## Run on Google Colab

Open the notebook in Colab and run all cells. The dataset is downloaded automatically from Google Drive (`gdown`), and `keras-tuner` is installed if it is missing.

## Limitations and future work

* The mid-scale ratings (2-4) are rarely the single most likely class because the scores are so polarised. The expected score and risk probability are the useful outputs.
* Next steps: pretrained multilingual sentence embeddings for the Hinglish remarks, an ordinal loss (CORN/CORAL), handling time once it is logged reliably, drift monitoring, and a live dashboard on the ticket stream.
