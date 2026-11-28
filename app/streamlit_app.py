"""Streamlit dashboard for DeepCSAT.

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deepcsat.config import DATA_RAW, FIG_DIR, REPORT_DIR  # noqa: E402
from deepcsat.predict import CSATPredictor  # noqa: E402

st.set_page_config(page_title="DeepCSAT", page_icon="📈", layout="wide")


@st.cache_resource
def load_predictor():
    return CSATPredictor()


@st.cache_data
def load_reference():
    raw = pd.read_csv(DATA_RAW)
    return {c: sorted(raw[c].dropna().astype(str).unique()) for c in
            ["channel_name", "category", "Sub-category", "Product_category", "Agent_name", "Supervisor",
             "Manager", "Tenure Bucket", "Agent Shift"]}, raw


try:
    model = load_predictor()
except Exception as exc:
    st.error(f"Could not load the model from models/ - run `make train` first. ({exc})")
    st.stop()

st.title("DeepCSAT - Customer Satisfaction Predictor")
st.caption("Deep-learning model that estimates the CSAT score of a Shopzilla support ticket in real time.")
tab1, tab2, tab3 = st.tabs(["🎯 Score a ticket", "📂 Batch scoring & dashboard", "🧠 Model card"])

ref, raw_df = load_reference()

# ---------------------------------------------------------------- single ticket
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        channel = st.selectbox("Channel", ref["channel_name"])
        category = st.selectbox("Category", ref["category"], index=ref["category"].index("Order Related"))
        subs = sorted(raw_df.loc[raw_df.category == category, "Sub-category"].dropna().unique())
        sub = st.selectbox("Sub-category", subs)
        product = st.selectbox("Product category", ["(none)"] + ref["Product_category"])
        price = st.number_input("Item price", min_value=0.0, value=0.0, step=100.0)
    with c2:
        reported = st.date_input("Issue reported (date)", datetime(2023, 8, 15))
        rep_time = st.time_input("Issue reported (time)", datetime(2023, 8, 15, 10, 0).time())
        wait = st.slider("Minutes until first response", 0, 2880, 15, step=5)
        tenure = st.selectbox("Agent tenure", ref["Tenure Bucket"])
        shift = st.selectbox("Agent shift", ref["Agent Shift"])
    with c3:
        supervisor = st.selectbox("Supervisor", ref["Supervisor"])
        manager = st.selectbox("Manager", ref["Manager"])
        agent = st.text_input("Agent name (optional)", "")
        remark = st.text_area("Customer remark (optional)", "", height=120)

    rep_dt = datetime.combine(reported, rep_time)
    ticket = pd.DataFrame([{
        "channel_name": channel, "category": category, "sub_category": sub,
        "customer_remarks": remark or None,
        "issue_reported_at": rep_dt.strftime("%d/%m/%Y %H:%M"),
        "issue_responded": (rep_dt + timedelta(minutes=wait)).strftime("%d/%m/%Y %H:%M"),
        "survey_response_date": rep_dt.strftime("%d-%b-%y"),
        "product_category": None if product == "(none)" else product,
        "item_price": price or None, "agent_name": agent or None, "supervisor": supervisor,
        "manager": manager, "tenure_bucket": tenure, "agent_shift": shift,
    }])
    if st.button("Predict CSAT", type="primary"):
        r = model.predict(ticket).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted CSAT", int(r.predicted_csat))
        m2.metric("Expected score", f"{r.expected_csat:.2f}")
        m3.metric("Dissatisfaction risk", f"{r.dissatisfaction_risk:.0%}",
                  "AT RISK - escalate" if r.at_risk else "OK", delta_color="inverse" if r.at_risk else "normal")
        st.bar_chart(pd.DataFrame({"probability": [r[f"p_csat_{k}"] for k in range(1, 6)]}, index=[1, 2, 3, 4, 5]))
        if r.at_risk:
            st.warning("Suggested action: priority call-back by a senior agent / supervisor within the hour.")

# ---------------------------------------------------------------- batch
with tab2:
    st.write("Upload a CSV in the Shopzilla export format (the `CSAT Score` column is optional), "
             "or use a sample of the historical data.")
    up = st.file_uploader("CSV file", type="csv")
    use_sample = st.checkbox("Use 3,000 historical tickets as a demo", value=up is None)
    batch = pd.read_csv(up) if up is not None else raw_df.sample(3000, random_state=1) if use_sample else None
    if batch is not None:
        with st.spinner("Scoring..."):
            preds = model.predict(batch.reset_index(drop=True))
        scored = pd.concat([batch.reset_index(drop=True), preds], axis=1)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tickets", f"{len(scored):,}")
        k2.metric("Mean expected CSAT", f"{scored.expected_csat.mean():.2f}")
        k3.metric("Flagged at risk", f"{scored.at_risk.mean():.1%}")
        if "CSAT Score" in scored:
            k4.metric("Actual detractor rate", f"{(scored['CSAT Score'] <= 2).mean():.1%}")
        g1, g2 = st.columns(2)
        dim = g1.selectbox("Break down risk by", ["category", "channel_name", "Tenure Bucket", "Agent Shift",
                                                  "Supervisor", "Product_category"])
        view = scored.groupby(dim).agg(tickets=("at_risk", "size"), mean_risk=("dissatisfaction_risk", "mean"),
                                       flagged=("at_risk", "mean")).sort_values("mean_risk", ascending=False)
        g1.bar_chart(view["mean_risk"])
        g2.write("Highest-risk tickets")
        g2.dataframe(scored.sort_values("dissatisfaction_risk", ascending=False)
                     [["channel_name", "category", "Sub-category", "Customer Remarks", "dissatisfaction_risk", "predicted_csat"]].head(25),
                     width="stretch")
        st.dataframe(view.round(3), width="stretch")
        st.download_button("Download scored CSV", scored.to_csv(index=False), "deepcsat_scored.csv", "text/csv")

# ---------------------------------------------------------------- model card
with tab3:
    meta = model.meta
    st.subheader(meta.get("model_name", "DeepCSAT"))
    st.write(f"Trained {meta.get('trained_at', '?')} on {meta.get('train_rows', 0):,} tickets - {meta.get('framework', '')}")
    if "test_metrics" in meta:
        st.dataframe(pd.DataFrame([meta["test_metrics"]]).round(4), width="stretch")
    st.write(f"At-risk threshold (tuned on validation): **{model.threshold:.3f}**")
    comp = REPORT_DIR / "model_comparison.csv"
    if comp.exists():
        st.write("Model comparison (test set)")
        st.dataframe(pd.read_csv(comp, index_col=0).round(4), width="stretch")
    for fig in ["21_permutation_importance.png", "20_final_model_evaluation.png", "23_business_insights.png"]:
        if (FIG_DIR / fig).exists():
            st.image(str(FIG_DIR / fig))
    st.json(meta.get("hyperparameters", {}))
