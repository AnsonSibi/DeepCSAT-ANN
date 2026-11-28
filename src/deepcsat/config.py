"""Paths and column definitions shared by training, notebook and the apps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "eCommerce_Customer_support_data.csv"
DATA_DRIVE_ID = "14IJWsaVX8OXW97M1fsYb-m9CyjuhchpJ"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

SEED = 42
TARGET = "CSAT Score"
CLASSES = [1, 2, 3, 4, 5]

# raw column name -> clean snake_case name
RENAME = {
    "Unique id": "unique_id",
    "channel_name": "channel_name",
    "category": "category",
    "Sub-category": "sub_category",
    "Customer Remarks": "customer_remarks",
    "Order_id": "order_id",
    "order_date_time": "order_date_time",
    "Issue_reported at": "issue_reported_at",
    "issue_responded": "issue_responded",
    "Survey_response_Date": "survey_response_date",
    "Customer_City": "customer_city",
    "Product_category": "product_category",
    "Item_price": "item_price",
    "connected_handling_time": "connected_handling_time",
    "Agent_name": "agent_name",
    "Supervisor": "supervisor",
    "Manager": "manager",
    "Tenure Bucket": "tenure_bucket",
    "Agent Shift": "agent_shift",
    "CSAT Score": "csat_score",
}

# low-cardinality categoricals -> one-hot inside the network
ONEHOT_COLS = [
    "channel_name", "category", "product_category", "manager",
    "tenure_bucket", "agent_shift", "report_dow", "response_bucket",
]
# high-cardinality categoricals -> one-hot in the baseline, entity embeddings in the deep models
HIGHCARD_COLS = ["sub_category", "supervisor", "agent_name", "customer_city"]
CAT_COLS = ONEHOT_COLS + HIGHCARD_COLS

NUM_COLS = [
    "response_time_log", "response_time_invalid", "report_hour_sin", "report_hour_cos",
    "is_weekend", "order_to_report_days_log", "has_order_date", "item_price_log",
    "has_item_price", "has_order_id", "survey_lag_days", "has_remark",
    "remark_char_len_log", "remark_word_count_log", "remark_qmark_count",
]
TEXT_COL = "remarks_clean"
