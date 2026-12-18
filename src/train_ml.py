from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

def train_delay_predictor(orders_df: pd.DataFrame, raw_orders_flags: list[str] | None = None):
    df = orders_df.copy()
    target_col = "is_late_clean" if "is_late_clean" in df.columns else "is_late"
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

    forbidden = set(raw_orders_flags or []) | {
        "order_id", "source_line_id", "purchase_order_reference", "order_date",
        "promised_delivery", "actual_delivery", "delivery_status",
        "delay_days", "delay_days_raw", "delay_days_clean", "is_late", "is_late_clean",
        "delay_anomaly_flag", "total_cost_source", "data_origin"
    }
    cat_cols = [c for c in ["product_group", "sub_classification", "shipment_mode", "destination_country", "project_code"] if c in df.columns and c not in forbidden]
    num_cols = [c for c in ["quantity", "unit_price_clean", "weight_kg", "freight_cost_usd", "line_item_insurance_usd", "freight_per_kg", "freight_per_unit_usd", "total_cost_model"] if c in df.columns and c not in forbidden]

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in cat_cols:
        df[c] = df[c].astype(str).fillna("UNK")

    X = df[cat_cols + num_cols]
    groups = df["supplier_id"].astype(str)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    model = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=150, random_state=42)
    pipe = Pipeline([("pre", pre), ("clf", model)])

    oof_pred = np.zeros(len(df), dtype=float)
    n_splits = min(5, groups.nunique())
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof_pred[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]

    df["risk_pred_ml"] = oof_pred
    auc = float(roc_auc_score(y, oof_pred)) if y.nunique() > 1 else 0.5
    brier = float(brier_score_loss(y, oof_pred))

    supplier_ml = (
        df.groupby("supplier_id", as_index=False)
        .agg(
            orders_count=("order_id", "count"),
            risk_pred_ml_mean=("risk_pred_ml", "mean"),
            delay_rate_observed=("is_late_clean", "mean") if "is_late_clean" in df.columns else ("risk_pred_ml", "mean"),
        )
    )
    metrics = {
        "cv_scheme": f"GroupKFold(n_splits={n_splits}, group=supplier_id)",
        "oof_roc_auc": round(auc, 4),
        "oof_brier": round(brier, 4),
        "features_used": cat_cols + num_cols,
    }
    return supplier_ml, metrics
