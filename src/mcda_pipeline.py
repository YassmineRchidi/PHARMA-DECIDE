from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data_guard import load_v4_dataset, resolve_dataset_path
from train_ml import train_delay_predictor

def default_ahp_profiles() -> dict[str, np.ndarray]:
    base = np.array([0.25, 0.25, 0.18, 0.17, 0.10, 0.05], dtype=float)
    quality_first = np.array([0.36, 0.20, 0.22, 0.10, 0.07, 0.05], dtype=float)
    delivery_first = np.array([0.18, 0.36, 0.20, 0.12, 0.09, 0.05], dtype=float)
    return {
        "Équilibré": base / base.sum(),
        "Sécurité / Qualité": quality_first / quality_first.sum(),
        "Urgence livraison": delivery_first / delivery_first.sum(),
    }

def electre_filter(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    reasons = []
    for _, r in out.iterrows():
        rs = []
        if r["quality_score"] < 50:
            rs.append("Veto C1: quality_score < 50")
        if r["on_time_delivery_rate"] < 35:
            rs.append("Veto C2: OTD < 35%")
        if r["risk_global_composite"] > 80:
            rs.append("Veto C3: risk_global_composite > 80")
        if r["annual_capacity"] <= 0:
            rs.append("Veto C6: capacité nulle")
        reasons.append(" | ".join(rs) if rs else "Admissible")
    out["electre_status"] = np.where(pd.Series(reasons) == "Admissible", "Admissible", "Rejeté")
    out["electre_veto_reason"] = reasons
    return out

def topsis_score(df: pd.DataFrame, weights: np.ndarray, criteria_cols: list[str], directions: list[str]) -> np.ndarray:
    if len(df) == 0:
        return np.array([], dtype=float)
    X = df[criteria_cols].to_numpy(dtype=float)
    denom = np.sqrt((X ** 2).sum(axis=0))
    denom = np.where(denom == 0, 1.0, denom)
    R = X / denom
    V = R * weights
    ideal_best = np.zeros(len(criteria_cols))
    ideal_worst = np.zeros(len(criteria_cols))
    for j, d in enumerate(directions):
        if d == "max":
            ideal_best[j] = V[:, j].max()
            ideal_worst[j] = V[:, j].min()
        else:
            ideal_best[j] = V[:, j].min()
            ideal_worst[j] = V[:, j].max()
    d_pos = np.sqrt(((V - ideal_best) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))
    denom_c = d_pos + d_neg
    return np.where(denom_c == 0, 0.5, d_neg / denom_c)

def build_supplier_matrix(tables: dict[str, pd.DataFrame], supplier_ml: pd.DataFrame):
    sup = tables["Suppliers"].copy()
    qual = tables["Quality"].copy()
    risk = tables["Supplier_Risk"].copy()
    sust = tables["Sustainability"].copy()
    orders = tables["Orders"].copy()

    orders["unit_price_num"] = pd.to_numeric(orders.get("unit_price_clean", orders.get("unit_price", 0)), errors="coerce").fillna(0)
    orders["freight_per_kg_num"] = pd.to_numeric(orders.get("freight_per_kg", orders.get("freight_cost_usd", 0)), errors="coerce").fillna(0)

    ord_agg = orders.groupby("supplier_id", as_index=False).agg(
        orders_count=("order_id", "count"),
        avg_unit_price=("unit_price_num", "mean"),
        avg_freight_per_kg=("freight_per_kg_num", "mean"),
        dominant_product_group=("product_group", lambda s: s.mode().iloc[0] if len(s.mode()) else "AUTRE"),
    )

    m = (
        sup.merge(qual[["supplier_id", "quality_score", "on_time_delivery_rate_pct_observed", "defect_rate", "low_history_flag"]], on="supplier_id", how="left")
           .merge(risk[["supplier_id", "risk_global_composite", "financial_risk", "delivery_risk", "geopolitical_risk"]], on="supplier_id", how="left")
           .merge(sust[["supplier_id", "environmental_score", "freight_cost_per_kg_clean"]], on="supplier_id", how="left")
           .merge(ord_agg, on="supplier_id", how="left")
           .merge(supplier_ml, on="supplier_id", how="left")
    )
    m["annual_capacity"] = pd.to_numeric(m["annual_capacity"], errors="coerce").fillna(0)
    m["quality_score"] = pd.to_numeric(m["quality_score"], errors="coerce").fillna(0)
    m["on_time_delivery_rate"] = pd.to_numeric(m["on_time_delivery_rate_pct_observed"], errors="coerce").fillna(0)
    m["risk_global_composite"] = pd.to_numeric(m["risk_global_composite"], errors="coerce").fillna(50)
    m["risk_pred_ml_mean"] = pd.to_numeric(m["risk_pred_ml_mean"], errors="coerce").fillna(0.5)
    m["avg_unit_price"] = pd.to_numeric(m["avg_unit_price"], errors="coerce").fillna(0)
    m["freight_cost_num"] = pd.to_numeric(m["freight_cost_per_kg_clean"], errors="coerce").fillna(m["avg_freight_per_kg"]).fillna(0)

    m["C1_qualite"] = m["quality_score"]
    m["C2_livraison"] = m["on_time_delivery_rate"]
    m["C3_risque"] = m["risk_global_composite"]
    m["C4_prix"] = m["avg_unit_price"]
    m["C5_transport"] = m["freight_cost_num"]
    m["C6_capacite"] = np.log1p(np.maximum(m["annual_capacity"], 0))

    prod_grp = (
        orders.groupby(["product_group", "supplier_id"], as_index=False)
        .agg(
            n_orders=("order_id", "count"),
            mean_unit_price=("unit_price_num", "mean"),
            mean_freight_per_kg=("freight_per_kg_num", "mean"),
            late_rate=("is_late_clean", "mean") if "is_late_clean" in orders.columns else ("unit_price_num", "count"),
        )
    )
    return m, prod_grp

def run_pipeline(data_path: str | None = None, strict_sha: bool = False) -> dict:
    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "data" / "dataset_manifest_v4.json"
    xlsx_path = resolve_dataset_path(root, data_path)

    tables, audit_flags, _ = load_v4_dataset(xlsx_path, manifest_path, strict_sha=strict_sha)
    supplier_ml, ml_metrics = train_delay_predictor(tables["Orders"], raw_orders_flags=audit_flags.get("Orders", []))
    matrix, prod_grp = build_supplier_matrix(tables, supplier_ml)

    profiles = default_ahp_profiles()
    w_base = profiles["Équilibré"]
    criteria_cols = ["C1_qualite", "C2_livraison", "C3_risque", "C4_prix", "C5_transport", "C6_capacite"]
    directions = ["max", "max", "min", "min", "min", "max"]

    filtered = electre_filter(matrix)
    admissible_mask = filtered["electre_status"] == "Admissible"
    adm_idx = filtered.index[admissible_mask]

    filtered["topsis_score_static"] = 0.0
    for _, sub in filtered.loc[adm_idx].groupby("dominant_product_group"):
        filtered.loc[sub.index, "topsis_score_static"] = topsis_score(sub, w_base, criteria_cols, directions)

    stress_df = filtered.copy()
    stress_df["C3_risque"] = 0.7 * stress_df["risk_global_composite"] + 0.3 * (stress_df["risk_pred_ml_mean"] * 100.0)
    stress_df["topsis_score_ml"] = 0.0
    for _, sub in stress_df.loc[adm_idx].groupby("dominant_product_group"):
        stress_df.loc[sub.index, "topsis_score_ml"] = topsis_score(sub, w_base, criteria_cols, directions)

    filtered["topsis_score_ml"] = stress_df["topsis_score_ml"]
    filtered["rank_static"] = filtered.groupby("dominant_product_group")["topsis_score_static"].rank(ascending=False, method="min").astype(int)
    filtered["rank_ml"] = filtered.groupby("dominant_product_group")["topsis_score_ml"].rank(ascending=False, method="min").astype(int)

    sensitivity = {}
    base_scores = filtered.loc[adm_idx, "topsis_score_static"]
    for pname, w in profiles.items():
        s_vals = [pd.Series(topsis_score(sub, w, criteria_cols, directions), index=sub.index) for _, sub in filtered.loc[adm_idx].groupby("dominant_product_group")]
        s_all = pd.concat(s_vals).reindex(adm_idx)
        rho, _ = spearmanr(base_scores, s_all)
        sensitivity[pname] = {"weights": [round(float(x), 4) for x in w], "spearman_vs_base": round(float(rho), 4) if pd.notna(rho) else 1.0}

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    xlsx_out = reports_dir / "Resultats_MCDA_PHARMA_DECIDE.xlsx"
    json_out = reports_dir / "dashboard_data.json"

    export_cols = [
        "supplier_id", "supplier_name", "country", "dominant_product_group",
        "electre_status", "electre_veto_reason",
        "C1_qualite", "C2_livraison", "C3_risque", "C4_prix", "C5_transport", "C6_capacite",
        "risk_pred_ml_mean", "topsis_score_static", "rank_static", "topsis_score_ml", "rank_ml"
    ]
    ranked_out = filtered[export_cols].sort_values(["electre_status", "dominant_product_group", "rank_static"])
    with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
        ranked_out.to_excel(writer, sheet_name="Classement_MCDA", index=False)
        prod_grp.to_excel(writer, sheet_name="Detail_Par_Produit", index=False)
        pd.DataFrame({"Critere": ["C1 Qualité", "C2 Livraison", "C3 Risque", "C4 Prix", "C5 Transport", "C6 Capacité"], "Poids_Equilibre": np.round(w_base, 4), "Direction": directions}).to_excel(writer, sheet_name="Poids_AHP", index=False)

    summary = {
        "n_suppliers_total": int(len(filtered)),
        "n_admissible": int(admissible_mask.sum()),
        "n_rejected": int((~admissible_mask).sum()),
        "ml_metrics": ml_metrics,
        "sensitivity": sensitivity,
        "product_groups": sorted(filtered["dominant_product_group"].dropna().unique().tolist()),
        "all_suppliers": ranked_out.to_dict(orient="records"),
    }
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--strict-sha", action="store_true")
    args = parser.parse_args()
    res = run_pipeline(data_path=args.data, strict_sha=args.strict_sha)
    print(f"Terminé: {res['n_admissible']}/{res['n_suppliers_total']} admissibles | AUC={res['ml_metrics']['oof_roc_auc']}")
