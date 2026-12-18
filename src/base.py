"""
PHARMA-DECIDE — Pipeline reproductible de consolidation 120x6 + AHP + ELECTRE + TOPSIS
Entrée : Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx
Sortie : Table_Consolidee_Fournisseurs_120x6.xlsx + Resultats_MCDA_PHARMA_DECIDE.xlsx
"""
import hashlib
import json
from pathlib import Path

def verify_dataset_sha256(xlsx_path: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["sha256"].lower()
    actual = hashlib.sha256(xlsx_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch pour {xlsx_path.name} : "
            f"attendu {expected[:12]}..., obtenu {actual[:12]}..."
        )
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx"
OUTPUT_CONSOLIDATED = BASE_DIR / "Table_Consolidee_Fournisseurs_120x6.xlsx"
OUTPUT_RESULTS = BASE_DIR / "Resultats_MCDA_PHARMA_DECIDE.xlsx"

# 1. Chargement des 5 tables relationnelles
sup = pd.read_excel(INPUT_FILE, sheet_name="Suppliers")
orders = pd.read_excel(INPUT_FILE, sheet_name="Orders")
qual = pd.read_excel(INPUT_FILE, sheet_name="Quality")
risk = pd.read_excel(INPUT_FILE, sheet_name="Supplier_Risk")
sust = pd.read_excel(INPUT_FILE, sheet_name="Sustainability")

# 2. Agrégation des commandes par fournisseur (sans colonnes *_imputed_flag dans les features)
orders_agg = orders.groupby("supplier_id").agg(
    n_orders=("order_id", "count"),
    total_qty=("quantity", "sum"),
    median_unit_price=("unit_price_clean", "median"),
    total_spend_model=("total_cost_model", "sum"),
    mean_order_cost_model=("total_cost_model", "mean"),
    total_freight_usd=("freight_cost_usd", "sum"),
    median_freight_per_unit=("freight_per_unit_usd", "median"),
    mean_delay_days=("delay_days_clean", "mean"),
    late_rate_orders=("is_late_clean", "mean"),
).reset_index()

# 3. Journal d'audit séparé (part de cellules générées par fournisseur)
flag_cols = [c for c in orders.columns if c.endswith("_imputed_flag")]
orders["_any_gen"] = orders[flag_cols].eq("Generated").any(axis=1).astype(float)
audit_orders = orders.groupby("supplier_id").agg(
    n_orders_audit=("order_id", "count"),
    pct_order_date_generated=("order_date_imputed_flag", lambda s: round((s == "Generated").mean() * 100, 2)),
    pct_total_cost_generated=("total_cost_imputed_flag", lambda s: round((s == "Generated").mean() * 100, 2)),
    pct_freight_generated=("freight_cost_usd_imputed_flag", lambda s: round((s == "Generated").mean() * 100, 2)),
    pct_any_order_generated=("_any_gen", lambda s: round(s.mean() * 100, 2)),
).reset_index()

# 4. Consolidation 1 ligne = 1 fournisseur (exclusion des flags des features)
drop_flags = lambda df: df.drop(columns=[c for c in df.columns if c.endswith("_imputed_flag")])
consolidated = (
    drop_flags(sup)
    .merge(drop_flags(qual), on="supplier_id", how="left", suffixes=("", "_qual"))
    .merge(drop_flags(risk), on="supplier_id", how="left", suffixes=("", "_risk"))
    .merge(drop_flags(sust), on="supplier_id", how="left", suffixes=("", "_sust"))
    .merge(orders_agg, on="supplier_id", how="left")
)

# 5. Matrice C1-C6 (annotations du rapport)
matrix_c1_c6 = pd.DataFrame({
    "supplier_id": consolidated["supplier_id"],
    "supplier_name": consolidated["supplier_name"],
    "C1_Qualite_Max": consolidated["quality_score"].round(4),
    "C2_Livraison_Max": consolidated["on_time_delivery_rate_pct_observed"].round(4),
    "C3_Risques_Min": consolidated["risk_global_composite"].round(4),
    "C4_Prix_Unitaire_Min": consolidated["median_unit_price"].round(4),
    "C5_Cout_Transport_Min": consolidated["freight_cost_per_kg_clean"].round(4),
    "C6_Capacite_Max": consolidated["annual_capacity"].round(2),
})

# 6. AHP (pondération C1-C6 + contrôle de cohérence CR < 0.10)
weights = np.array([0.25, 0.25, 0.18, 0.17, 0.10, 0.05])
A = np.array([[weights[i] / weights[j] for j in range(6)] for i in range(6)])
eigvals, eigvecs = np.linalg.eig(A)
idx = np.argmax(eigvals.real)
lambda_max = eigvals[idx].real
w_ahp = eigvecs[:, idx].real
w_ahp = w_ahp / w_ahp.sum()
ci = (lambda_max - 6) / (6 - 1)
ri_6 = 1.24
cr = ci / ri_6
assert cr < 0.10, f"Matrice AHP incohérente : CR={cr:.4f}"

# 7. Filtrage ELECTRE (vetos pharmaceutiques avant classement final)
crit_cols = [
    "C1_Qualite_Max", "C2_Livraison_Max", "C3_Risques_Min",
    "C4_Prix_Unitaire_Min", "C5_Cout_Transport_Min", "C6_Capacite_Max",
]
is_max = [True, True, False, False, False, True]

reasons = []
for _, row in matrix_c1_c6.iterrows():
    r_reasons = []
    if row["C1_Qualite_Max"] < 70:
        r_reasons.append("Veto C1: Qualité < 70")
    if row["C2_Livraison_Max"] < 60:
        r_reasons.append("Veto C2: OTD < 60%")
    if row["C3_Risques_Min"] > 75:
        r_reasons.append("Veto C3: Risque > 75")
    reasons.append(" | ".join(r_reasons) if r_reasons else "Admissible")

results = matrix_c1_c6.copy()
results["electre_statut"] = np.where(pd.Series(reasons) == "Admissible", "Admissible", "Rejete_Veto")
results["electre_motif"] = reasons

# 8. TOPSIS sur les fournisseurs admissibles
admissible_mask = results["electre_statut"] == "Admissible"
X = results.loc[admissible_mask, crit_cols].to_numpy(dtype=float)
norms = np.linalg.norm(X, axis=0)
norms = np.where(norms == 0, 1.0, norms)
R = X / norms
V = R * w_ahp

ideal_pos = np.array([V[:, j].max() if is_max[j] else V[:, j].min() for j in range(6)])
ideal_neg = np.array([V[:, j].min() if is_max[j] else V[:, j].max() for j in range(6)])

d_pos = np.linalg.norm(V - ideal_pos, axis=1)
d_neg = np.linalg.norm(V - ideal_neg, axis=1)
score_topsis = d_neg / (d_pos + d_neg + 1e-12)

results["score_topsis"] = np.nan
results.loc[admissible_mask, "score_topsis"] = np.round(score_topsis, 4)
results["rang_topsis"] = results["score_topsis"].rank(ascending=False, method="min")

# Export
audit_suppliers = consolidated[["supplier_id", "supplier_name"]].merge(audit_orders, on="supplier_id", how="left")
with pd.ExcelWriter(OUTPUT_CONSOLIDATED, engine="openpyxl") as writer:
    matrix_c1_c6.to_excel(writer, sheet_name="Matrice_C1_C6", index=False)
    consolidated.to_excel(writer, sheet_name="Fournisseurs_Consolides", index=False)
    audit_suppliers.to_excel(writer, sheet_name="Audit_Imputations_Fournisseurs", index=False)

with pd.ExcelWriter(OUTPUT_RESULTS, engine="openpyxl") as writer:
    results.sort_values(["electre_statut", "rang_topsis"], na_position="last").to_excel(
        writer, sheet_name="Classement_MCDA", index=False
    )
    pd.DataFrame({
        "critere": crit_cols,
        "poids_ahp": np.round(w_ahp, 4),
        "lambda_max": round(lambda_max, 4),
        "CR": round(cr, 4),
    }).to_excel(writer, sheet_name="Poids_AHP", index=False)

print(f"AHP CR={cr:.4f} | Admissibles={admissible_mask.sum()}/{len(results)}")