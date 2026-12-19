import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Classement TOPSIS des fournisseurs", page_icon="🏥", layout="wide")
st.title("Classement multicritère des fournisseurs")
st.write("Sélection par catégorie de matériel médical avec les poids calculés par AHP et le classement TOPSIS.")

DEFAULT_WEIGHTS = {
    "Qualité": 0.25, "Livraison": 0.25, "Risque": 0.18,
    "Prix": 0.17, "Transport": 0.10, "Capacité": 0.05
}

@st.cache_data
def load_data(file):
    suppliers = pd.read_excel(file, sheet_name="Fournisseurs")
    quality = pd.read_excel(file, sheet_name="Quality")
    risk = pd.read_excel(file, sheet_name="Supplier_Risk")
    sustainability = pd.read_excel(file, sheet_name="Sustainability")
    orders = pd.read_excel(file, sheet_name="Orders")

    data = suppliers.copy()
    for table in (quality, risk, sustainability):
        if "supplier_id" in table.columns:
            # Avoid accidental duplicate columns when joining tables
            add_cols = ["supplier_id"] + [c for c in table.columns if c != "supplier_id" and c not in data.columns]
            data = data.merge(table[add_cols], on="supplier_id", how="left")

    agg = {}
    for c in ["unit_price_clean", "unit_price", "freight_per_kg",
              "freight_cost_per_kg_clean", "delay_days_clean", "delay_days"]:
        if c in orders.columns:
            agg[c] = "mean"
    if "supplier_id" in orders.columns and agg:
        order_data = orders.groupby("supplier_id", as_index=False).agg(agg)
        add_cols = ["supplier_id"] + [c for c in order_data.columns if c != "supplier_id" and c not in data.columns]
        data = data.merge(order_data[add_cols], on="supplier_id", how="left")
    return data

def first_col(df, names):
    return next((c for c in names if c in df.columns), None)

def build_matrix(df):
    columns = {
        "Qualité": (["quality_score"], "benefit"),
        "Livraison": (["on_time_delivery_rate_pct_observed"], "benefit"),
        "Risque": (["risk_global_composite"], "cost"),
        "Prix": (["unit_price_clean", "unit_price"], "cost"),
        "Transport": (["freight_cost_per_kg_clean", "freight_cost_per_kg_usd_observed",
                       "freight_per_kg"], "cost"),
        "Capacité": (["annual_capacity"], "benefit")
    }
    matrix = pd.DataFrame(index=df.index)
    directions, used = {}, {}
    for criterion, (candidates, direction) in columns.items():
        col = first_col(df, candidates)
        # Fallback: use mean delay as a cost if on-time percentage is unavailable
        if criterion == "Livraison" and col is None:
            col = first_col(df, ["delay_days_clean", "delay_days"])
            direction = "cost"
        if col is not None:
            matrix[criterion] = pd.to_numeric(df[col], errors="coerce")
            used[criterion] = col
        elif criterion == "Risque":
            risk_cols = [c for c in ["financial_risk", "delivery_risk", "geopolitical_risk",
                                     "dependency_risk", "disruption_frequency"] if c in df.columns]
            if risk_cols:
                matrix[criterion] = df[risk_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
                used[criterion] = "Moyenne des sous-risques"
            else:
                matrix[criterion] = np.nan
                used[criterion] = "Indisponible"
        else:
            matrix[criterion] = np.nan
            used[criterion] = "Indisponible"
        directions[criterion] = direction
    return matrix, directions, used

def topsis(matrix, weights, directions):
    x = matrix.copy()
    for col in x:
        x[col] = pd.to_numeric(x[col], errors="coerce")
        if x[col].notna().sum() == 0:
            raise ValueError(f"Aucune donnée disponible pour le critère « {col} ». Désactivez ce critère ou vérifiez la base.")
        x[col] = x[col].fillna(x[col].median())
    denom = np.sqrt((x ** 2).sum(axis=0)).replace(0, 1)
    normalized = x / denom
    weighted = normalized.copy()
    for c in weighted:
        weighted[c] *= weights[c]
    ideal_best, ideal_worst = {}, {}
    for c in weighted:
        if directions[c] == "benefit":
            ideal_best[c], ideal_worst[c] = weighted[c].max(), weighted[c].min()
        else:
            ideal_best[c], ideal_worst[c] = weighted[c].min(), weighted[c].max()
    d_best = np.sqrt(((weighted - pd.Series(ideal_best)) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - pd.Series(ideal_worst)) ** 2).sum(axis=1))
    total = d_best + d_worst
    score = np.where(total == 0, 0.5, d_worst / total)
    return pd.DataFrame({"Distance idéale +": d_best, "Distance idéale -": d_worst,
                         "Score TOPSIS": score}, index=matrix.index)

uploaded = st.file_uploader("Importer la base Excel (.xlsx)", type=["xlsx"])
if uploaded is None:
    st.info("Importez votre classeur contenant les feuilles Fournisseurs, Quality, Supplier_Risk, Sustainability et Orders.")
    st.stop()

try:
    data = load_data(uploaded)
except Exception as e:
    st.error(f"Erreur de lecture du classeur : {e}")
    st.stop()

needed = ["supplier_id", "supplier_name", "material_category"]
missing = [c for c in needed if c not in data.columns]
if missing:
    st.error("Colonnes manquantes dans Fournisseurs : " + ", ".join(missing))
    st.stop()

categories = sorted({v.strip() for cell in data["material_category"].dropna().astype(str)
                     for v in cell.split(";") if v.strip()})
if not categories:
    st.error("Aucune catégorie n'a été trouvée dans material_category.")
    st.stop()

st.subheader("1. Choisir la catégorie")
category = st.selectbox("Catégorie de matériel", categories)
subset = data[data["material_category"].fillna("").apply(
    lambda cell: category in [v.strip() for v in str(cell).split(";")]
)].copy()

st.metric("Fournisseurs trouvés", len(subset))
if subset.empty:
    st.warning("Aucun fournisseur dans cette catégorie.")
    st.stop()

st.subheader("2. Définir les poids AHP")
st.caption("Remplacez les valeurs proposées par vos poids AHP finaux. Les poids seront automatiquement ramenés à une somme de 100 %.")
active = {}
cols = st.columns(3)
for i, (criterion, default) in enumerate(DEFAULT_WEIGHTS.items()):
    with cols[i % 3]:
        active[criterion] = st.number_input(
            f"{criterion} — poids", min_value=0.0, max_value=1.0,
            value=float(default), step=0.01, format="%.4f", key=f"weight_{criterion}"
        )
total_weight = sum(active.values())
if total_weight <= 0:
    st.error("La somme des poids doit être supérieure à zéro.")
    st.stop()
weights = {k: v / total_weight for k, v in active.items()}
st.write("Poids normalisés :", " | ".join(f"{k}: {v*100:.2f} %" for k, v in weights.items()))

matrix, directions, used = build_matrix(subset)
st.subheader("3. Vérifier la matrice de décision")
mapping = pd.DataFrame([
    {"Critère": c, "Colonne de la base": used[c],
     "Sens": "À maximiser" if directions[c] == "benefit" else "À minimiser",
     "Poids (%)": round(weights[c] * 100, 2)}
    for c in DEFAULT_WEIGHTS
])
st.dataframe(mapping, use_container_width=True, hide_index=True)
st.caption("Les valeurs manquantes d'un critère seront remplacées par la médiane de ce critère. Un critère entièrement vide ne peut pas être calculé.")

with st.expander("Afficher la matrice de décision brute"):
    identifiers = subset[["supplier_id", "supplier_name"]].copy()
    st.dataframe(pd.concat([identifiers, matrix], axis=1), use_container_width=True, hide_index=True)

if st.button("Calculer le classement TOPSIS", type="primary", use_container_width=True):
    try:
        result_scores = topsis(matrix, weights, directions)
        result = subset[[c for c in ["supplier_id", "supplier_name", "country", "city", "material_category"] if c in subset.columns]].copy()
        result = result.join(result_scores)
        result = result.sort_values("Score TOPSIS", ascending=False).reset_index(drop=True)
        result.insert(0, "Rang", range(1, len(result) + 1))
        st.session_state["topsis_result"] = result
        st.session_state["topsis_category"] = category
    except Exception as e:
        st.error(f"Calcul impossible : {e}")

if "topsis_result" in st.session_state and st.session_state.get("topsis_category") == category:
    result = st.session_state["topsis_result"]
    st.subheader("4. Résultat du classement")
    best = result.iloc[0]
    st.success(f"Meilleur fournisseur : {best['supplier_name']} — score TOPSIS : {best['Score TOPSIS']:.4f}")
    st.dataframe(result.style.format({"Score TOPSIS": "{:.4f}",
                                      "Distance idéale +": "{:.4f}",
                                      "Distance idéale -": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    st.bar_chart(result.set_index("supplier_name")["Score TOPSIS"])
    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Télécharger le classement CSV", csv,
                       file_name="classement_TOPSIS_fournisseurs.csv",
                       mime="text/csv")
