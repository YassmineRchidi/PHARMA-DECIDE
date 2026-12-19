import streamlit as st
import pandas as pd

from modules.data_loader import load_data
from modules.ahp import DEFAULT_WEIGHTS, normalize_weights
from modules.topsis import build_matrix, topsis
from modules.ml_preparation import prepare_ml_data
from modules.ml_model import train_ml_model
from modules.ml_prediction import predict_supplier_risk
from modules.ml_visualization import (
    show_ml_metrics,
    show_confusion_matrix,
    show_feature_importance,
    show_supplier_predictions
)

st.set_page_config(
    page_title="Sélection intelligente des fournisseurs",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Sélection intelligente des fournisseurs")
st.write(
    "Application d'aide à la décision combinant AHP, TOPSIS "
    "et Machine Learning."
)

# 1. Importation de la base de données.
st.sidebar.header("Base de données")
uploaded = st.sidebar.file_uploader(
    "Importer le classeur Excel (.xlsx)",
    type=["xlsx"]
)

if uploaded is None:
    st.info(
        "Importez votre classeur Excel contenant les feuilles "
        "Fournisseurs, Quality, Supplier_Risk, Sustainability et Orders."
    )
    st.stop()

try:
    data, orders = load_data(uploaded.getvalue())
except Exception as error:
    st.error(f"Erreur de lecture du classeur : {error}")
    st.stop()

# Vérification des colonnes obligatoires.
needed = ["supplier_id", "supplier_name", "material_category"]
missing = [c for c in needed if c not in data.columns]

if missing:
    st.error(
        "Colonnes manquantes dans Fournisseurs : " + ", ".join(missing)
    )
    st.stop()

# 2. Sélection de la catégorie médicale.
st.header("1. Sélection du matériel médical")

categories = sorted({
    value.strip()
    for cell in data["material_category"].dropna().astype(str)
    for value in cell.split(";")
    if value.strip()
})

if not categories:
    st.error("Aucune catégorie disponible.")
    st.stop()

category = st.selectbox(
    "Choisir une catégorie de matériel médical",
    categories
)

subset = data[
    data["material_category"].fillna("").apply(
        lambda cell: category in [
            value.strip() for value in str(cell).split(";")
        ]
    )
].copy()

col1, col2 = st.columns(2)
col1.metric("Nombre de fournisseurs", len(subset))
col2.metric("Commandes historiques", len(orders))

if subset.empty:
    st.warning("Aucun fournisseur trouvé dans cette catégorie.")
    st.stop()

# 3. Pondération AHP.
st.header("2. Pondération AHP")
st.caption(
    "Remplacez les poids proposés par les poids définitifs "
    "que vous avez calculés avec AHP."
)

active = {}
cols = st.columns(3)

for i, (criterion, default) in enumerate(DEFAULT_WEIGHTS.items()):
    with cols[i % 3]:
        active[criterion] = st.number_input(
            f"{criterion} — poids",
            min_value=0.0,
            max_value=1.0,
            value=float(default),
            step=0.01,
            format="%.4f",
            key=f"weight_{criterion}"
        )

try:
    weights = normalize_weights(active)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.write(
    "Poids normalisés :",
    " | ".join(
        f"{key}: {value * 100:.2f} %"
        for key, value in weights.items()
    )
)

# 4. Matrice TOPSIS.
st.header("3. Matrice de décision TOPSIS")
matrix, directions, used = build_matrix(subset)

mapping = pd.DataFrame([
    {
        "Critère": criterion,
        "Colonne utilisée": used[criterion],
        "Sens": (
            "À maximiser"
            if directions[criterion] == "benefit"
            else "À minimiser"
        ),
        "Poids (%)": round(weights[criterion] * 100, 2)
    }
    for criterion in DEFAULT_WEIGHTS
])

st.dataframe(mapping, use_container_width=True, hide_index=True)

with st.expander("Afficher la matrice de décision brute"):
    identifiers = subset[["supplier_id", "supplier_name"]].copy()
    st.dataframe(
        pd.concat([identifiers, matrix], axis=1),
        use_container_width=True,
        hide_index=True
    )

# 5. Calcul et affichage TOPSIS.
st.header("4. Classement des fournisseurs avec TOPSIS")

if st.button(
    "Calculer le classement TOPSIS",
    type="primary",
    use_container_width=True
):
    try:
        result_scores = topsis(matrix, weights, directions)

        result = subset[
            [
                c for c in [
                    "supplier_id",
                    "supplier_name",
                    "country",
                    "city",
                    "material_category"
                ]
                if c in subset.columns
            ]
        ].copy()

        result = result.join(result_scores)
        result = result.sort_values(
            "Score TOPSIS", ascending=False
        ).reset_index(drop=True)

        result.insert(0, "Rang", range(1, len(result) + 1))
        st.session_state["topsis_result"] = result
        st.session_state["topsis_category"] = category

    except Exception as error:
        st.error(f"Calcul TOPSIS impossible : {error}")

if (
    "topsis_result" in st.session_state
    and st.session_state.get("topsis_category") == category
):
    result = st.session_state["topsis_result"]
    st.subheader("Résultat du classement")

    best = result.iloc[0]
    st.success(
        f"Meilleur fournisseur : {best['supplier_name']} "
        f"— Score TOPSIS : {best['Score TOPSIS']:.4f}"
    )

    st.dataframe(
        result.style.format({
            "Score TOPSIS": "{:.4f}",
            "Distance idéale +": "{:.4f}",
            "Distance idéale -": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        result.set_index("supplier_name")["Score TOPSIS"]
    )

    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Télécharger le classement TOPSIS",
        csv,
        file_name="classement_TOPSIS_fournisseurs.csv",
        mime="text/csv"
    )

# 6. Machine Learning.
st.divider()
st.header("5. Intégration du Machine Learning")
st.write(
    "Le modèle Random Forest apprend à identifier les caractéristiques "
    "associées aux retards de livraison à partir des commandes historiques."
)
st.info(
    "Variable cible : is_late — 0 = sans retard, 1 = avec retard."
)
st.caption(
    "Le modèle est évalué sur des fournisseurs distincts "
    "de ceux utilisés pour son entraînement."
)

if st.button(
    "Entraîner le modèle Random Forest",
    type="primary",
    use_container_width=True
):
    try:
        with st.spinner("Entraînement du modèle en cours..."):
            ml_data, features = prepare_ml_data(orders, data)
            model, metrics, features = train_ml_model(ml_data, features)
            predictions = predict_supplier_risk(
                model, ml_data, features
            )

            st.session_state["ml_model"] = model
            st.session_state["ml_metrics"] = metrics
            st.session_state["ml_predictions"] = predictions
            st.session_state["ml_features"] = features
            st.session_state["ml_category"] = category

        st.success("Modèle entraîné avec succès !")

    except Exception as error:
        st.error(f"Impossible d'entraîner le modèle : {error}")

# 7. Affichage des résultats ML.
if "ml_metrics" in st.session_state:
    metrics = st.session_state["ml_metrics"]
    show_ml_metrics(metrics)
    show_confusion_matrix(metrics)

    if "ml_model" in st.session_state:
        show_feature_importance(st.session_state["ml_model"])

if "ml_predictions" in st.session_state:
    predictions = st.session_state["ml_predictions"]

    ml_result = subset[
        [
            c for c in ["supplier_id", "supplier_name", "country", "city"]
            if c in subset.columns
        ]
    ].merge(
        predictions,
        on="supplier_id",
        how="left"
    )

    ml_result = ml_result.sort_values(
        "Probabilité de retard (%)",
        ascending=False
    )

    show_supplier_predictions(ml_result)

    csv_ml = ml_result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Télécharger les prédictions ML",
        csv_ml,
        file_name="predictions_risque_retard.csv",
        mime="text/csv"
    )

# 8. Conclusion.
st.divider()
st.subheader("6. Synthèse de l'application")
st.markdown("""
- **AHP** : détermine l'importance de chaque critère.
- **TOPSIS** : classe les fournisseurs selon leurs performances multicritères.
- **Random Forest** : apprend à partir des commandes historiques pour estimer le risque de retard.
- **Résultat final** : une aide à la décision combinant classement multicritère et prédiction.
""")
