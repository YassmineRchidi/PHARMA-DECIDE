import pandas as pd

NUMERIC_FEATURES = [
    "unit_price_clean",
    "unit_price",
    "freight_per_kg",
    "freight_cost_per_kg_clean",
    "annual_capacity",
    "years_of_experience",
    "quality_score",
    "financial_risk",
    "delivery_risk",
    "geopolitical_risk",
    "dependency_risk",
    "disruption_frequency"
]

CATEGORICAL_FEATURES = [
    "material_category",
    "country",
    "city",
    "certification",
    "environmental_certification",
    "financial_stability"
]


def prepare_ml_data(orders, suppliers_data):
    """Prépare X et y pour prédire la variable is_late."""

    if "supplier_id" not in orders.columns:
        raise ValueError("supplier_id absent de la table Orders.")

    if "is_late" not in orders.columns:
        raise ValueError("La colonne is_late est absente de Orders.")

    # Éviter de réintroduire les moyennes de commandes dans les lignes
    # de commandes individuelles.
    order_columns = [
        "unit_price_clean",
        "unit_price",
        "freight_per_kg",
        "freight_cost_per_kg_clean",
        "delay_days_clean",
        "delay_days"
    ]

    info = suppliers_data.drop(
        columns=[
            c for c in order_columns if c in suppliers_data.columns
        ],
        errors="ignore"
    ).drop_duplicates("supplier_id")

    ml_data = orders.merge(info, on="supplier_id", how="left")

    # Conversion de la cible en 0 et 1.
    target_text = (
        ml_data["is_late"].astype(str).str.strip().str.lower()
    )

    target_map = {
        "true": 1, "false": 0,
        "yes": 1, "no": 0,
        "oui": 1, "non": 0,
        "late": 1, "on time": 0, "on_time": 0,
        "1": 1, "0": 0
    }

    numeric_target = pd.to_numeric(
        ml_data["is_late"], errors="coerce"
    )
    mapped_target = target_text.map(target_map)
    ml_data["is_late"] = numeric_target.fillna(mapped_target)

    ml_data = ml_data.dropna(subset=["is_late"]).copy()
    ml_data["is_late"] = ml_data["is_late"].astype(int)

    if not ml_data["is_late"].isin([0, 1]).all():
        raise ValueError("is_late doit contenir uniquement 0 et 1.")

    features = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if c in ml_data.columns
    ]

    if not features:
        raise ValueError("Aucune variable utilisable pour le ML.")

    for col in NUMERIC_FEATURES:
        if col in ml_data.columns:
            ml_data[col] = pd.to_numeric(
                ml_data[col], errors="coerce"
            )

    # Supprimer les variables complètement vides.
    features = [
        c for c in features if ml_data[c].notna().sum() > 0
    ]

    if not features:
        raise ValueError("Toutes les variables explicatives sont vides.")

    return ml_data, features
