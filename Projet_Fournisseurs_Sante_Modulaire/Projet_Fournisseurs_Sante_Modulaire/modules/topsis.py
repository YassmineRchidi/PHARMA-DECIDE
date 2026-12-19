import numpy as np
import pandas as pd

def first_col(df, names):
    """Retourne le premier nom de colonne présent dans le DataFrame."""
    return next((c for c in names if c in df.columns), None)


def build_matrix(df):
    """Construit la matrice de décision TOPSIS."""

    columns = {
        "Qualité": (["quality_score"], "benefit"),
        "Livraison": (["on_time_delivery_rate_pct_observed"], "benefit"),
        "Risque": (["risk_global_composite"], "cost"),
        "Prix": (["unit_price_clean", "unit_price"], "cost"),
        "Transport": (
            [
                "freight_cost_per_kg_clean",
                "freight_cost_per_kg_usd_observed",
                "freight_per_kg"
            ],
            "cost"
        ),
        "Capacité": (["annual_capacity"], "benefit")
    }

    matrix = pd.DataFrame(index=df.index)
    directions = {}
    used = {}

    for criterion, (candidates, direction) in columns.items():
        col = first_col(df, candidates)

        if criterion == "Livraison" and col is None:
            col = first_col(df, ["delay_days_clean", "delay_days"])
            direction = "cost"

        if col is not None:
            matrix[criterion] = pd.to_numeric(
                df[col], errors="coerce"
            )
            used[criterion] = col

        elif criterion == "Risque":
            risk_cols = [
                c for c in [
                    "financial_risk",
                    "delivery_risk",
                    "geopolitical_risk",
                    "dependency_risk",
                    "disruption_frequency"
                ]
                if c in df.columns
            ]

            if risk_cols:
                matrix[criterion] = df[risk_cols].apply(
                    pd.to_numeric, errors="coerce"
                ).mean(axis=1)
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
    """Calcule les distances idéales et le score TOPSIS."""

    x = matrix.copy()

    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")

        if x[col].notna().sum() == 0:
            raise ValueError(
                f"Aucune donnée disponible pour le critère {col}."
            )

        x[col] = x[col].fillna(x[col].median())

    # Normalisation vectorielle.
    denominator = np.sqrt((x ** 2).sum(axis=0)).replace(0, 1)
    normalized = x / denominator

    # Pondération.
    weighted = normalized.copy()
    for col in weighted.columns:
        weighted[col] *= weights[col]

    ideal_best = {}
    ideal_worst = {}

    for col in weighted.columns:
        if directions[col] == "benefit":
            ideal_best[col] = weighted[col].max()
            ideal_worst[col] = weighted[col].min()
        else:
            ideal_best[col] = weighted[col].min()
            ideal_worst[col] = weighted[col].max()

    d_best = np.sqrt(
        ((weighted - pd.Series(ideal_best)) ** 2).sum(axis=1)
    )
    d_worst = np.sqrt(
        ((weighted - pd.Series(ideal_worst)) ** 2).sum(axis=1)
    )

    total = d_best + d_worst
    score = np.where(total == 0, 0.5, d_worst / total)

    return pd.DataFrame({
        "Distance idéale +": d_best,
        "Distance idéale -": d_worst,
        "Score TOPSIS": score
    }, index=matrix.index)
