import numpy as np
import pandas as pd

from modules.ml_preparation import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def predict_supplier_risk(model, ml_data, features):
    """Calcule une probabilité estimée de retard par fournisseur."""

    profiles = []

    for supplier_id, group in ml_data.groupby("supplier_id"):
        profile = {"supplier_id": supplier_id}

        for col in features:
            if col in NUMERIC_FEATURES:
                profile[col] = pd.to_numeric(
                    group[col], errors="coerce"
                ).median()
            else:
                modes = group[col].dropna().mode()
                profile[col] = (
                    modes.iloc[0] if not modes.empty else "Inconnu"
                )

        profiles.append(profile)

    profile_df = pd.DataFrame(profiles)
    X_profiles = profile_df[features].copy()

    for col in features:
        if col in CATEGORICAL_FEATURES:
            X_profiles[col] = (
                X_profiles[col]
                .astype("string")
                .fillna("Inconnu")
                .astype(str)
            )

    profile_df["Probabilité de retard (%)"] = (
        model.predict_proba(X_profiles)[:, 1] * 100
    )

    profile_df["Risque prédit"] = np.where(
        profile_df["Probabilité de retard (%)"] >= 50,
        "Élevé",
        "Faible"
    )

    return profile_df
