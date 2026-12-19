import pandas as pd
import numpy as np

# ============================================================
# TOPSIS : classement des fournisseurs par categorie de materiel
# Base : Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx
# ============================================================

FICHIER_EXCEL = "Base_relationnelle_complete_v4_5_tables_120_fournisseurs.xlsx"

# IMPORTANT : remplacez ces poids par VOS poids finaux calcules avec AHP.
# L'ordre doit correspondre aux criteres ci-dessous.
POIDS_AHP = {
    "Qualite": 0.25,
    "Livraison": 0.25,
    "Risque": 0.18,
    "Prix": 0.17,
    "Transport": 0.10,
    "Capacite": 0.05,
}

# Sens des criteres :
# benefit = plus grand est meilleur ; cost = plus petit est meilleur.
SENS = {
    "Qualite": "benefit",
    "Livraison": "benefit",
    "Risque": "cost",
    "Prix": "cost",
    "Transport": "cost",
    "Capacite": "benefit",
}


def charger_donnees(fichier):
    """Charge les tables et les rassemble par supplier_id."""
    fournisseurs = pd.read_excel(fichier, sheet_name="Fournisseurs")
    qualite = pd.read_excel(fichier, sheet_name="Quality")
    risque = pd.read_excel(fichier, sheet_name="Supplier_Risk")
    commandes = pd.read_excel(fichier, sheet_name="Orders")
    durabilite = pd.read_excel(fichier, sheet_name="Sustainability")

    # Indicateurs moyens calcules a partir des commandes de chaque fournisseur.
    agg = {}
    for col in ["unit_price_clean", "freight_per_kg", "delay_days_clean"]:
        if col in commandes.columns:
            agg[col] = "mean"

    if "supplier_id" not in commandes.columns:
        raise ValueError("La table Orders ne contient pas supplier_id.")

    commandes_agg = commandes.groupby("supplier_id", as_index=False).agg(agg) if agg else None

    data = fournisseurs.merge(qualite, on="supplier_id", how="left")
    data = data.merge(risque, on="supplier_id", how="left")
    data = data.merge(durabilite, on="supplier_id", how="left")
    if commandes_agg is not None:
        data = data.merge(commandes_agg, on="supplier_id", how="left")

    return data


def choisir_colonne(df, possibilites):
    for col in possibilites:
        if col in df.columns:
            return col
    return None


def construire_matrice(df):
    """Construit les six criteres avec les colonnes disponibles dans la base."""
    # Livraison : taux de livraison a temps si disponible.
    col_livraison = choisir_colonne(
        df, ["on_time_delivery_rate_pct_observed"]
    )
    if col_livraison:
        livraison = pd.to_numeric(df[col_livraison], errors="coerce")
        sens_livraison = "benefit"
        nom_livraison = col_livraison
    else:
        col_livraison = choisir_colonne(df, ["delay_days_clean", "delay_days"])
        if col_livraison:
            livraison = pd.to_numeric(df[col_livraison], errors="coerce")
            sens_livraison = "cost"
            nom_livraison = col_livraison
        else:
            livraison = pd.Series(np.nan, index=df.index)
            sens_livraison = "benefit"
            nom_livraison = "indisponible"

    # Les autres indicateurs sont relies aux colonnes de la base.
    colonnes = {
        "Qualite": (["quality_score"], "benefit"),
        "Risque": (["risk_global_composite"], "cost"),
        "Prix": (["unit_price_clean", "unit_price"], "cost"),
        "Transport": (["freight_cost_per_kg_clean",
                       "freight_cost_per_kg_usd_observed",
                       "freight_per_kg"], "cost"),
        "Capacite": (["annual_capacity"], "benefit"),
    }

    matrice = pd.DataFrame(index=df.index)
    sources = {"Livraison": nom_livraison}
    matrice["Livraison"] = livraison

    for critere, (candidats, sens) in colonnes.items():
        col = choisir_colonne(df, candidats)
        sources[critere] = col or "indisponible"
        if col:
            matrice[critere] = pd.to_numeric(df[col], errors="coerce")
        else:
            matrice[critere] = np.nan

    # Si risk_global_composite est absent, moyenne des sous-risques disponibles.
    if matrice["Risque"].isna().all():
        sous_risques = [
            c for c in ["financial_risk", "delivery_risk",
                        "geopolitical_risk", "dependency_risk",
                        "disruption_frequency"] if c in df.columns
        ]
        if sous_risques:
            matrice["Risque"] = df[sous_risques].apply(
                pd.to_numeric, errors="coerce"
            ).mean(axis=1)
            sources["Risque"] = "moyenne des sous-risques"

    sens_criteres = {
        "Qualite": "benefit",
        "Livraison": sens_livraison,
        "Risque": "cost",
        "Prix": "cost",
        "Transport": "cost",
        "Capacite": "benefit",
    }
    return matrice, sens_criteres, sources


def calculer_topsis(matrice, poids, sens):
    """TOPSIS vectoriel avec normalisation, pondération et distances."""
    criteres = list(poids.keys())
    X = matrice[criteres].copy()

    # Remplacer les valeurs manquantes par la mediane de chaque critere.
    for col in criteres:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        if X[col].notna().sum() == 0:
            raise ValueError(
                f"Aucune donnee disponible pour le critere {col}. "
                "Retirez-le ou fournissez une colonne adaptee."
            )
        X[col] = X[col].fillna(X[col].median())

    # Normalisation vectorielle.
    denominateurs = np.sqrt((X ** 2).sum(axis=0))
    denominateurs = denominateurs.replace(0, 1)
    R = X / denominateurs

    # Pondération avec les poids AHP.
    V = R.copy()
    for col in criteres:
        V[col] = R[col] * poids[col]

    # Solutions ideales positive et negative selon le sens du critere.
    ideal_plus = {}
    ideal_moins = {}
    for col in criteres:
        if sens[col] == "benefit":
            ideal_plus[col] = V[col].max()
            ideal_moins[col] = V[col].min()
        else:
            ideal_plus[col] = V[col].min()
            ideal_moins[col] = V[col].max()

    d_plus = np.sqrt(((V - pd.Series(ideal_plus)) ** 2).sum(axis=1))
    d_moins = np.sqrt(((V - pd.Series(ideal_moins)) ** 2).sum(axis=1))

    denom = d_plus + d_moins
    score = np.where(denom == 0, 0.5, d_moins / denom)

    resultat = pd.DataFrame({
        "Distance_ideale_positive": d_plus,
        "Distance_ideale_negative": d_moins,
        "Score_TOPSIS": score,
    }, index=matrice.index)

    return resultat


def main():
    print("\n=== CLASSEMENT TOPSIS DES FOURNISSEURS ===")

    # Verification et normalisation des poids.
    total = sum(POIDS_AHP.values())
    if total <= 0:
        raise ValueError("La somme des poids AHP doit etre positive.")
    poids = {k: v / total for k, v in POIDS_AHP.items()}

    data = charger_donnees(FICHIER_EXCEL)

    if "material_category" not in data.columns:
        raise ValueError("La colonne material_category est absente.")

    categories = sorted({
        element.strip()
        for valeur in data["material_category"].dropna().astype(str)
        for element in valeur.split(";")
        if element.strip()
    })

    print("\nCategories disponibles :")
    for i, cat in enumerate(categories, start=1):
        print(f"{i}. {cat}")

    choix = input("\nSaisir le numero de la categorie : ").strip()
    if not choix.isdigit() or not (1 <= int(choix) <= len(categories)):
        raise ValueError("Numero de categorie invalide.")

    categorie = categories[int(choix) - 1]

    masque = data["material_category"].fillna("").apply(
        lambda valeur: categorie in [
            x.strip() for x in str(valeur).split(";")
        ]
    )
    fournisseurs = data.loc[masque].copy()

    if fournisseurs.empty:
        print("Aucun fournisseur pour cette categorie.")
        return

    matrice, sens, sources = construire_matrice(fournisseurs)

    print("\nColonnes utilisees :")
    for critere, colonne in sources.items():
        print(f"- {critere}: {colonne}")

    # Le sens livraison peut etre derive des donnees : on le conserve.
    resultat_topsis = calculer_topsis(matrice, poids, sens)

    resultat = fournisseurs[
        [c for c in ["supplier_id", "supplier_name", "country",
                     "material_category"] if c in fournisseurs.columns]
    ].copy()
    resultat = resultat.join(resultat_topsis)
    resultat = resultat.sort_values("Score_TOPSIS", ascending=False)
    resultat.insert(0, "Rang", range(1, len(resultat) + 1))

    print(f"\nClassement pour la categorie : {categorie}")
    print(resultat.to_string(index=False))

    nom_fichier = "classement_TOPSIS_" + str(int(choix)) + ".csv"
    resultat.to_csv(nom_fichier, index=False, encoding="utf-8-sig")
    print(f"\nClassement enregistre dans : {nom_fichier}")


if __name__ == "__main__":
    main()
