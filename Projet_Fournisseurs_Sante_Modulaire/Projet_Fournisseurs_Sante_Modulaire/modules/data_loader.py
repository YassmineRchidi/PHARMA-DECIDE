import pandas as pd
import streamlit as st
from io import BytesIO

@st.cache_data
def load_data(file_bytes):
    """Charge les feuilles Excel et construit une table fournisseur."""

    excel = pd.ExcelFile(BytesIO(file_bytes))

    suppliers = pd.read_excel(excel, sheet_name="Fournisseurs")
    quality = pd.read_excel(excel, sheet_name="Quality")
    risk = pd.read_excel(excel, sheet_name="Supplier_Risk")
    sustainability = pd.read_excel(excel, sheet_name="Sustainability")
    orders = pd.read_excel(excel, sheet_name="Orders")

    if "supplier_id" not in suppliers.columns:
        raise ValueError("La feuille Fournisseurs doit contenir supplier_id.")

    data = suppliers.copy()

    # Fusion des informations qualité, risque et durabilité.
    for table in (quality, risk, sustainability):
        if "supplier_id" not in table.columns:
            continue

        table = table.drop_duplicates("supplier_id")
        add_cols = [
            c for c in table.columns
            if c == "supplier_id" or c not in data.columns
        ]

        data = data.merge(
            table[add_cols],
            on="supplier_id",
            how="left"
        )

    # Agrégation des commandes pour disposer d'une ligne par fournisseur
    # dans la matrice TOPSIS.
    agg = {}
    for column in [
        "unit_price_clean",
        "unit_price",
        "freight_per_kg",
        "freight_cost_per_kg_clean",
        "delay_days_clean",
        "delay_days"
    ]:
        if column in orders.columns:
            agg[column] = "mean"

    if "supplier_id" in orders.columns and agg:
        order_data = orders.groupby(
            "supplier_id", as_index=False
        ).agg(agg)

        add_cols = [
            c for c in order_data.columns
            if c == "supplier_id" or c not in data.columns
        ]

        data = data.merge(
            order_data[add_cols],
            on="supplier_id",
            how="left"
        )

    return data, orders
