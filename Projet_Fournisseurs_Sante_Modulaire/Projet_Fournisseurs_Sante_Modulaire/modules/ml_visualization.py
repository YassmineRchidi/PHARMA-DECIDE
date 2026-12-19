import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


def show_ml_metrics(metrics):
    """Affiche les indicateurs principaux du modèle."""

    st.subheader("5.1 Évaluation du modèle")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f} %")
    col2.metric("AUC", f"{metrics['AUC']:.4f}")
    col3.metric("Commandes testées", metrics["Taille_test"])

    st.write("**Rapport de classification**")
    report = pd.DataFrame(metrics["Rapport"]).transpose()
    st.dataframe(report.round(3), use_container_width=True)


def show_confusion_matrix(metrics):
    """Affiche la matrice de confusion sous forme de tableau et de graphique."""

    st.write("**Matrice de confusion**")

    cm = metrics["Matrice"]
    cm_df = pd.DataFrame(
        cm,
        index=["Réel : sans retard", "Réel : avec retard"],
        columns=["Prédit : sans retard", "Prédit : avec retard"]
    )
    st.dataframe(cm_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Sans retard", "Avec retard"],
        yticklabels=["Sans retard", "Avec retard"],
        ax=ax
    )
    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Valeurs réelles")
    ax.set_title("Matrice de confusion")
    st.pyplot(fig)
    plt.close(fig)


def show_feature_importance(model):
    """Affiche les dix variables les plus importantes du Random Forest."""

    st.write("**Importance des caractéristiques**")

    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]

    names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Variable": names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Variable",
        ax=ax
    )
    ax.set_title("Top 10 des variables importantes")
    st.pyplot(fig)
    plt.close(fig)


def show_supplier_predictions(ml_result):
    """Affiche le tableau et le graphique des probabilités de retard."""

    st.subheader("5.2 Prédiction du risque de retard")

    st.dataframe(
        ml_result.style.format({
            "Probabilité de retard (%)": "{:.2f} %"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.write("**Probabilité de retard par fournisseur**")

    chart_data = (
        ml_result.dropna(subset=["Probabilité de retard (%)"])
        .sort_values("Probabilité de retard (%)", ascending=False)
        .set_index("supplier_name")["Probabilité de retard (%)"]
    )

    st.bar_chart(chart_data)
