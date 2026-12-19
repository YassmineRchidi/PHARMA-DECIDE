from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from modules.ml_preparation import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def train_ml_model(ml_data, features):
    """Entraîne Random Forest et évalue ses performances."""

    X = ml_data[features].copy()
    y = ml_data["is_late"].copy()

    numeric_cols = [
        c for c in features if c in NUMERIC_FEATURES
    ]
    categorical_cols = [
        c for c in features if c in CATEGORICAL_FEATURES
    ]

    for col in categorical_cols:
        X[col] = (
            X[col].astype("string").fillna("Inconnu").astype(str)
        )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2
        ))
    ])

    if "supplier_id" not in ml_data.columns:
        raise ValueError("supplier_id est nécessaire pour séparer les données.")

    groups = ml_data["supplier_id"]

    if groups.nunique() < 5:
        raise ValueError(
            "Il faut au moins 5 fournisseurs distincts pour effectuer "
            "une séparation fiable."
        )

    if y.nunique() < 2:
        raise ValueError(
            "is_late doit contenir les deux classes : 0 et 1."
        )

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=0.20,
        random_state=42
    )

    selected_split = None

    for train_idx, test_idx in splitter.split(X, y, groups):
        if (
            y.iloc[train_idx].nunique() == 2
            and y.iloc[test_idx].nunique() == 2
        ):
            selected_split = (train_idx, test_idx)
            break

    if selected_split is None:
        raise ValueError(
            "Impossible de créer un ensemble d'entraînement et de test "
            "contenant les deux classes. Vérifiez les retards par fournisseur."
        )

    train_idx, test_idx = selected_split
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "AUC": roc_auc_score(y_test, probabilities),
        "Rapport": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Sans retard", "Avec retard"],
            output_dict=True,
            zero_division=0
        ),
        "Matrice": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ),
        "Taille_train": len(X_train),
        "Taille_test": len(X_test)
    }

    return model, metrics, features
