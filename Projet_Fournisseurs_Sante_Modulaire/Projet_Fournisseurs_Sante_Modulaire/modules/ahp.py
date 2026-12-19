# Poids des critères calculés avec AHP.
# Remplacez ces valeurs par vos poids définitifs.
DEFAULT_WEIGHTS = {
    "Qualité": 0.25,
    "Livraison": 0.25,
    "Risque": 0.18,
    "Prix": 0.17,
    "Transport": 0.10,
    "Capacité": 0.05
}

def normalize_weights(weights):
    """Normalise les poids pour que leur somme soit égale à 1."""
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("La somme des poids doit être supérieure à zéro.")
    return {key: value / total for key, value in weights.items()}
