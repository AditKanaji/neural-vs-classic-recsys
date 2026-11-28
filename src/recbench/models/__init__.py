"""Model registry. Every model implements fit(X_train) and score(X_in) -> dense scores."""
from .als import ALS
from .popularity import Popularity

MODELS = {"popularity": Popularity, "als": ALS}


def build_model(name: str, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name](**params)
