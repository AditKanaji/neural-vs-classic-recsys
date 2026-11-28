"""Model registry. Every model implements fit(X_train) and score(X_in) -> dense scores.

Mult-VAE needs PyTorch; it is imported only when requested, so the classic models
still work in an environment without PyTorch.
"""


def _popularity():
    from .popularity import Popularity
    return Popularity


def _als():
    from .als import ALS
    return ALS


def _multvae():
    from .multvae import MultVAE
    return MultVAE


MODELS = {"popularity": _popularity, "als": _als, "multvae": _multvae}


def get_model_class(name: str):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]()


def build_model(name: str, **params):
    return get_model_class(name)(**params)


def fit_model(model, data):
    """Fit a model. Models that use validation users during training (for early stopping
    and picking the best epoch, like Mult-VAE) also receive the validation split."""
    if getattr(model, "uses_validation", False):
        return model.fit(data.X_train, data.X_val_in, data.X_val_out)
    return model.fit(data.X_train)


def load_model(name: str, path):
    return get_model_class(name).load(path)
