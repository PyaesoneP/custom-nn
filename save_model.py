"""
Save and load trained CNN model (parameters + architecture).

Usage:
    1. Train your model in the notebook.
    2. Add this cell at the end:

        from save_model import save_model
        save_model(parameters, architecture)
"""

import json
from pathlib import Path

import numpy as np

MODEL_PATH = "model/parameters.npz"
_ARCHITECTURE_KEY = "__architecture__"


def save_model(parameters, architecture, path=MODEL_PATH):
    """Save parameters and architecture as plain arrays plus JSON (no pickle)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **parameters, **{_ARCHITECTURE_KEY: np.array(json.dumps(architecture))}
    )
    print(f"Model saved to {path}")
    _print_params(parameters)


def load_model(path=MODEL_PATH):
    """
    Load a model. Unlike a pickle, the file cannot run code when opened.

    Returns
    -------
    parameters : dict
    architecture : list of layer-spec dicts
    """
    with np.load(path, allow_pickle=False) as data:
        if _ARCHITECTURE_KEY not in data:
            raise RuntimeError(f"{path} has no architecture. Re-save it with save_model().")
        architecture = json.loads(data[_ARCHITECTURE_KEY].item())
        parameters = {k: data[k] for k in data.files if k != _ARCHITECTURE_KEY}
    return parameters, architecture


def _print_params(parameters):
    """Print model parameter summary."""
    trainable = {k: v for k, v in sorted(parameters.items())}
    total = sum(v.size for v in trainable.values())
    print(f"Trainable parameters: {total:,}")
    for key in sorted(parameters.keys()):
        print(f"  {key:12s}  {str(parameters[key].shape):20s}")


if __name__ == "__main__":
    try:
        params, arch = load_model()
        print("Model loaded successfully!")
        _print_params(params)
    except FileNotFoundError:
        print("No saved model found. Train the model first.")
