import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import config


def list_saved_models(model_dir: str | Path | None = None) -> list[Path]:
    """Return available versioned model directories, newest first."""
    base_dir = Path(model_dir or config.MODEL_DIR)
    if not base_dir.exists():
        return []

    packages = [
        p for p in base_dir.iterdir()
        if p.is_dir() and (p / "best_model.pkl").exists() and (p / "preprocessor.pkl").exists()
    ]
    return sorted(packages, key=lambda p: p.name, reverse=True)


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve an explicit version folder or pick the latest saved model package."""
    if model_dir is not None:
        resolved = Path(model_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"Model directory not found: {resolved}")
        return resolved

    packages = list_saved_models()
    if not packages:
        raise FileNotFoundError(f"No saved model packages found in {config.MODEL_DIR}")
    return packages[0]


def load_model_package(model_dir: str | Path | None = None) -> dict[str, Any]:
    """Load model, preprocessor, and feature metadata from a saved version folder."""
    package_dir = resolve_model_dir(model_dir)

    model_path = package_dir / "best_model.pkl"
    preprocessor_path = package_dir / "preprocessor.pkl"
    card_path = package_dir / "model_card.json"

    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(f"Incomplete model package in {package_dir}")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    model_card: dict[str, Any] = {}
    if card_path.exists():
        with card_path.open("r", encoding="utf-8") as f:
            model_card = json.load(f)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "model_card": model_card,
        "model_dir": str(package_dir),
    }


def predict_single_row(
    row: dict[str, Any],
    model_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Run preprocessing and prediction for a single feature dictionary."""
    if not isinstance(row, dict) or not row:
        raise ValueError("Provide a non-empty dictionary of feature values.")

    package = load_model_package(model_dir)
    model = package["model"]
    preprocessor = package["preprocessor"]
    card = package["model_card"]

    feature_names = card.get("data_info", {}).get("feature_names")
    target_col = card.get("target", "prediction")
    problem_type = card.get("problem_type")

    df = pd.DataFrame([row])
    if feature_names:
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        df = df[feature_names]

    X_processed = preprocessor.transform(df)
    prediction = model.predict(X_processed)

    # Load the label encoder, if this model was saved with one
    encoder = None
    encoder_path = Path(package["model_dir"]) / "label_encoder.joblib"
    if encoder_path.exists():
        encoder = joblib.load(encoder_path)
        prediction = encoder.inverse_transform(prediction)

    output_col = (
        f"predicted_{target_col}"
        if not str(target_col).startswith("predicted_")
        else str(target_col)
    )
    result = df.copy()
    result[output_col] = prediction

    if problem_type == "classification" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_processed)
        classes = model.classes_
        if encoder is not None:
            classes = encoder.inverse_transform(classes)

        if len(classes) == 2:
            result[f"prob_{classes[1]}"] = proba[:, 1]
        else:
            for idx, cls in enumerate(classes):
                result[f"prob_{cls}"] = proba[:, idx]

    return result


# Alias so app.py imports stay compatible if you pass a dict
def predict_with_package(
    data: dict[str, Any],
    model_dir: str | Path | None = None,
) -> pd.DataFrame:
    return predict_single_row(data, model_dir=model_dir)