"""Loads the saved model and turns named blood values into a prediction."""

from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent

# name: (label, unit, lowest, highest, starting value, step)
FIELDS = {
    "HGB": ("Haemoglobin", "g/dL", 2.0, 25.0, 14.5, 0.1),
    "HCT": ("Haematocrit", "%", 5.0, 75.0, 43.0, 0.1),
    "RBC": ("Red blood cells", "10⁶/µL", 0.5, 10.0, 4.9, 0.01),
    "MCV": ("Mean cell volume", "fL", 40.0, 150.0, 88.0, 0.1),
    "MCH": ("Mean cell haemoglobin", "pg", 10.0, 50.0, 29.5, 0.1),
    "MCHC": ("Mean cell haemoglobin concentration", "g/dL", 20.0, 40.0, 33.5, 0.1),
    "WBC": ("White blood cells", "10³/µL", 0.1, 200.0, 7.0, 0.1),
    "LYMn": ("Lymphocyte count", "10³/µL", 0.0, 100.0, 2.1, 0.1),
    "LYMp": ("Lymphocytes", "%", 0.0, 100.0, 30.0, 0.1),
    "NEUTn": ("Neutrophil count", "10³/µL", 0.0, 100.0, 4.3, 0.1),
    "NEUTp": ("Neutrophils", "%", 0.0, 100.0, 62.0, 0.1),
    "PLT": ("Platelets", "10³/µL", 1.0, 2000.0, 250.0, 1.0),
    "PCT": ("Plateletcrit", "%", 0.0, 2.0, 0.25, 0.01),
    "PDW": ("Platelet distribution width", "", 5.0, 30.0, 14.0, 0.1),
}


def load():
    model = joblib.load(HERE / "blood_disease_model.pkl")
    encoder = joblib.load(HERE / "diagnosis_label_encoder.pkl")
    return model, encoder


def predict(model, encoder, values: Mapping[str, float]) -> pd.Series:
    """Return the share for every class, highest first.

    The row is built from the feature names stored in the model, so the order in which the
    form collects the values can never put a number in the wrong column.
    """
    features = list(model.feature_names_in_)
    missing = [name for name in features if name not in values]
    if missing:
        raise ValueError(f"Missing values: {', '.join(missing)}")
    row = pd.DataFrame([{name: float(values[name]) for name in features}], columns=features)
    shares = pd.Series(model.predict_proba(row)[0], index=encoder.classes_, name="Share of trees")
    return shares.sort_values(ascending=False)
