import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictor import FIELDS, load, predict  # noqa: E402

model, encoder = load()
TYPICAL = {name: field[4] for name, field in FIELDS.items()}


def top(**changes):
    return predict(model, encoder, {**TYPICAL, **changes}).index[0]


def test_form_covers_every_model_feature():
    assert set(FIELDS) == set(model.feature_names_in_)


def test_typical_values_are_classified_as_healthy():
    # Regression: columns were mislabelled, so healthy values came out as leukemia.
    assert top() == "Healthy"


def test_low_haemoglobin_with_small_cells_is_iron_deficiency():
    assert top(HGB=8.5, HCT=28, RBC=3.9, MCV=68, MCH=21, MCHC=29) == "Iron deficiency anemia"


def test_low_platelets_are_thrombocytopenia():
    assert top(PLT=40, PCT=0.05) == "Thrombocytopenia"


def test_order_of_the_values_does_not_matter():
    reordered = dict(reversed(TYPICAL.items()))
    assert predict(model, encoder, reordered).equals(predict(model, encoder, TYPICAL))


def test_missing_value_is_reported_by_name():
    with pytest.raises(ValueError, match="HGB"):
        predict(model, encoder, {k: v for k, v in TYPICAL.items() if k != "HGB"})


def test_app_runs_and_shows_a_result():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value == "Healthy"
