# Blood count classifier (Streamlit)

[![CI](https://github.com/mrrajamiaraj/blood-dieases-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/mrrajamiaraj/blood-dieases-predictor/actions/workflows/ci.yml)

The first version of my blood count project: a small Streamlit app around a saved Random Forest that sorts 14 Complete Blood Count values into nine categories.

**Development moved to [CSE-299-Anemia-Detection](https://github.com/mrrajamiaraj/CSE-299-Anemia-Detection),** which adds a FastAPI service, input validation and a web page. This repository stays as the simple demo.

> **Student project, not a medical device.** Do not use it to diagnose or treat anyone.

## Run it

You need Python 3.11 or 3.12.

```bash
git clone https://github.com/mrrajamiaraj/blood-dieases-predictor.git
cd blood-dieases-predictor
pip install -r requirements.txt
streamlit run app.py
```

White cells, lymphocyte and neutrophil counts, and platelets are entered in **10³/µL**. A platelet count of 250,000 is `250`.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit page |
| `predictor.py` | Loads the model and builds its input by feature name |
| `blood_disease_model.pkl` | Random Forest, 100 trees |
| `diagnosis_label_encoder.pkl` | Names of the nine categories |
| `tests/` | Checks on known patterns and on the page itself |

## Correction, December 2026

Earlier versions gave **wrong predictions**. The form collected values in one order and labelled them in another, so haemoglobin was read as white cells, and two counts were 1,000 times too large. Typical healthy values came out as leukemia. Values are now matched by name, and tests cover it.

## Limitations

The training data and notebook are not included, no scores were recorded for this model, and it has not been checked against patients from another source.

## Tests

```bash
pip install pytest
python -m pytest
```
