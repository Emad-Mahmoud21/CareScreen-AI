# 🏥 CareScreen AI — Hospital AI Decision-Support System

> **Graduation Project (AI part)** — AI Diploma, Instant Software Solutions.
> Data-analysis part: [Hospital-CaseMix-Revenue-PowerBI](https://github.com/Emad-Mahmoud21/Hospital-CaseMix-Revenue-PowerBI)

An authenticated **Streamlit** web app that helps hospital staff prioritise patients, with two AI modules:

| Module | Problem | Approach |
|---|---|---|
| **Tab 1 — Vital-Signs Risk Screening** | Help a nurse decide at the bedside if a patient needs a doctor now | Classifier on 4 routine vitals (HR, RESP, SpO₂, TEMP) + **SHAP** explanation of the vital driving each flag |
| **Tab 2 — Breast Cancer Detection** | Help radiology decide which mammogram to read first | **EfficientNet-B0 (PyTorch)** priority score + **Grad-CAM** heat-map showing where the model looked |

## Results
**Tab 1 — vital signs** (test set, 1,611 readings)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.969 | 0.980 | 0.996 |
| Random Forest | 0.995 | 0.997 | 1.000 |
| XGBoost | 0.995 | 0.997 | 1.000 |

**Tab 2 — mammograms** (highly imbalanced, ~2% cancer) — test **ROC-AUC 0.83**, PR-AUC 0.30 (breast-level).
Accuracy is not used as the main metric: predicting "normal" for everything already scores 98%. The app instead lets the hospital pick an operating threshold (e.g. reviewing ~1 exam in 10 first catches about half of the cancers).

## Features
- Login / sign-up with salted password hashing and a SQLite user store
- Per-prediction explanations (SHAP for vitals, Grad-CAM for images)
- Adjustable decision threshold, example inputs, clear clinical disclaimer

## Tech stack
Python · Pandas · scikit-learn · XGBoost · SHAP · PyTorch · torchvision · OpenCV · Plotly · Streamlit · SQLite

## Repository
```
app.py                     # Streamlit app (both tabs + auth)
notebooks/                 # data prep, training, evaluation
vital_signs_model.pkl      # trained Tab-1 model
breast_cancer_model.pt     # trained Tab-2 model
data/                      # vital-signs dataset
docs/                      # PRD + presentation slides
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data
- [Human Vital Signs Dataset (Kaggle)](https://www.kaggle.com/datasets/engrarri21/human-vital-signs)
- [RSNA Breast Cancer Detection — ROI images (Kaggle)](https://www.kaggle.com/datasets/remekkinas/rsna-breast-cancer-detection-poi-images)

> ⚠️ Decision-support prototype only — not a certified diagnostic device.

---
**Author:** Emad Mahmoud · [LinkedIn](https://www.linkedin.com/in/emad-mahmoud-09ab0a28a) · [GitHub](https://github.com/Emad-Mahmoud21)
