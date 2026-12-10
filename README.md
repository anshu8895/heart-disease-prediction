# Heart Disease Prediction

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://heart-disease-prediction-anshu8895.streamlit.app/)

**Live demo:** https://heart-disease-prediction-anshu8895.streamlit.app/

A beginner-friendly machine learning project that predicts whether a patient has heart disease from 13 clinical features.

- **Analysis and model:** [`Heart risk prediction.ipynb`](Heart%20risk%20prediction.ipynb)
- **Interactive app:** [`app.py`](app.py), a Streamlit interface for trying the model

## Streamlit app

**[Try it live](https://heart-disease-prediction-anshu8895.streamlit.app/).** Enter a patient's details and get the model's calibrated heart disease risk, along with the decision at the chosen threshold.

- **Threshold slider:** move it to see how recall and false alarms change. A hospital would pick the threshold based on its cardiology capacity. The default (0.24) is the F2-tuned threshold of the saved model.
- **Trade-off chart and table:** recall and false alarm rate at every threshold, based on out-of-fold predictions for all 180 patients.
- Inputs are limited to valid values, and nothing you enter is stored.

![Streamlit app](images/app_screenshot.png)

*Educational project, not medical advice.*

**Why the app might show "This app has gone to sleep":** it is hosted on the free Streamlit Community Cloud, which puts apps to sleep after 12 hours without visitors. A scheduled GitHub Action ([`keep-alive.yml`](.github/workflows/keep-alive.yml)) opens the app every 6 hours to keep it awake. If you still see the sleep page, click **"Yes, get this app back up!"** and wait about 30 seconds.

## What the notebook covers

1. **Data analysis (EDA):** distributions, outliers, disease rate per category, correlations, and written observations after every plot.
2. **Model building:** 7 models compared with repeated stratified cross-validation (5 folds × 3 repeats), then tuned with `RandomizedSearchCV` on ROC-AUC.
3. **Calibration and threshold tuning:** the final model is calibrated, and its decision threshold is chosen with cross-validation on training data to favour recall (F2 score).
4. **Fairness and monitoring:** performance by sex and age group, plus a with/without-`sex` experiment and a monitoring plan.
5. **Reports:** model comparison, challenges faced, and recommendations for the hospital.

## Dataset

180 patients, 13 features (age, sex, chest pain type, resting blood pressure, cholesterol, max heart rate, thallium stress test result, and others), and a binary target `heart_disease_present`.

- `Data/values.csv`: patient features
- `Data/labels.csv`: target

## Results

The selected model is **Logistic Regression** (`C=0.1`) with sigmoid calibration and an F2-tuned threshold. It was chosen over Random Forest with the one-standard-error rule: the scores are within CV noise, and Logistic Regression is simpler and overfits less.

| Metric | Value |
| :--- | :--- |
| CV ROC-AUC (repeated stratified CV) | 0.878 ± 0.056 |
| Out-of-fold recall at the tuned threshold (training data) | 61 of 64 sick patients (0.95) |
| Out-of-fold false alarm rate | 47 of 80 healthy patients (0.59) |
| Test recall (36-patient locked test set) | 16 of 16 (95% interval about 0.81 to 1.00) |
| Test ROC-AUC | 0.959 (probably optimistic, because the test set is small) |

The model favours recall: it is meant as a **screening aid**, so it flags many healthy patients for an extra check-up rather than miss a sick one. The notebook shows how the trade-off changes at other thresholds.

**Limitations:** the dataset is very small (180 patients, only 56 women), so the results should be validated on more data before any real clinical use.

## Key plots

**Categorical features vs heart disease:** thallium test result (`reversible_defect`), asymptomatic chest pain (type 4), more blocked vessels and exercise-induced angina show the highest disease rates.

![Categorical features by heart disease](images/categorical_vs_target.png)

**Numerical features vs heart disease:** patients with heart disease reach a lower max heart rate (median 142 vs 160 bpm) and have higher ST depression (`oldpeak`). Blood pressure and cholesterol barely differ.

![Numerical features by heart disease](images/numerical_vs_target.png)

**Threshold tuning:** the threshold that maximises the recall-weighted F2 score in cross-validation is 0.19, well below the default 0.50.

![Threshold tuning](images/threshold_tuning.png)

**Locked test set (36 patients):** all 16 heart disease patients caught, at the cost of 11 false alarms among 20 healthy patients.

![Confusion matrix and ROC curve](images/confusion_matrix_roc.png)

**What drives the prediction:** Logistic Regression coefficients. Red bars raise the risk, green bars lower it.

![Logistic Regression coefficients](images/coefficients.png)

## How to run

```bash
git clone https://github.com/anshu8895/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt

# Open the notebook
jupyter notebook "Heart risk prediction.ipynb"

# Or start the app (opens in your browser at http://localhost:8501)
streamlit run app.py
```

The trained model (`heart_disease_model.joblib`) is included, so the app works straight away. Running the whole notebook recreates it.

Tested with Python 3.13, scikit-learn 1.7.2, xgboost 3.4.1 and Streamlit 1.51 (see `requirements.txt`). Keep scikit-learn at 1.7.2, because the saved model is loaded with the version it was created with.

## Deploy the app (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **Create app** and choose this repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, select **Python 3.13**.
4. Click **Deploy**. The app gets a public link.

This repository's app is deployed at https://heart-disease-prediction-anshu8895.streamlit.app/. Every push to `main` redeploys it automatically.
