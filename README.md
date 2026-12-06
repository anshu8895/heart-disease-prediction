# Heart Disease Prediction

A beginner-friendly machine learning project that predicts whether a patient has heart disease from 13 clinical features. Built as the DataMites capstone project **PRCP-1016**.

Everything is in one notebook: [`Heart risk prediction.ipynb`](Heart%20risk%20prediction.ipynb)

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

## How to run

```bash
git clone https://github.com/anshu8895/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
jupyter notebook "Heart risk prediction.ipynb"
```

Running the whole notebook also saves the final model as `heart_disease_model.joblib`.

Tested with Python 3.13, scikit-learn 1.7.2 and xgboost 3.4.1 (see `requirements.txt`).
