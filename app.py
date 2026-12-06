"""Streamlit app for the heart disease prediction model.

Run with:  streamlit run app.py
The model file (heart_disease_model.joblib) is created by running the notebook.
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'heart_disease_model.joblib'
DATA_DIR = BASE_DIR / 'Data'

# Chart colours (validated colour-blind-safe pair on a light background)
RECALL_COLOR = '#2a78d6'
FALSE_ALARM_COLOR = '#eb6834'

# Same allowed values and ranges as predict_heart_risk() in the notebook.
# The widgets below only accept these values, so invalid input cannot be entered.
VALID_RANGES = {
    'age': (18, 100),
    'resting_blood_pressure': (70, 250),
    'serum_cholesterol_mg_per_dl': (100, 700),
    'max_heart_rate_achieved': (60, 220),
    'oldpeak_eq_st_depression': (0.0, 10.0),
}
CHEST_PAIN_LABELS = {1: '1 - Typical angina', 2: '2 - Atypical angina', 3: '3 - Non-anginal pain', 4: '4 - Asymptomatic'}
EKG_LABELS = {0: '0 - Normal', 1: '1 - ST-T wave abnormality', 2: '2 - Left ventricular hypertrophy'}
SLOPE_LABELS = {1: '1 - Upsloping', 2: '2 - Flat', 3: '3 - Downsloping'}
THAL_LABELS = {'normal': 'Normal', 'fixed_defect': 'Fixed defect', 'reversible_defect': 'Reversible defect'}
YES_NO = {0: 'No', 1: 'Yes'}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_out_of_fold_probabilities():
    # Out-of-fold probabilities for all 180 patients: each patient is predicted by a model that never saw them.
    # clone(model.estimator) = the same recipe (pipeline + calibration) as the saved model, but unfitted.
    model = load_model()
    df = pd.read_csv(DATA_DIR / 'values.csv').merge(pd.read_csv(DATA_DIR / 'labels.csv'), on='patient_id')
    X = df.drop(columns=['patient_id', 'heart_disease_present'])
    y = df['heart_disease_present'].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(clone(model.estimator), X, y, cv=skf, method='predict_proba')[:, 1]
    return probabilities, y


def threshold_summary(probabilities, y, threshold):
    flagged = probabilities >= threshold
    sick, healthy = y == 1, y == 0
    return {
        'Threshold': threshold,
        'Recall': flagged[sick].mean(),
        'False alarm rate': flagged[healthy].mean(),
        'Patients flagged': flagged.mean(),
        'Sick caught': int(flagged[sick].sum()),
        'False alarms': int(flagged[healthy].sum()),
    }


def tradeoff_chart(table, threshold):
    long_table = table.melt(id_vars='Threshold', value_vars=['Recall', 'False alarm rate'],
                            var_name='Metric', value_name='Rate')
    color = alt.Color('Metric:N', title=None, legend=alt.Legend(orient='top'),
                      scale=alt.Scale(domain=['Recall', 'False alarm rate'], range=[RECALL_COLOR, FALSE_ALARM_COLOR]))
    x = alt.X('Threshold:Q', scale=alt.Scale(domain=[0.05, 0.95], nice=False), axis=alt.Axis(format='.2f'))
    y = alt.Y('Rate:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%', title='Share of patients'))

    lines = alt.Chart(long_table).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)

    # Direct labels where the two lines are furthest apart (recall above its line, false alarms below)
    widest = table.loc[(table['Recall'] - table['False alarm rate']).idxmax()]
    label_style = dict(fontWeight='bold', color='#52514e')
    recall_label = alt.Chart(pd.DataFrame({'Threshold': [widest['Threshold']], 'Rate': [widest['Recall']]})).mark_text(
        dy=-12, **label_style).encode(x='Threshold:Q', y='Rate:Q', text=alt.value('Recall'))
    false_alarm_label = alt.Chart(pd.DataFrame({'Threshold': [widest['Threshold']], 'Rate': [widest['False alarm rate']]})).mark_text(
        dy=14, **label_style).encode(x='Threshold:Q', y='Rate:Q', text=alt.value('False alarm rate'))
    labels = recall_label + false_alarm_label

    # Hover: a vertical guide and tooltip at the nearest threshold
    hover = alt.selection_point(fields=['Threshold'], nearest=True, on='pointerover', empty=False)
    hover_rule = alt.Chart(table).mark_rule(color='#b5b4ad').encode(
        x='Threshold:Q',
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip('Threshold:Q', format='.2f'),
                 alt.Tooltip('Recall:Q', format='.0%'),
                 alt.Tooltip('False alarm rate:Q', format='.0%'),
                 alt.Tooltip('Patients flagged:Q', format='.0%')],
    ).add_params(hover)
    hover_points = alt.Chart(long_table).mark_point(filled=True, size=70).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)))

    # The threshold currently chosen with the slider
    current = alt.Chart(pd.DataFrame({'Threshold': [threshold]})).mark_rule(
        strokeDash=[4, 4], strokeWidth=2, color='#0b0b0b').encode(x='Threshold:Q')

    return (lines + labels + hover_rule + hover_points + current).properties(height=320)


# ---------------------------------------------------------------- page
st.set_page_config(page_title='Heart Disease Risk', page_icon='🫀', layout='wide')
st.title('🫀 Heart Disease Risk Prediction')
st.warning('**Educational project, not medical advice.** The model was trained on only 180 patients. '
           'No data you enter is stored.')

if not MODEL_PATH.exists():
    st.error(f"Model file '{MODEL_PATH.name}' not found. Run the notebook first to create it.")
    st.stop()

model = load_model()
default_threshold = round(float(model.best_threshold_), 2)
probabilities, y_all = load_out_of_fold_probabilities()

# ---------------------------------------------------------------- sidebar: threshold
with st.sidebar:
    st.header('Decision threshold')
    threshold = st.slider(
        'Flag a patient as high risk when the risk is at least:',
        min_value=0.05, max_value=0.95, value=default_threshold, step=0.01,
        help=f'The model default ({default_threshold}) was chosen to favour recall (F2 score). '
             'A hospital picks the threshold based on its cardiology capacity.')
    if round(threshold, 2) == default_threshold:
        st.caption(f'Using the model default ({default_threshold}).')

    summary = threshold_summary(probabilities, y_all, threshold)
    n_sick, n_healthy = int((y_all == 1).sum()), int((y_all == 0).sum())
    st.subheader('At this threshold')
    st.metric('Sick patients caught (recall)', f"{summary['Recall']:.0%}")
    st.caption(f"{summary['Sick caught']} of {n_sick} patients with heart disease")
    st.metric('False alarm rate', f"{summary['False alarm rate']:.0%}")
    st.caption(f"{summary['False alarms']} of {n_healthy} healthy patients")
    st.metric('All patients referred', f"{summary['Patients flagged']:.0%}")
    st.caption('Based on out-of-fold predictions for the 180 patients in the dataset.')

# ---------------------------------------------------------------- patient form
st.subheader('Patient details')
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input('Age (years)', *VALID_RANGES['age'], value=55)
    sex = st.selectbox('Sex', [0, 1], index=1, format_func={0: 'Female', 1: 'Male'}.get)
    chest_pain_type = st.selectbox('Chest pain type', list(CHEST_PAIN_LABELS), index=3,
                                   format_func=CHEST_PAIN_LABELS.get)
    resting_blood_pressure = st.number_input('Resting blood pressure (mm Hg)',
                                             *VALID_RANGES['resting_blood_pressure'], value=130)
    serum_cholesterol = st.number_input('Serum cholesterol (mg/dl)',
                                        *VALID_RANGES['serum_cholesterol_mg_per_dl'], value=245)

with col2:
    fasting_blood_sugar = st.selectbox('Fasting blood sugar > 120 mg/dl', [0, 1], format_func=YES_NO.get)
    resting_ekg_results = st.selectbox('Resting ECG result', list(EKG_LABELS), format_func=EKG_LABELS.get)
    max_heart_rate = st.number_input('Max heart rate achieved (bpm)',
                                     *VALID_RANGES['max_heart_rate_achieved'], value=150)
    exercise_induced_angina = st.selectbox('Exercise-induced angina', [0, 1], format_func=YES_NO.get)

with col3:
    oldpeak = st.number_input('ST depression (oldpeak)', *VALID_RANGES['oldpeak_eq_st_depression'],
                              value=1.0, step=0.1)
    slope = st.selectbox('Slope of peak exercise ST segment', list(SLOPE_LABELS), format_func=SLOPE_LABELS.get)
    num_major_vessels = st.selectbox('Major vessels coloured by fluoroscopy', [0, 1, 2, 3])
    thal = st.selectbox('Thallium stress test result', list(THAL_LABELS), format_func=THAL_LABELS.get)

patient = pd.DataFrame([{
    'slope_of_peak_exercise_st_segment': slope,
    'thal': thal,
    'resting_blood_pressure': resting_blood_pressure,
    'chest_pain_type': chest_pain_type,
    'num_major_vessels': num_major_vessels,
    'fasting_blood_sugar_gt_120_mg_per_dl': fasting_blood_sugar,
    'resting_ekg_results': resting_ekg_results,
    'serum_cholesterol_mg_per_dl': serum_cholesterol,
    'oldpeak_eq_st_depression': oldpeak,
    'sex': sex,
    'age': age,
    'max_heart_rate_achieved': max_heart_rate,
    'exercise_induced_angina': exercise_induced_angina,
}])

# ---------------------------------------------------------------- result
st.subheader('Result')
risk = model.predict_proba(patient)[0, 1]   # calibrated probability

result_col, explain_col = st.columns([1, 2])
with result_col:
    st.metric('Estimated heart disease risk', f'{risk:.0%}')
with explain_col:
    if risk >= threshold:
        st.error(f'**High risk - refer to cardiology.** Risk {risk:.0%} is at or above the threshold {threshold:.2f}.')
    else:
        st.success(f'**Low risk.** Risk {risk:.0%} is below the threshold {threshold:.2f}.')
    st.caption('The risk is a calibrated probability: among many patients with a 30% risk, '
               'about 30% would have heart disease.')

# ---------------------------------------------------------------- trade-off chart
st.subheader('How the threshold changes things')
st.write('A lower threshold catches more sick patients (higher recall) but also flags more healthy ones '
         '(more false alarms). The dashed line is the threshold from the sidebar.')

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
tradeoff_table = pd.DataFrame([threshold_summary(probabilities, y_all, t) for t in thresholds])
st.altair_chart(tradeoff_chart(tradeoff_table, threshold), width='stretch')

with st.expander('Show as a table'):
    st.dataframe(
        tradeoff_table[tradeoff_table['Threshold'].isin(np.round(np.arange(0.05, 0.951, 0.05), 2))],
        hide_index=True, width='stretch',
        column_config={
            'Threshold': st.column_config.NumberColumn(format='%.2f'),
            'Recall': st.column_config.NumberColumn(format='percent'),
            'False alarm rate': st.column_config.NumberColumn(format='percent'),
            'Patients flagged': st.column_config.NumberColumn(format='percent'),
        })
