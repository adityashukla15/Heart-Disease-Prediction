
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CardioLens | Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "trained_model.pkl"

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalch", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# =========================================================
# DARK GLASS UI
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #152b4a 0%, transparent 30%),
        radial-gradient(circle at 90% 15%, #241c45 0%, transparent 30%),
        #080d18;
    color: #edf3ff;
    font-family: 'DM Sans', sans-serif;
}

header, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: #edf3ff !important;
}

.hero {
    text-align: center;
    padding: 30px 0;
}

.hero-tag {
    color: #8fc1ff;
    background: rgba(101,168,255,.10);
    border: 1px solid rgba(101,168,255,.25);
    padding: 8px 16px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    font-size: 55px;
    font-weight: 800;
    letter-spacing: -2px;
    margin: 18px 0 5px;
}

.hero-title span {
    color: #65a8ff;
}

.hero-subtitle {
    color: #91a1bb;
    font-size: 16px;
}

.glass-card {
    background: rgba(20, 30, 49, .78);
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 18px;
    box-shadow: 0 15px 40px rgba(0,0,0,.18);
}

.eyebrow {
    color: #65a8ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.6px;
}

.small-note {
    color: #91a1bb;
    font-size: 13px;
    line-height: 1.8;
}

.metric {
    color: #35d6a0;
    font-size: 38px;
    font-weight: 800;
    font-family: 'Manrope', sans-serif;
}

hr {
    border-color: rgba(255,255,255,.10);
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: rgba(255,255,255,.05) !important;
    color: white !important;
    border-radius: 10px !important;
}

.stButton button,
.stFormSubmitButton button {
    width: 100%;
    background: linear-gradient(110deg,#367ff0,#7457d9);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px;
    font-weight: 800;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    color: white;
    border: none;
    box-shadow: 0 5px 25px rgba(69,119,238,.35);
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,.04);
    padding: 18px;
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 14px;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg,#3989f7,#35d6a0);
}

.result-positive {
    border-left: 4px solid #ff6b81;
}

.result-negative {
    border-left: 4px solid #35d6a0;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.info(
        "Check that models/trained_model.pkl exists "
        "inside your project directory."
    )
    st.stop()

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">
    <span class="hero-tag">MACHINE LEARNING · HEALTH ANALYTICS</span>
    <div class="hero-title">Cardio<span>Lens</span></div>
    <div class="hero-subtitle">
        Heart Disease Prediction System
    </div>
</div>
""", unsafe_allow_html=True)

st.write("")

# =========================================================
# MODEL SNAPSHOT
# =========================================================

snapshot_col, info_col = st.columns([1.2, 1])

with snapshot_col:
    with st.container(border=True):
        st.markdown('<p class="eyebrow">MODEL SNAPSHOT</p>',
                    unsafe_allow_html=True)

        st.subheader("Selected Estimator")
        st.title("K-Nearest Neighbors")

        st.caption(
            "Original KNN was retained after hyperparameter "
            "optimization because it achieved higher validation "
            "balanced accuracy than the optimized candidate."
        )

        st.divider()

        st.markdown("**Final Parameters**")
        st.write("Neighbors: **15**")
        st.write("Distance: **Manhattan**")
        st.write("Weights: **Uniform**")

        st.divider()

        st.markdown("**Validation Balanced Accuracy**")
        st.markdown(
            '<div class="metric">84.32%</div>',
            unsafe_allow_html=True
        )
        st.caption("Primary model selection metric")

with info_col:
    with st.container(border=True):
        st.markdown(
            '<p class="eyebrow">UNDERSTANDING PREDICTIONS</p>',
            unsafe_allow_html=True
        )

        st.subheader("What does disease likelihood mean?")

        st.write(
            "Disease likelihood represents the model's estimated "
            "probability for the heart disease positive class."
        )

        st.caption(
            "It is not a calibrated medical risk score or a "
            "confirmed diagnosis."
        )

        st.divider()

        st.markdown("**Model Test Performance**")
        st.markdown(
            '<div class="metric">91.47%</div>',
            unsafe_allow_html=True
        )
        st.caption("Test ROC-AUC")

        st.divider()

        st.markdown("**Model Type**")
        st.write("Supervised Learning")
        st.write("Binary Classification · KNN")

# =========================================================
# PATIENT INPUT FORM
# =========================================================

st.divider()
st.title("Patient Information")
st.caption(
    "Enter the clinical parameters to generate a model prediction."
)

with st.form("heart_prediction_form"):

    st.subheader("Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=45
        )

    with c2:
        sex = st.selectbox(
            "Sex",
            [1, 0],
            format_func=lambda x:
                "Male (1)" if x == 1 else "Female (0)"
        )

    with c3:
        cp = st.number_input(
            "Chest Pain Type (cp)",
            min_value=0,
            max_value=10,
            value=0
        )

    st.divider()
    st.subheader("Clinical Measurements")

    c4, c5, c6 = st.columns(3)

    with c4:
        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=50,
            max_value=250,
            value=120
        )

    with c5:
        chol = st.number_input(
            "Serum Cholesterol",
            min_value=50,
            max_value=700,
            value=200
        )

    with c6:
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x:
                "Yes (1)" if x == 1 else "No (0)"
        )

    st.divider()
    st.subheader("ECG and Exercise Parameters")

    c7, c8, c9 = st.columns(3)

    with c7:
        restecg = st.number_input(
            "Resting ECG (restecg)",
            min_value=0,
            max_value=10,
            value=0
        )

    with c8:
        thalch = st.number_input(
            "Maximum Heart Rate",
            min_value=40,
            max_value=250,
            value=150
        )

    with c9:
        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1],
            format_func=lambda x:
                "Yes (1)" if x == 1 else "No (0)"
        )

    st.divider()
    st.subheader("Additional Parameters")

    c10, c11, c12, c13 = st.columns(4)

    with c10:
        oldpeak = st.number_input(
            "Oldpeak",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

    with c11:
        slope = st.number_input(
            "Slope",
            min_value=0,
            max_value=10,
            value=1
        )

    with c12:
        ca = st.number_input(
            "Major Vessels (ca)",
            min_value=0,
            max_value=10,
            value=0
        )

    with c13:
        thal = st.number_input(
            "Thal",
            min_value=0,
            max_value=10,
            value=1
        )

    submitted = st.form_submit_button(
        "Generate Prediction"
    )

# =========================================================
# PREDICTION RESULTS
# =========================================================

if submitted:

    input_data = pd.DataFrame(
        [[
            age, sex, cp, trestbps, chol,
            fbs, restecg, thalch, exang,
            oldpeak, slope, ca, thal
        ]],
        columns=FEATURE_NAMES
    )

    try:
        prediction = int(model.predict(input_data)[0])

        if not hasattr(model, "predict_proba"):
            st.error("This model does not support probability estimates.")
            st.stop()

        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        if 0 not in classes or 1 not in classes:
            st.error("Expected binary model classes 0 and 1.")
            st.stop()

        disease_probability = float(
            probabilities[classes.index(1)] * 100
        )

        no_disease_probability = float(
            probabilities[classes.index(0)] * 100
        )

        st.divider()
        st.title("Prediction Results")

        if prediction == 1:

            with st.container(border=True):
                st.error("Higher predicted disease likelihood")
                st.subheader("Model prediction: Heart disease positive class")

                st.metric(
                    "Estimated chance · Heart disease",
                    f"{disease_probability:.2f}%"
                )

                st.caption(
                    "The model classified this input as belonging "
                    "to the heart disease positive class."
                )

        else:

            with st.container(border=True):
                st.success("Lower predicted disease likelihood")
                st.subheader("Model prediction: No heart disease class")

                st.metric(
                    "Estimated chance · No heart disease",
                    f"{no_disease_probability:.2f}%"
                )

                st.caption(
                    "The model classified this input as belonging "
                    "to the no-heart-disease class. This does not "
                    "rule out the possibility of heart disease."
                )

        st.subheader("Estimated Probability Breakdown")

        p1, p2 = st.columns(2)

        with p1:
            st.metric(
                "Heart disease",
                f"{disease_probability:.2f}%"
            )
            st.progress(disease_probability / 100)

        with p2:
            st.metric(
                "No heart disease",
                f"{no_disease_probability:.2f}%"
            )
            st.progress(no_disease_probability / 100)

        st.info(
            "These percentages represent the KNN model's estimated "
            "class probabilities. They are not calibrated clinical "
            "risk scores or a medical diagnosis."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.caption(
            "Verify the feature names, feature order and category "
            "encodings against the original training dataset."
        )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "CardioLens · Heart Disease Prediction V4"
)

st.caption(
    "Educational Machine Learning Project | "
    "Not a substitute for professional medical advice, "
    "diagnosis or treatment."
)
