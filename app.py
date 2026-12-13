
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cardio AI | Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #080F1B;
    color: #E8F0F8;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding: 2rem 3rem 3rem 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #0D1929;
    border-right: 1px solid #1D3045;
}

[data-testid="stSidebar"] * {
    color: #DCE8F5;
}

.hero {
    background: linear-gradient(120deg, #102A40, #102D37);
    border: 1px solid #24475B;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 28px;
}

.hero-label {
    color: #48D6C5;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: #F1F7FC;
    font-size: 35px;
    font-weight: 800;
    margin: 8px 0;
}

.hero p {
    color: #A8BDCE;
    font-size: 15px;
    margin-bottom: 0;
}

.section-heading {
    color: #F1F7FC;
    font-size: 21px;
    font-weight: 700;
    margin: 15px 0;
}

.metric-card {
    background: #101E30;
    border: 1px solid #20354C;
    padding: 20px;
    border-radius: 15px;
    min-height: 115px;
}

.metric-label {
    color: #8FA7BB;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #F1F7FC;
    font-size: 26px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card {
    background: linear-gradient(135deg, #102D38, #102238);
    border: 1px solid #27616A;
    padding: 25px;
    border-radius: 18px;
    margin-top: 20px;
}

.result-title {
    color: #8FA7BB;
    font-size: 13px;
    font-weight: 600;
}

.result-value {
    color: #48D6C5;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

div[data-testid="stForm"] {
    background: #101E30;
    border: 1px solid #20354C;
    border-radius: 16px;
    padding: 24px;
}

.stButton > button, 
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #13A99A, #32C6B6);
    color: #06141C !important;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    min-height: 48px;
    width: 100%;
}

.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #54E0D0;
    color: #06141C !important;
    border: none;
}

label, .stSelectbox label, .stNumberInput label {
    color: #C6D5E3 !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    background: #17283C;
    border-color: #304960;
    color: #F1F7FC;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    color: #71869A;
    text-align: center;
    font-size: 12px;
    border-top: 1px solid #20354C;
    padding-top: 20px;
    margin-top: 45px;
}

div[data-testid="stMetric"] {
    background: #101E30;
    border: 1px solid #20354C;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #8FA7BB;
}

div[data-testid="stMetricValue"] {
    color: #F1F7FC;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "optimized_svm_pipeline.pkl"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Please ensure "
        "models/optimized_svm_pipeline.pkl exists."
    )
    st.stop()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 0 25px 0;">
        <div style="font-size:48px;">❤️</div>
        <h2 style="margin:5px 0; color:#48D6C5;">CARDIO AI</h2>
        <p style="color:#8299AD; font-size:12px;">
            INTELLIGENT HEALTH ANALYTICS
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Heart Assessment")
    st.markdown("📊  Model Overview")
    st.markdown("🧠  Prediction Engine")

    st.divider()

    st.markdown("### Model Information")
    st.markdown("""
    **Algorithm:** Support Vector Machine

    **Pipeline:** Preprocessing + SVM

    **Input Features:** 13

    **Dataset:** Cleveland Heart Disease
    """)

    st.divider()

    st.caption("Academic Machine Learning Project")
    st.caption("Version 1.0.0")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-label">MACHINE LEARNING • HEALTH ANALYTICS</div>
    <h1>Heart Disease Prediction</h1>
    <p>
        An intelligent machine learning interface for
        educational heart disease risk prediction.
        Enter patient parameters to generate a model estimate.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP METRICS
# --------------------------------------------------

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL ALGORITHM</div>
        <div class="metric-value">SVM</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">INPUT FEATURES</div>
        <div class="metric-value">13</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL TYPE</div>
        <div class="metric-value">Optimized</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# PATIENT INPUT FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">🩺 Patient Assessment</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the required parameters below to generate a prediction."
)

with st.form("heart_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 👤 Personal Information")

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=55
        )

        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

        st.markdown("#### 🫀 Cardiovascular Parameters")

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=50,
            max_value=250,
            value=140
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=50,
            max_value=700,
            value=250
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "False" if x == 0 else "True"
        )

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    with col2:

        st.markdown("#### 🧪 Diagnostic Parameters")

        cp = st.selectbox(
            "Chest Pain Type",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "1 - Typical Angina",
                2: "2 - Atypical Angina",
                3: "3 - Non-Anginal Pain",
                4: "4 - Asymptomatic"
            }[x]
        )

        restecg = st.selectbox(
            "Resting ECG Results",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "0 - Normal",
                1: "1 - ST-T Abnormality",
                2: "2 - LV Hypertrophy"
            }[x]
        )

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            options=[1, 2, 3]
        )

        ca = st.selectbox(
            "Number of Major Vessels (ca)",
            options=[0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia (thal)",
            options=[3, 6, 7],
            format_func=lambda x: {
                3: "3 - Normal",
                6: "6 - Fixed Defect",
                7: "7 - Reversible Defect"
            }[x]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "❤️  Generate Heart Disease Prediction",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION ENGINE
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    expected_features = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ]

    input_data = input_data[expected_features]

    try:

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        disease_index = classes.index(1)
        no_disease_index = classes.index(0)

        disease_probability = probabilities[disease_index] * 100
        no_disease_probability = probabilities[no_disease_index] * 100

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">📊 Prediction Results</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:

            result_text = "Disease Predicted"
            result_color = "#F87171"

        else:

            result_text = "No Disease Predicted"
            result_color = "#48D6C5"

        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">MODEL PREDICTION</div>
            <div style="color:{result_color}; font-size:30px;
                        font-weight:800; margin-top:8px;">
                {result_text}
            </div>
            <p style="color:#A8BDCE; margin-top:10px;">
                Prediction generated successfully using the optimized SVM pipeline.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        p1, p2 = st.columns(2)

        with p1:
            st.metric(
                "Disease Probability",
                f"{disease_probability:.2f}%"
            )

        with p2:
            st.metric(
                "No Disease Probability",
                f"{no_disease_probability:.2f}%"
            )

        # Probability visualization

        fig = go.Figure(
            go.Bar(
                x=[
                    disease_probability,
                    no_disease_probability
                ],
                y=["Disease", "No Disease"],
                orientation="h",
                marker_color=["#F87171", "#48D6C5"],
                text=[
                    f"{disease_probability:.2f}%",
                    f"{no_disease_probability:.2f}%"
                ],
                textposition="auto"
            )
        )

        fig.update_layout(
            title="Model Probability Scores",
            xaxis_title="Estimated Probability (%)",
            xaxis=dict(
                range=[0, 100],
                gridcolor="#26394D",
                color="#A8BDCE"
            ),
            yaxis=dict(color="#E8F0F8"),
            paper_bgcolor="#101E30",
            plot_bgcolor="#101E30",
            font=dict(color="#E8F0F8"),
            height=280,
            margin=dict(l=20, r=20, t=55, b=30),
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

        # Input summary

        with st.expander("View Submitted Patient Parameters"):

            st.dataframe(
                input_data.T.rename(columns={0: "Input Value"}),
                use_container_width=True
            )

        st.info(
            "This result is a machine-learning estimate for an "
            "academic demonstration. It is not a medical diagnosis "
            "or a validated clinical risk assessment."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <p>
        ❤️ CARDIO AI — Heart Disease Prediction System
    </p>
    <p>
        Built using Python • Scikit-learn • Streamlit
    </p>
    <p>
        Educational Project Only | Not for Clinical Use
    </p>
</div>
""", unsafe_allow_html=True)
