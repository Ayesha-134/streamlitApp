import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="centered"
)

# ─────────────────────────────────────────────
# CUSTOM CSS  — dark industrial theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #0e0e0e;
    color: #e8e8e8;
}

.main { background-color: #0e0e0e; }

/* Header */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid #e94560;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 0 40px rgba(233, 69, 96, 0.15);
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 0.3rem 0;
    letter-spacing: -1px;
}
.hero p {
    color: #a0a0b0;
    font-size: 0.85rem;
    margin: 0;
    letter-spacing: 0.5px;
}
.hero .accent { color: #e94560; }

/* Section labels */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 3px;
    color: #e94560;
    text-transform: uppercase;
    margin: 1.5rem 0 0.5rem 0;
}

/* Result cards */
.result-churn {
    background: linear-gradient(135deg, #2d0a0a, #1a0505);
    border: 1px solid #e94560;
    border-left: 4px solid #e94560;
    border-radius: 10px;
    padding: 1.5rem 2rem;
    margin-top: 1.5rem;
    box-shadow: 0 0 30px rgba(233, 69, 96, 0.2);
}
.result-stay {
    background: linear-gradient(135deg, #0a2d0a, #051a05);
    border: 1px solid #2ecc71;
    border-left: 4px solid #2ecc71;
    border-radius: 10px;
    padding: 1.5rem 2rem;
    margin-top: 1.5rem;
    box-shadow: 0 0 30px rgba(46, 204, 113, 0.2);
}
.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0 0 0.3rem 0;
}
.result-churn .result-title { color: #e94560; }
.result-stay  .result-title { color: #2ecc71; }
.result-sub {
    font-size: 0.78rem;
    color: #a0a0b0;
    margin: 0;
    letter-spacing: 0.5px;
}

/* Probability bar */
.prob-bar-bg {
    background: #1e1e2e;
    border-radius: 4px;
    height: 10px;
    margin: 1rem 0 0.3rem 0;
    overflow: hidden;
}
.prob-bar-fill-churn {
    background: linear-gradient(90deg, #e94560, #ff6b6b);
    border-radius: 4px;
    height: 10px;
    transition: width 0.5s ease;
}
.prob-bar-fill-stay {
    background: linear-gradient(90deg, #2ecc71, #55efc4);
    border-radius: 4px;
    height: 10px;
    transition: width 0.5s ease;
}
.prob-label {
    font-size: 0.72rem;
    color: #606070;
    letter-spacing: 0.5px;
}

/* Input fields override */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #1a1a2e !important;
    border-color: #2e2e4e !important;
    color: #e8e8e8 !important;
}

/* Divider */
hr { border-color: #2e2e3e; margin: 1.5rem 0; }

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #e94560, #c0392b) !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 1px !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2.5rem !important;
    width: 100% !important;
    margin-top: 1rem !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Info box */
.info-box {
    background: #1a1a2e;
    border: 1px solid #2e2e4e;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    font-size: 0.76rem;
    color: #a0a0b0;
    line-height: 1.7;
    margin-top: 1rem;
}
.info-box b { color: #e8e8e8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

try:
    model = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>📡 Churn <span class="accent">Predictor</span></h1>
    <p>LOGISTIC REGRESSION · BINARY CLASSIFICATION · REAL-TIME INFERENCE</p>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️  `churn_model.pkl` not found. Run `train_churn_model.py` first.")
    st.stop()

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
st.markdown('<div class="section-label">Customer Profile</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input(
        "Tenure (months)",
        min_value=0, max_value=72, value=12, step=1,
        help="How long the customer has been with the company"
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0, max_value=200.0, value=65.0, step=0.5,
        format="%.2f"
    )

with col2:
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges),
        step=10.0, format="%.2f"
    )
    contract = st.selectbox(
        "Contract Type",
        options=["Month-to-month", "One year", "Two year"],
        index=0
    )

internet_service = st.selectbox(
    "Internet Service",
    options=["DSL", "Fiber optic", "No"],
    index=0
)

# ─────────────────────────────────────────────
# QUICK REFERENCE EXAMPLES
# ─────────────────────────────────────────────
st.markdown('<hr>', unsafe_allow_html=True)
st.markdown("""
<div class="info-box">
    <b>Example — Likely to Churn:</b> Tenure 1 mo · $95/mo · Month-to-month · Fiber optic<br>
    <b>Example — Likely to Stay:</b>&nbsp; Tenure 48 mo · $60/mo · Two year · DSL
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────────
if st.button("⚡ PREDICT CHURN"):
    input_df = pd.DataFrame([{
        'tenure'          : tenure,
        'MonthlyCharges'  : monthly_charges,
        'TotalCharges'    : total_charges,
        'Contract'        : contract,
        'InternetService' : internet_service
    }])

    pred        = model.predict(input_df)[0]
    prob_churn  = model.predict_proba(input_df)[0][1]
    prob_stay   = 1 - prob_churn

    # ── CHURN ──────────────────────────────────
    if pred == 1:
        bar_pct = int(prob_churn * 100)
        st.markdown(f"""
        <div class="result-churn">
            <p class="result-title">⚠️  Customer Will Churn</p>
            <p class="result-sub">HIGH RISK — INTERVENTION RECOMMENDED</p>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill-churn" style="width:{bar_pct}%"></div>
            </div>
            <p class="prob-label">CHURN PROBABILITY: <b style="color:#e94560">{prob_churn:.1%}</b>
            &nbsp;·&nbsp; STAY PROBABILITY: {prob_stay:.1%}</p>
        </div>
        """, unsafe_allow_html=True)

    # ── STAY ───────────────────────────────────
    else:
        bar_pct = int(prob_stay * 100)
        st.markdown(f"""
        <div class="result-stay">
            <p class="result-title">✅  Customer Will Stay</p>
            <p class="result-sub">LOW RISK — CUSTOMER LIKELY TO REMAIN</p>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill-stay" style="width:{bar_pct}%"></div>
            </div>
            <p class="prob-label">STAY PROBABILITY: <b style="color:#2ecc71">{prob_stay:.1%}</b>
            &nbsp;·&nbsp; CHURN PROBABILITY: {prob_churn:.1%}</p>
        </div>
        """, unsafe_allow_html=True)

    # ── INPUT SUMMARY ──────────────────────────
    st.markdown('<div class="section-label">Input Summary</div>', unsafe_allow_html=True)
    summary = {
        "Tenure"           : f"{tenure} months",
        "Monthly Charges"  : f"${monthly_charges:.2f}",
        "Total Charges"    : f"${total_charges:.2f}",
        "Contract"         : contract,
        "Internet Service" : internet_service,
    }
    st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))