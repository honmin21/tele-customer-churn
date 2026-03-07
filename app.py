import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📡", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    .stApp { background-color: #0a0d14; color: #e0e0e0; font-family: 'Syne', sans-serif; }

    .header-banner {
        background: linear-gradient(135deg, #0d1b2a, #1a2744, #0f3460);
        border-radius: 20px; padding: 36px; margin-bottom: 32px;
        border: 1px solid #1e3a5f; text-align: center;
        box-shadow: 0 0 40px rgba(56,139,253,0.1);
    }
    .header-banner h1 { font-size: 2.6rem; font-weight: 800; color: #58a6ff; margin: 0 0 8px 0; letter-spacing: -1px; }
    .header-banner p  { color: #8b949e; font-size: 1rem; margin: 0; }

    .section-card {
        background: #0d1117; border: 1px solid #21262d;
        border-radius: 14px; padding: 20px; margin-bottom: 16px;
    }
    .section-title {
        font-size: 0.85rem; font-weight: 700; color: #58a6ff;
        text-transform: uppercase; letter-spacing: 2px;
        margin-bottom: 16px; padding-bottom: 8px;
        border-bottom: 1px solid #21262d;
    }

    div.stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white; font-size: 1.1rem; font-weight: 700;
        padding: 14px 0; border-radius: 12px; border: none;
        width: 100%; cursor: pointer; font-family: 'Syne', sans-serif;
        letter-spacing: 0.5px;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #388bfd, #58a6ff);
        box-shadow: 0 6px 24px rgba(56,139,253,0.45);
        transform: translateY(-1px);
    }

    .result-churn {
        background: linear-gradient(135deg, #2a0f0f, #1a0808);
        border: 1px solid #f85149; border-radius: 16px;
        padding: 28px; text-align: center;
        box-shadow: 0 0 30px rgba(248,81,73,0.15);
    }
    .result-safe {
        background: linear-gradient(135deg, #0f2a1a, #081a10);
        border: 1px solid #3fb950; border-radius: 16px;
        padding: 28px; text-align: center;
        box-shadow: 0 0 30px rgba(63,185,80,0.15);
    }
    .result-churn h2 { color: #f85149; font-size: 1.9rem; margin: 0 0 10px 0; font-weight: 800; }
    .result-safe h2  { color: #3fb950; font-size: 1.9rem; margin: 0 0 10px 0; font-weight: 800; }
    .result-churn p, .result-safe p { color: #8b949e; margin: 6px 0 0 0; font-size: 0.95rem; }

    .prob-badge-churn {
        display: inline-block; background: rgba(248,81,73,0.15);
        color: #f85149; font-weight: 800; font-size: 2rem;
        padding: 8px 20px; border-radius: 8px;
        border: 1px solid rgba(248,81,73,0.3); margin: 12px 0;
        font-family: 'Space Mono', monospace;
    }
    .prob-badge-safe {
        display: inline-block; background: rgba(63,185,80,0.15);
        color: #3fb950; font-weight: 800; font-size: 2rem;
        padding: 8px 20px; border-radius: 8px;
        border: 1px solid rgba(63,185,80,0.3); margin: 12px 0;
        font-family: 'Space Mono', monospace;
    }

    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #c9d1d9 !important; font-weight: 500 !important;
        font-size: 0.88rem !important;
    }
    .stSelectbox > div > div {
        background-color: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        color: #e0e0e0 !important;
    }

    .metric-row {
        display: flex; gap: 12px; margin-top: 16px; justify-content: center;
    }
    .metric-box {
        background: #161b22; border: 1px solid #21262d;
        border-radius: 10px; padding: 12px 20px; text-align: center; flex: 1;
    }
    .metric-box .val { font-size: 1.4rem; font-weight: 800; font-family: 'Space Mono', monospace; }
    .metric-box .lbl { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }

    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Load Model & Scaler ───────────────────────────────────────────────────────
try:
    model  = pickle.load(open("model.pkl",  "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
except FileNotFoundError as e:
    st.error(f"❌ File not found: {e}. Make sure both **model.pkl** and **scaler.pkl** are in the same folder as this app.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1>📡 Customer Churn Predictor</h1>
    <p>Predict whether a telecom customer is likely to leave — powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ── Input Form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Customer Profile</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**👤 Demographics**")
    gender_input           = st.selectbox("Gender", ["Female", "Male"])
    SeniorCitizen          = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    Partner_input          = st.selectbox("Has Partner?", ["Yes", "No"])
    Dependents_input       = st.selectbox("Has Dependents?", ["Yes", "No"])
    tenure                 = st.slider("Tenure (months)", 0, 72, 12)
    PaperlessBilling_input = st.selectbox("Paperless Billing?", ["Yes", "No"])

with col2:
    st.markdown("**📶 Services**")
    PhoneService_input     = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines_input    = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    InternetService_input  = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity_input   = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup_input     = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    DeviceProtection_input = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

with col3:
    st.markdown("**🎬 Add-ons & Billing**")
    TechSupport_input      = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV_input      = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    StreamingMovies_input  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    Contract_input         = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    PaymentMethod_input    = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    MonthlyCharges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0, step=0.5)
    TotalCharges   = st.number_input("Total Charges ($)",   0.0, 10000.0, 600.0, step=1.0)

# ── Encode Inputs (must match training encoding exactly) ──────────────────────
def yes_no(val): return 1 if val == "Yes" else 0

gender           = 1 if gender_input == "Male" else 0
Partner          = yes_no(Partner_input)
Dependents       = yes_no(Dependents_input)
PhoneService     = yes_no(PhoneService_input)
PaperlessBilling = yes_no(PaperlessBilling_input)

MultipleLines    = {"No": 0, "No phone service": 1, "Yes": 2}[MultipleLines_input]
InternetService  = {"DSL": 0, "Fiber optic": 1, "No": 2}[InternetService_input]
OnlineSecurity   = {"No": 0, "No internet service": 1, "Yes": 2}[OnlineSecurity_input]
OnlineBackup     = {"No": 0, "No internet service": 1, "Yes": 2}[OnlineBackup_input]
DeviceProtection = {"No": 0, "No internet service": 1, "Yes": 2}[DeviceProtection_input]
TechSupport      = {"No": 0, "No internet service": 1, "Yes": 2}[TechSupport_input]
StreamingTV      = {"No": 0, "No internet service": 1, "Yes": 2}[StreamingTV_input]
StreamingMovies  = {"No": 0, "No internet service": 1, "Yes": 2}[StreamingMovies_input]
Contract         = {"Month-to-month": 0, "One year": 1, "Two year": 2}[Contract_input]
PaymentMethod    = {
    "Bank transfer (automatic)": 0,
    "Credit card (automatic)"  : 1,
    "Electronic check"         : 2,
    "Mailed check"             : 3
}[PaymentMethod_input]

input_data = pd.DataFrame([[
    gender, SeniorCitizen, Partner, Dependents, tenure,
    PhoneService, MultipleLines, InternetService,
    OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
    StreamingTV, StreamingMovies, Contract, PaperlessBilling,
    PaymentMethod, MonthlyCharges, TotalCharges
]], columns=[
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges"
])

# ── Predict Button ────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, col_btn, _ = st.columns([1, 2, 1])
with col_btn:
    predict_clicked = st.button("🔍 Predict Churn Now")

if predict_clicked:
    try:
        # ── Scale using the SAME scaler from training ─────────────────────────
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)
        proba      = model.predict_proba(input_scaled)[0]
        churn_prob = proba[1] * 100
        safe_prob  = proba[0] * 100

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

        res_col, chart_col = st.columns([1, 1])

        with res_col:
            if prediction[0] == 1:
                st.markdown(f"""
                <div class="result-churn">
                    <h2>⚠️ Likely to CHURN</h2>
                    <div class="prob-badge-churn">{churn_prob:.1f}%</div>
                    <p>chance of leaving</p>
                    <p style="margin-top:14px; color:#c9d1d9;">
                        Consider offering a retention discount<br>or upgrading their contract.
                    </p>
                </div>
                <div class="metric-row">
                    <div class="metric-box">
                        <div class="val" style="color:#3fb950">{safe_prob:.1f}%</div>
                        <div class="lbl">Stay Probability</div>
                    </div>
                    <div class="metric-box">
                        <div class="val" style="color:#f85149">{churn_prob:.1f}%</div>
                        <div class="lbl">Churn Probability</div>
                    </div>
                    <div class="metric-box">
                        <div class="val" style="color:#58a6ff">{tenure}</div>
                        <div class="lbl">Months Tenure</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <h2>✅ NOT Likely to Churn</h2>
                    <div class="prob-badge-safe">{safe_prob:.1f}%</div>
                    <p>chance of staying</p>
                    <p style="margin-top:14px; color:#c9d1d9;">
                        Keep up the service quality<br>to retain this customer!
                    </p>
                </div>
                <div class="metric-row">
                    <div class="metric-box">
                        <div class="val" style="color:#3fb950">{safe_prob:.1f}%</div>
                        <div class="lbl">Stay Probability</div>
                    </div>
                    <div class="metric-box">
                        <div class="val" style="color:#f85149">{churn_prob:.1f}%</div>
                        <div class="lbl">Churn Probability</div>
                    </div>
                    <div class="metric-box">
                        <div class="val" style="color:#58a6ff">{tenure}</div>
                        <div class="lbl">Months Tenure</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with chart_col:
            fig = go.Figure(go.Pie(
                labels=["Will Stay", "Will Churn"],
                values=[safe_prob, churn_prob],
                hole=0.62,
                marker=dict(
                    colors=["#3fb950", "#f85149"],
                    line=dict(color="#0a0d14", width=3)
                ),
                textinfo="label+percent",
                textfont=dict(color="white", size=13),
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(0,0,0,0)",
                font=dict(color="white", family="Syne"),
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                annotations=[dict(
                    text=f"<b>{churn_prob:.0f}%</b><br>Churn",
                    x=0.5, y=0.5, font_size=18,
                    font_color="#f85149" if prediction[0] == 1 else "#3fb950",
                    showarrow=False
                )]
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Error making prediction: {e}")