import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📡", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #e0e0e0; }
    .header-banner {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
        border-radius: 16px; padding: 32px; margin-bottom: 28px;
        border: 1px solid #30363d; text-align: center;
    }
    .header-banner h1 { font-size: 2.4rem; font-weight: 800; color: #58a6ff; margin: 0 0 8px 0; }
    .header-banner p { color: #8b949e; font-size: 1rem; margin: 0; }
    .section-title {
        font-size: 1.1rem; font-weight: 700; color: #58a6ff;
        text-transform: uppercase; letter-spacing: 1px;
        margin-bottom: 16px; padding-bottom: 8px;
        border-bottom: 2px solid #21262d;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white; font-size: 1.1rem; font-weight: 700;
        padding: 14px 0; border-radius: 10px; border: none;
        width: 100%; cursor: pointer;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #388bfd, #58a6ff);
        box-shadow: 0 4px 20px rgba(56,139,253,0.4);
    }
    .result-churn {
        background: linear-gradient(135deg, #3d1f1f, #2d1515);
        border: 1px solid #f85149; border-radius: 12px; padding: 24px; text-align: center;
    }
    .result-safe {
        background: linear-gradient(135deg, #1a3d2b, #122b1f);
        border: 1px solid #3fb950; border-radius: 12px; padding: 24px; text-align: center;
    }
    .result-churn h2 { color: #f85149; font-size: 1.8rem; margin: 0; }
    .result-safe h2  { color: #3fb950; font-size: 1.8rem; margin: 0; }
    .result-churn p, .result-safe p { color: #8b949e; margin-top: 8px; }
    label { color: #c9d1d9 !important; font-weight: 500 !important; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Load Model
try:
    model = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    st.error("❌ Model file 'model.pkl' not found.")
    st.stop()

# Header
st.markdown("""
<div class="header-banner">
    <h1>📡 Customer Churn Predictor</h1>
    <p>Predict whether a telecom customer is likely to leave — powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">Customer Profile</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**👤 Demographics**")
    gender_input       = st.selectbox("Gender", ["Female", "Male"])
    SeniorCitizen      = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    Partner_input      = st.selectbox("Has Partner?", ["Yes", "No"])
    Dependents_input   = st.selectbox("Has Dependents?", ["Yes", "No"])
    tenure             = st.slider("Tenure (months)", 0, 72, 12)
    PaperlessBilling_input = st.selectbox("Paperless Billing?", ["Yes", "No"])

with col2:
    st.markdown("**📶 Services**")
    PhoneService_input    = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines_input   = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    InternetService_input = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity_input  = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup_input    = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    DeviceProtection_input= st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

with col3:
    st.markdown("**🎬 Add-ons & Billing**")
    TechSupport_input     = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV_input     = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    StreamingMovies_input = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    Contract_input        = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    PaymentMethod_input   = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    MonthlyCharges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0, step=0.5)
    TotalCharges   = st.number_input("Total Charges ($)", 0.0, 10000.0, 600.0, step=1.0)

# -------------------------------
# Encode all inputs
# -------------------------------
def yes_no(val): return 1 if val == "Yes" else 0

gender           = 1 if gender_input == "Male" else 0
Partner          = yes_no(Partner_input)
Dependents       = yes_no(Dependents_input)
PhoneService     = yes_no(PhoneService_input)
PaperlessBilling = yes_no(PaperlessBilling_input)

MultipleLines    = {"Yes": 1, "No": 0, "No phone service": 2}[MultipleLines_input]
InternetService  = {"DSL": 0, "Fiber optic": 1, "No": 2}[InternetService_input]
OnlineSecurity   = {"Yes": 1, "No": 0, "No internet service": 2}[OnlineSecurity_input]
OnlineBackup     = {"Yes": 1, "No": 0, "No internet service": 2}[OnlineBackup_input]
DeviceProtection = {"Yes": 1, "No": 0, "No internet service": 2}[DeviceProtection_input]
TechSupport      = {"Yes": 1, "No": 0, "No internet service": 2}[TechSupport_input]
StreamingTV      = {"Yes": 1, "No": 0, "No internet service": 2}[StreamingTV_input]
StreamingMovies  = {"Yes": 1, "No": 0, "No internet service": 2}[StreamingMovies_input]
Contract         = {"Month-to-month": 0, "One year": 1, "Two year": 2}[Contract_input]
PaymentMethod    = {
    "Electronic check": 0, "Mailed check": 1,
    "Bank transfer (automatic)": 2, "Credit card (automatic)": 3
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

# -------------------------------
# Predict
# -------------------------------
st.markdown("<br>", unsafe_allow_html=True)
_, col_btn, _ = st.columns([1, 2, 1])
with col_btn:
    predict_clicked = st.button("🔍 Predict Churn Now")

if predict_clicked:
    try:
        prediction = model.predict(input_data)
        proba      = model.predict_proba(input_data)[0]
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
                    <p>This customer has a <strong style="color:#f85149">{churn_prob:.1f}%</strong> chance of leaving.</p>
                    <p>Consider offering a retention discount or upgrading their contract.</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <h2>✅ NOT Likely to Churn</h2>
                    <p>This customer has a <strong style="color:#3fb950">{safe_prob:.1f}%</strong> chance of staying.</p>
                    <p>Keep up the service quality to retain this customer!</p>
                </div>""", unsafe_allow_html=True)

        with chart_col:
            fig = go.Figure(go.Pie(
                labels=["Will Stay", "Will Churn"],
                values=[safe_prob, churn_prob],
                hole=0.6,
                marker=dict(colors=["#3fb950", "#f85149"]),
                textinfo="label+percent",
                textfont=dict(color="white", size=13),
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                annotations=[dict(
                    text=f"<b>{churn_prob:.0f}%</b><br>Churn",
                    x=0.5, y=0.5, font_size=16,
                    font_color="#f85149" if prediction[0] == 1 else "#3fb950",
                    showarrow=False
                )]
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error making prediction: {e}")
